# t4_prefill — opt-in SM75 prefill tile for TRITON_ATTN (vLLM v0.34.0)

This experiment comes from `research_notes/Следующий прирост на двух T4/compute.md`, question 2.
On CUDA SM75 the stock and tuned variants run the same upstream `unified_attention` and the same
`kernel_unified_attention`. The only difference is the 2D launch geometry of long prefill:

| | BLOCK_M | BLOCK_Q (GQA 4) | TILE_SIZE | num_warps | num_stages |
|---|---|---|---|---|---|
| stock | 16 | 4 | 32 | Triton default | Triton default |
| tuned | 64 | 16 | 32 | 4 | 1 |

`total_num_q_blocks` is recomputed with upstream's own bound, `T // BLOCK_Q + num_seqs`.

## When the tuned launch applies

Every condition must hold. Otherwise the stock values pass through untouched.

- the 2D kernel was already chosen by vLLM (`use_3d` is False) and `max_seqlen_q > 64`, which is upstream's band boundary;
- CUDA, not ROCm, with device capability exactly (7, 5), checked per `q.device`;
- q, k and v are fp16, `kv_quant_mode == NONE`, no `q_descale`, no fp8 output scale;
- `head_size == 128` and `num_query_heads / num_kv_heads == 4`;
- no batch invariance (the module flag is read live), no sliding window or chunked lookback, no tensor descriptors;
- no ALiBi, qq-bias, sinks, softcap, non-causal or per-sequence causal masking, mm-prefix or R-SWA, and no other upstream tuning (RDNA, SM100 large head).

INT4 KV returns before the hook and never reaches it. Decode, EAGLE verification (q_len ≤ 64)
and split-KV batches keep the stock launch. Any exception raised inside the hook falls back to
stock and is counted as `stock:hook_error`.

## Mechanism

The plugin never edits site-packages and does not copy the module. It works on the
upstream module as it is already imported:

1. It computes the sha256 of `triton_unified_attention.py` and requires it to equal
   `4f376e7a…bc2ff7`, the hash of the v0.34.0 file in `/tmp/vllm-src-0340`.
2. It recompiles the unmodified `unified_attention` from that source and requires the bytecode
   to equal the loaded function's. This proves the in-memory function came from the pinned file.
3. It inserts one assignment, the hook call, right after the RDNA launch-tuning `if` (anchor
   line 1355, after the 2D/3D choice and before the grid is built). The anchor is matched by AST
   structure, and the patcher checks that every local the hook reads exists and that every launch
   value it writes is still read afterwards. Line numbers and the filename stay upstream's.
4. It builds a new function over the upstream module's own globals dict, so kernels and flags are
   shared, with the original defaults.
5. It rebinds every module attribute in `sys.modules` that points to the original function
   (`triton_attn.unified_attention`, `segmented_attention`, …). Modules imported later pick up the
   patched attribute through `from … import`. Installation is idempotent.

If any check fails, it logs a warning and keeps stock attention. `VLLM_T4_PREFILL_STRICT=1` makes
a failure raise instead.

## Enable

The plugin does nothing unless `VLLM_T4_PREFILL_TILE=1`:

```bash
d=$(mktemp -d)
python -m pip install -q --no-build-isolation --no-deps --target "$d" ./plugins/t4_prefill
export PYTHONPATH="$d${PYTHONPATH:+:$PYTHONPATH}" VLLM_T4_PREFILL_TILE=1 VLLM_T4_PREFILL_STRICT=1
# then vllm serve ... ; look for "SM75 prefill tile patch installed" in every worker
# and "first tuned 2D launch" after the first prompt longer than 64 tokens
```

`scripts/serve.sh` has no profile for this plugin, and its profile switch installs only one
plugin at a time. Combining it with `eagle_argmax` or `host_embeddings` needs both target dirs on
`PYTHONPATH`. If `VLLM_PLUGINS` is set, it must include `qwen_t4_prefill`.

## Checks

```bash
# CPU only, no vLLM: pinned hash, anchor and transform; rebinding before and after import; every guard
python plugins/t4_prefill/tests/test_offline.py        # or: python -m pytest -q plugins/t4_prefill/tests

# one T4 with the Kaggle vLLM 0.34.0 install: accuracy vs an fp32 reference plus CUDA-event latency
python scripts/bench_t4_prefill.py --json /tmp/t4-prefill.json
python scripts/bench_t4_prefill.py --cases q2048,mixed_2048_dec30 --iters 50 --sass
python scripts/bench_t4_prefill.py --tile 64,64,4,1      # sweep another geometry (bench only)
```

In the bench, `stock` is the imported upstream function, `control` is the patched copy with a
pass-through hook, and `tuned` is the patched copy with the tile. The bench fails if:

- `control` is not bit-identical to `stock`;
- a fallback case is not bit-identical to `stock`;
- the tuned max error exceeds `2 × stock error + 1e-3`;
- the hook raised.

Cases (TP2 rank: 16 Q heads, 4 KV heads, block 64, shuffled block table, strided K/V views as in
`TritonAttentionImpl`):

- single prefill at q 64/128/512/2048 with 1452 context tokens, plus a fresh 2048 chunk;
- 4 × 512 chunks;
- mixed batches: a 2048 chunk with 30 decodes, a 512 chunk with 30 EAGLE verifies, a 128 chunk
  with 8 decodes;
- pure decode and verify, 3D or 2D as vLLM would choose;
- a 64-token chunk with verifies, the band edge that must stay stock.

Stop rule from the notes: drop the tile if the q2048 speedup is below 1.3×.

## Limitations

- The plugin is pinned to one file hash. Any vLLM upgrade, or a local patch to that file,
  disables it with a warning. That is intended.
- A reference to the original function held outside a module `__dict__` (a closure, a default
  argument, a `functools.partial` made before install) is not rebound. vLLM 0.34.0 has none of
  these on the TRITON_ATTN path. `ultraquant` and `rocm_aiter` import lazily, at call time.
- In mixed batches the decode rows join the 16-token Q blocks: up to 15/16 of a block is masked
  work, against 3/4 with stock. The bench measures this effect but does not guard against it.
  Add an `avg_query_len` guard if `mixed_*` regresses.
- New constexpr keys (BLOCK_M=64, BLOCK_Q=16, warps and stages) mean a fresh Triton JIT on the
  first prompt longer than 64 tokens. Warm the server with a long prompt before `/health`, or keep
  `~/.triton/cache` (the `jit ms` column shows the cost). Whether vLLM's `kernel_warmup` covers
  this key is not verified.
- The decision is made in Python at call time. Piecewise graphs run attention eagerly, which
  matches v6. Under `cudagraph_mode=FULL` with captured mixed batches, the decision taken at
  capture time is what replays.
- Outputs match only to rounding: the fp32 accumulation order of the online softmax changes.
  Greedy parity against an FP16 control that uses the same tile is still required before any
  scored run.
- `(64, 32, 4, 1)` is carried over from RDNA, not tuned for T4. Offline compilation of five configurations with the pinned Triton 3.8.0, including this tile, emitted no PTX matrix instructions. The GPU bench also supports inspecting cached cubins with `--sass`.
