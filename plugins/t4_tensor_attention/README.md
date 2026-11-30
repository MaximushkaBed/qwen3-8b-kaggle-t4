# t4_tensor_attention: SM75 tensor-core paged FP16 causal prefill (candidate)

A standalone CUDA kernel for Qwen3-8B paged causal prefill on T4 (SM75). It
runs both `S = Q·Kᵀ` and `O += P·V` on tensor cores with explicit
`mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (FP16 in, FP32
accumulate). The kernel is prebuilt offline with NVRTC to an `sm_75` cubin and
loaded by the CUDA driver API. Wiring it into vLLM is an optional plugin that
is off by default.

On Kaggle T4 the selected `tg2_n32` variant reduced median long-prefill kernel time from **92.97 ms to 3.00 ms** on a 4,096-token prompt. Under the organizer workload, the native FP16 server with EAGLE3 finished **64 of 64** long documents within 207 seconds. Stock attention with the same EAGLE3 head finished 39. [Kernel measurements](../../experiments/native-attention-v1/attention-native.json) · [End-to-end results](../../experiments/native-attention-v1/summary.json)

## Files

| file | role |
|---|---|
| `qwen_t4_tensor_attention/kernel.cu` | the kernel, header-free, inline PTX only |
| `qwen_t4_tensor_attention/build.py` | offline NVRTC → `cubin/*.sm_75.cubin` + `cubin/manifest.json`; `--check` rebuilds and requires byte equality |
| `qwen_t4_tensor_attention/cubin/` | prebuilt cubins + manifest (source/cubin sha256, NVRTC version, options, ptxas report, SASS opcode counts) |
| `qwen_t4_tensor_attention/runtime.py` | ctypes `libcuda.so.1`: `cuModuleLoadData` into the primary context, `cuLaunchKernel` on PyTorch's current stream |
| `qwen_t4_tensor_attention/dispatch.py` | guards, direct API `paged_prefill(...)`, opt-in wrapper for `triton_attn.unified_attention` |
| `qwen_t4_tensor_attention/reference.py` | independent FP32 PyTorch reference (block-table gather + causal offset) |
| `qwen_t4_tensor_attention/testing.py` | paged case builder (stock v0.34.0 cache views, NaN poisoning), stock kwargs |
| `tests/kernel_model.py`, `tests/test_cpu.py` | lane-level NumPy model of the kernel + CPU tests |
| `../../scripts/bench_t4_tensor_attention.py` | GPU correctness + CUDA-event timing, stock vs candidate vs reference |

## Kernel design

- **Work split.** One CTA covers `BLOCK_Q` tokens of one sequence and the 4
  query heads of one KV head. Warp `w` takes head `w % 4` and token group
  `w / 4`, which is one 16-row MMA tile. All warps read the same K/V tile from
  shared memory, so each paged K/V row is loaded once for the 4 GQA heads.
  The grid is `(T // BLOCK_Q + num_seqs, num_kv_heads)`, the same upper bound
  vLLM uses. A binary search over `cu_seqlens_q` maps each block to its
  sequence, so the host does no sync and no extra prep.
- **QKᵀ.** Q stays in registers as m16n8k8 A-fragments. K comes in through
  `ldmatrix.x4`. That gives 4 key tiles × 16 k-steps = 64 HMMA per 32-key tile.
- **Online softmax.** Done in FP32 registers in base 2: scale × log2(e), then
  `ex2.approx`. A row's max and sum are reduced across its quad with
  `shfl.xor`. The m16n8 accumulator of key tile `n` has exactly the m16n8k8
  A-fragment layout for k-step `n`, so P goes straight to the PV MMA as FP16
  with no shared-memory round trip.
- **PV.** V comes in through `ldmatrix.x4.trans`. That is 4 key steps × 16
  dim tiles = 64 HMMA per tile.
- **Causal offset.** Query `i` of a sequence sits at position
  `seqused_k − q_len + i`, and key `j` is visible iff `j ≤ pos` and
  `j < seqused_k`. Tiles entirely below a warp's smallest position skip the
  mask.
- **Paged loads.** Each 16-byte K/V chunk is located from
  `block_table[s, j / block_size]` with fully general 64-bit strides. Keys
  `≥ seqused_k` are zero-filled and never loaded. Shared memory uses a 16-byte
  XOR swizzle (`chunk ^ (row & 7)`) so `ldmatrix` is conflict-free. The next
  tile is prefetched into registers while the current one is computed (SM75
  has no `cp.async`).
- **No global scratch.** S and P exist only in registers; there are no split-KV
  buffers. Shared memory is 16 KiB per CTA.

The build output records the following (NVRTC 12.8, see `cubin/manifest.json`):

| variant | threads | BLOCK_Q | regs | spills | HMMA.1688.F32 / KV tile | LDSM / LDSM.T |
|---|---|---|---|---|---|---|
| `tg2_n32` (default) | 256 | 32 | 226 | 0 | 128 | 16 / 16 |
| `tg1_n32` | 128 | 16 | 252 | 0 | 128 | 16 / 16 |

I tried `BLOCK_N=64` and dropped it: it needs 255 registers and spills 288 B.
In the SASS, the loop body holds the prefetch `LDG.128`, then all
`LDSM`/`HMMA`, then `BAR`/`STS.128`/`BAR`, so nothing was hoisted out of the
loop.

## Contract and fallback

The kernel supports exactly this case:

- dense causal attention;
- FP16 Q/K/V/out, `head_dim = 128`, `num_q_heads = 4 × num_kv_heads`;
- `q`/`out` of shape `[tokens, heads, 128]` with any even token/head strides
  and unit dim stride;
- K/V of shape `[blocks, block_size, kv_heads, 128]` with any 16-byte-aligned
  strides (the stock v0.34.0 views `kv_cache.transpose(1,2).split(128, -1)`,
  in HND or NHD physical order);
- int32 `cu_seqlens_q`, `seqused_k`, and `block_table` (any row stride);
- an SM75 device.

When `QWEN_T4_TENSOR_ATTN=1` is set, `register()` rebinds the
`unified_attention` name inside `vllm.v1.attention.backends.triton_attn`, and
nowhere else. The wrapper hands the call to stock, with the same argument
objects and without touching `out`, when any of these hold:

- the call uses positional arguments, or a keyword is unknown or missing;
- any of `softcap`, sliding window (`window_size ≠ (-1,-1)`), `chunk_lookback`,
  ALiBi or ALiBi-sqrt, `qq_bias`, sinks, `mm_prefix_range`, R-SWA, an FP8 or
  per-token-head KV mode (`kv_quant_mode ≠ NONE`), `q_descale`,
  `output_scale`, `use_td` or non-bool `causal` is set;
- `max_seqlen_q < QWEN_T4_TENSOR_ATTN_MIN_QUERY` (default 65, so decode,
  EAGLE verification and short chunks stay stock);
- `VLLM_BATCH_INVARIANT` is on;
- a CUDA graph is being captured;
- the dtype, shape, stride, alignment, device or compute capability doesn't
  match;
- the kernel failed to load or launch (this disables the kernel for that
  device; a failed launch writes nothing).

`k_descale`/`v_descale` and the split-KV scratch arguments are accepted
because the stock kernel ignores them in `KVQuantMode.NONE`.
`COUNTS` records each decision.

**Living alongside `plugins/t4_prefill`.** I did not touch that plugin. The
wrapper falls back to the function it wrapped. If the ops-module
`unified_attention` is rebound later, for example by another hash-pinned
patch, fallbacks follow the newer function so it isn't bypassed. If both
plugins are enabled, qualified calls run this kernel, and only the remaining
calls reach the other plugin's tuned launch. Enable one at a time when
comparing them.

## Build, run, test

```bash
# Offline build (no GPU; needs libnvrtc.so.12, e.g. pip nvidia-cuda-nvrtc-cu12)
python plugins/t4_tensor_attention/qwen_t4_tensor_attention/build.py
python plugins/t4_tensor_attention/qwen_t4_tensor_attention/build.py --check

# CPU tests (lane model vs reference, ABI, guards, fallback, manifest, rebuild)
python -m pytest -q plugins/t4_tensor_attention/tests

# On a T4: correctness + CUDA-event timing, stock vs candidate vs FP32 reference
python scripts/bench_t4_tensor_attention.py --tp 1 --check-dispatch --out t4ta-tp1.json
python scripts/bench_t4_tensor_attention.py --tp 2 --out t4ta-tp2.json

# Optional vLLM integration (off unless QWEN_T4_TENSOR_ATTN=1)
pip install ./plugins/t4_tensor_attention
QWEN_T4_TENSOR_ATTN=1 vllm serve ...  # QWEN_T4_TENSOR_ATTN_VARIANT=tg1_n32 to switch
```

No compiler runs on the GPU host. The runtime loads the shipped cubin only if
the manifest's `source_sha256` matches `kernel.cu` and the cubin's sha256
matches the manifest. Otherwise it refuses and falls back to stock, unless
`QWEN_T4_TENSOR_ATTN_ALLOW_NVRTC=1` allows an in-process NVRTC build.

The bench runs four cases, each in both KV layouts, at TP1 heads (32q/8kv) or
TP2 heads (16q/4kv), with block size 16:

- `paged_mixed`: decode rows, small prefills and a 2048-token prefill in one
  batch;
- `chunk_offset`: q offsets up to 4096 and odd tails;
- `long_chunk`: 2048 queries at an 8192 context;
- `long_prefill`: 4096 tokens from scratch.

For each case it reports:

- max/mean absolute error vs the FP32 reference;
- the NaN count (poisoned cache, block-table padding and output catch
  over-reads and missed writes);
- the candidate-vs-stock difference;
- the median, min and p90 of per-iteration CUDA-event times, with Python
  launch overhead included for both paths;
- a "derived TFLOP/s" figure, which is the causal FLOP count divided by those
  times and nothing more.

It also records how many `mma.sync` (PTX) and `HMMA` (SASS) instructions the
stock Triton kernels it compiled contain, so the claim that "stock uses no
MMA on SM75" is measured in the same run. `--check-dispatch` verifies two
things. A qualified wrapped call must be bit-identical to the direct
candidate. A sliding-window call and a softcap call must both be
bit-identical to stock.

## Verification

**Local build and CPU checks**

- The NVRTC 12.8 build compiles, and rebuilding gives byte-identical cubins.
- ptxas reports 0 spills, and the SASS contains `HMMA.1688.F32` for both
  GEMMs plus `LDSM`/`LDSM.T`.
- The lane-level NumPy model of `kernel.cu` matches the FP32 reference
  (max abs error < 4e-3) in 4 configurations: HND and NHD layouts × 1 and 2
  token groups. The model emulates `ldmatrix` (incl. `.trans`) and
  `mma.m16n8k8` from the PTX ISA fragment tables, the grid mapping, paged
  loads, swizzle, mask and online softmax. The test catches three injected
  bugs (an off-by-one mask, V loaded without `.trans`, and an unswizzled
  read).
- Guard reasons are checked, and unqualified calls reach stock with identical
  arguments and an untouched `out`.
- The ctypes `Params` layout matches the C struct.

**Hardware checks on two T4s**

- The GPU microbenchmark used FP16, TP2 head counts, an NHD KV layout and a 64-token cache block. Across the four cases, the selected variant had zero NaNs and maximum absolute error of 0.001122 against the FP32 reference.
- A supported call produced the same bits through the wrapper and direct native dispatch. Sliding-window and softcap calls produced the same bits as stock through fallback.
- Both tensor-parallel ranks reported increasing native dispatch counts during the official run. The native server passed the public quality threshold. The plain native target matched stock on all 16 probes. The EAGLE3 comparison is documented separately. [Dispatch counts](../../experiments/native-attention-v1/fp16-tp-eagle3-tensor-attention/attention-dispatch.json) · [Greedy comparison](../../experiments/native-attention-v1/summary.json)

## Limitations

- Supports head dimension 128 and FP16. One native launch handles four query heads per KV head. The experimental 30B path handles eight by passing two zero-stride views backed by the same cache to the four-head kernel. BF16, FP8/INT8 KV,
  sliding window, softcap, ALiBi, sinks, non-causal attention and prefix-LM
  all fall back to stock.
- The cubin targets `sm_75` only and will not load on any other architecture.
  It is an NVRTC 12.8 cubin with no PTX JIT, so it relies on CUDA 12.x
  minor-version driver compatibility.
- Occupancy is 1 CTA (8 warps) per SM for `tg2_n32` and 2 CTAs (4 warps each)
  per SM for `tg1_n32`, because register use is high: 64 FP32 O-accumulators
  plus 32 Q-fragment registers per thread. I have done no tuning: Q is not
  staged through shared memory, and there is no multi-stage pipeline or
  split-KV for long single sequences with few q-blocks.
- Every causal q-block goes through one CTA. Grid order is by sequence, not
  longest-first, so tail imbalance is possible in mixed batches.
- Decode rows inside a mixed batch run in a 16/32-token tile with 1 valid
  token. This is correct but wasteful; stock behaves the same way in its 2D
  path.
- CUDA-graph capture falls back to stock, because grid size and `num_seqs`
  are host scalars baked into the launch. This is fine for vLLM piecewise
  graphs, where attention runs eagerly.
- Each call has some Python and ctypes launch overhead (struct packing plus
  `cuLaunchKernel`), so short prefills are gated out by default.

## Sources and licenses

- **NVIDIA PTX ISA**, sections on the `mma.m16n8k8` fragment layouts,
  `ldmatrix`, `ex2` and `cvt`. I used it as documentation only and copied no
  code. <https://docs.nvidia.com/cuda/parallel-thread-execution/>
- **FlashAttention-2** (T. Dao, arXiv:2307.08691): the online-softmax tiling
  algorithm. I used the paper only and copied no code; the reference
  implementation is BSD-3-Clause. <https://arxiv.org/abs/2307.08691>
- **vLLM v0.34.0** (Apache-2.0). I read the interface and copied no kernel
  code:
  - the `unified_attention` signature;
  - the `TritonAttentionImpl.forward` call and KV view construction;
  - the `KVQuantMode.NONE` descale semantics;
  - the `T // BLOCK_Q + num_seqs` grid bound and its sequence search.

  `testing.stock_kwargs` mirrors the keyword set of that call. I checked the
  local source against the sha256 pinned in `plugins/t4_prefill`
  (`4f376e7a…`). <https://github.com/vllm-project/vllm/tree/v0.34.0>
- **NVRTC 12.8** (`nvidia-cuda-nvrtc-cu12`, NVIDIA CUDA EULA) is used only as
  the build tool. The cubins are build outputs, and no NVIDIA library is
  bundled.
- **nvdisasm** from the Triton 3.5.1 wheel (NVIDIA tool, NVIDIA license) is
  used only for the optional SASS histogram.
- **Not used:** CUTLASS (BSD-3-Clause) and the CUDA WMMA headers. The pip
  `cuda_runtime` `mma.h` ships without its `crt/mma.h`, and inline PTX keeps
  the source self-contained.
- **This plugin's own license** is not set, because the repository has no
  license file. The owner should choose one.
