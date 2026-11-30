# Qwen3-8B on two Kaggle T4s

The leading measured configuration serves Qwen3-8B in FP16 across two T4s on port 8000. The Red Hat EAGLE3 head proposes three tokens, which Qwen3-8B verifies with standard acceptance. It scored **+71.6** against the published reference in a fresh Kaggle session and reached health in **784.81 s**. An independent run scored **+65.8** against the published reference and **+53.1** against the organizer baseline on the same pair of T4s.

## Start in a clean notebook

Select **GPU T4 ×2**, enable internet and attach the [contest kit](https://www.kaggle.com/datasets/gefghfhrgbnrtbrtbrt/devops-contest-inference-2xt4). Attach the private `wefffwe/qwen3-inference-source` dataset alongside the contest kit. The private notebook also mounts the wheel cache, the official Qwen mirror and the EAGLE3 weight cache. Run this command in a Bash cell. It returns when the endpoint is healthy and leaves the server running for subsequent cells.

```bash
origin=$(python -c 'import time; print(time.monotonic())') && nvidia-smi -L && bundle=$(find /kaggle/input -name qwen3.bundle -type f -print -quit) && test -f "$bundle" && git clone -q -b main "$bundle" /kaggle/working/qwen3 && git -C /kaggle/working/qwen3 checkout -q c9619a41f4615def640310598476671e4e53c821 && python /kaggle/working/qwen3/scripts/launch.py fp16-tp-eagle3 --origin "$origin"
```

The launcher copies the attached kit to `/kaggle/working/contest-kit`. Code, model downloads, package installation and engine initialization count toward the 900-second readiness budget. Weights are cached outside notebook outputs. The AWQ comparison notebooks attach a public [AWQ mirror](https://www.kaggle.com/datasets/raufrahim/qwen3-8b-awq). Before loading it, the launcher checks the SHA-256 and length of every model shard, tokenizer file and configuration file against the pinned Hugging Face snapshot. Without a matching mount it downloads the pinned official weights. The baseline uses the organizers' own installation, download and launch script. The paired runner allows that FP16 reference up to 1,800 seconds for startup. The candidate limit is 900 seconds. If the reference fails, the runner records the failure and continues candidate measurements against the published baseline.

The FP16 candidate profiles also accept the public Kaggle mirror `natmin322/qwen3-8b`. An offline Kaggle CPU run verified all 12 files, including the five original shards (16,397,431,693 bytes total), against the pinned official Qwen revision in 142.23 seconds. Candidate startup verifies the mount before loading it and falls back to Hugging Face when needed. The organizer baseline continues to use its supplied script. [Public FP16 mirror](https://www.kaggle.com/datasets/natmin322/qwen3-8b) · [Verification report](experiments/fp16-mirror-verification.json)

### Cold-start package cache

On two fresh four-CPU Kaggle workers with internet disabled, verifying all original FP16 and EAGLE3 files while installing the same wheels into an empty directory took **327.68 s**, compared to **422.80 s** sequentially. The difference was **95.11 s (22.5%)** in preparation. Each mode ran once on a separate worker. The new launcher performs both operations concurrently and waits for both before starting vLLM. [Sequential measurement](experiments/startup-preparation/serial.json) · [Concurrent measurement](experiments/startup-preparation/overlap.json)

A private Kaggle CPU run resolved vLLM 0.34.0 into **199 Linux wheels, 4.21 GB in total, in 125 seconds** including SHA-256 generation. The startup script recognizes the attached wheel manifest and asks pip to install from local wheels. It falls back to public PyPI when the cache is absent or incompatible. The preparation duration measures the CPU packaging task. GPU readiness is measured separately. [Wheel preparation notebook](https://www.kaggle.com/code/wefffwe/qwen3-t4-wheel-cache)

A second Kaggle CPU session with internet disabled verified the mounted checkpoint bytes in **44.37 s**, then installed all dependencies into an empty directory in **270.55 s**. Both operations together took **314.92 s**. The subsequent clean T4 run reached health in 390.7 s from the first launch command. [Offline run](https://www.kaggle.com/code/wefffwe/qwen3-t4-offline-preflight) · [Raw measurements](experiments/offline-preflight.json) · [Wheel versions and SHA-256](experiments/wheel-manifest.json)

A second inspection used NVIDIA cuobjdump on the exact cached wheels. PyTorch and vLLM both contain native SM75 code. Within the vLLM SM75 symbol table, 314 lines reference Marlin, including GPU kernel entry points. Bundled FlashAttention 2 contains SM80 code. Both T4 TP workers logged MarlinLinearKernel for AWQ and TRITON_ATTN for attention. [Runtime log](experiments/paired-v2/awq-tp/server.log) [Binary inspection](experiments/wheel-architectures.json) · [Kaggle audit](https://www.kaggle.com/code/wefffwe/qwen3-t4-native-kernel-audit)

## How requests reach the GPUs

The FP16 EAGLE3 configuration uses one vLLM server with tensor parallelism across both cards. It enables prefix caching and chunked prefill, uses a 2,048-token iteration budget, admits up to 64 active sequences and sets the GPU memory utilization target to 0.92. All requests use the same Qwen3 target, head and acceptance policy. Both API endpoints and their streaming responses are implemented by vLLM.

### Earlier replica design

Each AWQ worker sees one T4. The router selects the worker with fewer outstanding requests. On a tie, it hashes the first user turn, or the first part of a completion prompt. Follow-up turns can therefore reuse cached attention keys and values when both workers have capacity. The common system prompt can be cached on both cards. Requests stay assigned until the response finishes or the client disconnects. The router forwards the original JSON and streams bytes from vLLM as they arrive, including the engine's terminal usage event. It does no token counting or model selection.

The two workers use FP16 activations, 4-bit weights, the same checkpoint and the same sampling implementation. Each has a 16,384-token context limit, a 2,048-token scheduler budget per iteration, a 64-sequence cap and a 0.92 GPU memory utilization target. These are candidate settings. Chunked prefill is intended to keep long input batches from stalling active decodes. Independent replicas avoid tensor-parallel communication across PCIe at the cost of duplicating the weights.

The [Russian engineering review](docs/research-ru.md) derives KV capacity and score limits, compares serving architectures, and links the relevant papers and vLLM implementation.

## Measurements

| Run | S1 good/min | S2 good/min | S3 good/min | S4 good/min | Public accuracy | Score |
|---|---:|---:|---:|---:|---:|---:|
| Organizers' published FP16 TP2 reference | 54.50 | 3.30 | 2.20 | 55.00 | 226/300 (75.33%) | 0 by definition |
| Organizer baseline on the EAGLE3 pair | 55.25 | 3.30 | 3.20 | 55.00 | 225/300 (75.00%) | +8.1 against the published reference |
| FP16 TP2, EAGLE3 with three draft tokens | **90.75** | **3.50** | **6.60** | **87.50** | **226/300 (75.33%)** | **+65.8** published, **+53.1** same session |
| FP16 TP2, EAGLE3 clean Kaggle run v6 | **93.00** | **3.90** | **6.40** | **89.50** | **226/300 (75.33%)** | **+71.6** against the published reference |
| AWQ replicas, clean Kaggle run v5 | 66.50 | 3.00 | 4.00 | 72.00 | 217/300 (72.33%) | **+24.5** against the published reference |

The EAGLE3 run recorded 0.0% request errors. Both GPUs averaged at least 99.09% utilization in S1, S2 and S4. The engine became healthy in 280.5 s after earlier profiles had populated the session caches. The clean run in version 6 reached health in 784.81 s from the first command, 115.19 s inside the startup limit. [Paired Kaggle trial](https://www.kaggle.com/code/wefffwe/qwen3-t4-fp16-eagle3/versions/1)

Version 6 finished the four official scenarios on one uninterrupted server. It had zero errors across 685 requests. In S2, 39 of 64 documents met the 207-second deadline. Both T4s averaged at least 99.12% utilization in each required scenario. All four API routes passed. The streaming checks generated exactly 32 tokens in both API formats, with multiple text events and terminal usage. [Executed private notebook](https://www.kaggle.com/code/wefffwe/qwen3-8b-inference-on-two-t4s/versions/6) · [Raw results and recomputed score](experiments/clean-eagle-v6/summary.json) · [API checks](experiments/clean-eagle-v6/api-check.json)

Comparing the clean server with the earlier session's plain FP16 control, 11 of 12 greedy responses matched exactly. On the Python tuple completion the two paths agreed for the first 12 generated tokens and then selected IDs 1565 and 508, respectively. Both emitted 64 tokens and finished on length. The optional paired-run flag `--trace-completions` makes a second pass on the six completion probes and saves the top token log probabilities at each position. It also records whether requesting probabilities changed the greedy path. An independent CPU calculation using the verified original weights and FP32 accumulation ranked those same two tokens first and second, only **0.002804 logits** apart. This supports a near tie at the first divergence. Exact logit values on the original T4s were not captured. [CPU margin report](experiments/clean-eagle-v6/greedy-margin-cpu.json) · [Reproduce the CPU calculation](https://www.kaggle.com/code/wefffwe/qwen3-greedy-token-margin/versions/1) [Clean token capture](experiments/clean-eagle-v6/fp16-tp-eagle3/greedy-tokens.json) · [Control token capture](experiments/eagle-v1/fp16-tp-matched/greedy-tokens.json)

The matched FP16 control and three-token EAGLE3 produced the same 667 generated token IDs, usage counts and finish reasons on 12 greedy probes across both endpoints. The dynamic experiment also matched the control on all probes. Its proposal depth fell from 3 to 1 at five active requests and to 0 at 17. S2 improved to 3.70 good/min, but S1 fell to 51.25 and S4 to 55.50. It scored +25.7 against the published baseline and +16.1 in the same session. [Matched captures and reproduced scores](experiments/eagle-v1/summary.json) · [Greedy check](experiments/eagle-v1/fp16-tp-eagle3/greedy-check.log)

For fixed depth 3, the target accepted 59.36% of draft tokens in S1, 33.05% in S2, 52.03% in S3 and 54.95% in S4. In S2, the per-request mean queue time was 140.83 s across all 64 documents. The corresponding prefill and decode counters averaged 7.44 s and 36.24 s. This motivated testing prompt-length-aware queue ordering. [Raw engine counters](experiments/eagle-v1/fp16-tp-eagle3/engine-metrics.jsonl)

In the clean EAGLE3 run, 18 of the 25 S2 misses received their first token after the 207 s deadline. The other seven received a first token in time and finished late. The identical static EAGLE3 settings yielded 13,632 prefix-hit tokens in this S2 run versus zero in the paired run. Cache reuse and the number of timely documents varied between sessions. [Clean request timings](experiments/clean-eagle-v6/fp16-tp-eagle3/run.json) · [Clean engine counters](experiments/clean-eagle-v6/fp16-tp-eagle3/engine-metrics.jsonl)

The unmodified W8A8 two-replica control completed its official workload and scored +13.5 against the published baseline and +10.0 against its same-session baseline. It served 44 of 64 long documents on time but reached only 2.20 good/min in S3. S1 and S4 measured 59.25 and 62.50 good/min, respectively. Quality was 223/300. These numbers come from the live score output of the private trial while the remaining profiles run. [Kaggle W8A8 comparison](https://www.kaggle.com/code/wefffwe/qwen3-t4-gptq8-paired/versions/1)

The clean version 5 run reached health in 390.7 s. Per-card mean utilization was 100% and 100% in S1, 100% and 93.41% in S2, and 98.25% and 99.12% in S4. Thirty of 64 S2 requests finished within 207 s. The FP16 control in the separate paired trial scored 227/300, giving a quality floor of 218/300 for that comparison. The AWQ result from the clean run is one question below that floor. [Complete Kaggle run](https://www.kaggle.com/code/wefffwe/qwen3-8b-inference-on-two-t4s/versions/5)

The public reference comes from `baseline.json` in version 1 of the kit. The lowest passing public accuracy against that reference is 217/300. The benchmark also requires at least +20 score, and each T4 must average at least 50% utilization in S1, S2 and S4. A same-session baseline and candidate run are needed to establish the participant's speedup.

### Paired Kaggle measurements

| Session | Profile | Correct | Published score | Same-session score |
|---|---|---:|---:|---:|
| paired-v2 | [baseline](experiments/paired-v2/baseline/score-published.txt) | 227/300 | +0.0 | +0.0 |
| paired-v2 | [tp-batch](experiments/paired-v2/tp-batch/score-published.txt) | 228/300 | +0.0 | +0.9 |
| paired-v2 | [awq-replicas](experiments/paired-v2/awq-replicas/score-published.txt) | 216/300 | +0.0 | +0.0 |
| paired-v2 | [awq-tp](experiments/paired-v2/awq-tp/score-published.txt) | 218/300 | +19.5 | +24.5 |
| paired-v2 | [awq-replicas-seqs16](experiments/paired-v2/awq-replicas-seqs16/score-published.txt) | 216/300 | +0.0 | +0.0 |
| fp16-v1 | [baseline](experiments/fp16-v1/baseline/score-published.txt) | 225/300 | +5.4 | +0.0 |
| fp16-v1 | [tp-memory](experiments/fp16-v1/tp-memory/score-published.txt) | 226/300 | +6.2 | +0.7 |
| fp16-v1 | [pp2](experiments/fp16-v1/pp2/score-published.txt) | 227/300 | +0.0 | +0.0 |

In the repeat AWQ replica run, three CRUXEval verdicts changed compared with clean version 5. Two changed from correct to incorrect and one improved. The other 200 verdicts matched. For TP2 AWQ, 17 of 64 documents met the 207-second limit. Fifteen missed it before the first token arrived. Another 32 received a first token within the limit and still finished late. The vLLM counters cover 64 requests and zero preemptions during S2. Per-request averages from the cumulative counters were 129.75 s of queue time, 9.33 s of prefill and 105.15 s of decode. [S2 counters](experiments/paired-v2/awq-tp/engine-metrics.jsonl)

| Hypothesis | Expected effect | Test | Observation and conclusion |
|---|---|---|---|
| EAGLE3 with target verification can amortize a target pass over multiple emitted tokens | Improve decode efficiency while keeping the original target weights | Three proposed tokens against full-precision TP2 in the same session | +53.1 relative to the organizer server and +65.8 against the published reference. S2 gained 0.2 good/min, versus gains of 35.5, 3.4 and 32.5 in S1, S3 and S4. |
| A larger prefill budget could help AWQ on long documents | Increase S2 completions within 207 s | AWQ TP2 with 4,096 versus 2,048 tokens per iteration | S2 fell from 1.50 to 1.10 good/min. Public score +6.7 at 217/300. The 2,048 run scored zero at 214/300. [Full reruns](experiments/awq-tp-v1/summary.json) |
| A 32-sequence limit might help AWQ under memory pressure | Improve S2 without severe burst losses | AWQ TP2 with 32 versus 64 active sequences | S2 improved from 1.50 to 2.10 good/min while S4 fell from 73.50 to 26.50. Quality was 215/300 and score was zero. [Full reruns](experiments/awq-tp-v1/summary.json) |
| Reduce draft communication by selecting before expanding the vocabulary | Send two numbers per rank and row at each greedy drafting step | Three-token EAGLE3 with upstream vocab-parallel argmax and the original draft-to-target ID map | CPU equivalence on two ranks includes tied maxima. The pinned head maps 32,000 draft IDs strictly increasingly into 151,936 target IDs. T4 benefit awaits full measurement. [vLLM reduction](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/logits_processor.py) |
| An exact packed representation could fit full-precision weights on each card | Avoid tensor-parallel communication without quantizing the original values | Pack and decode every one of the 8,190,735,360 BF16 weights on Kaggle CPU | Payload fell from 16,381,470,720 to 12,613,874,400 bytes, or 11.75 GiB per copy. Every full block decoded bit-for-bit. The Triton fused GEMV passed CPU interpreter comparisons and 28 kernel specializations compiled to native SM75 cubins. Hardware latency and KV capacity require separate measurement. [399-tensor report](experiments/lossless-storage.json) · [Reproduction script](scripts/probe_lossless_storage.py) |
| A diffusion draft can propose several positions in parallel | Reduce draft latency at low concurrency and keep three proposals at high concurrency | Public Z Lab Qwen3-8B DFlash (MIT, block size 16) with ordinary target verification, TP2 and a matched greedy capture | GPU score pending. The authors describe a mixture of Nemotron Post-Training Dataset v2 and CodeAlpaca prompts with target-generated responses. They do not publish sample IDs for this checkpoint. [Checkpoint](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16/tree/9b41424b7109f9c5413454f481b09a82b85333f4) · [Paper, section 5.1](https://arxiv.org/html/2602.06036v1) |
| Running a verified draft per quantized replica can combine independent T4 scheduling with faster decode | Remove inter-GPU collectives and improve single-request latency | Compare the strongest quality-passing W8A8, GPTQ8 or MLP-only AWQ replica control to the same replicas with EAGLE3 K=3 | Pending full GPU run. Both replicas use the same target, head and tokenizer. The unchanged quantized control supplies greedy token IDs for the paired check. |
| Sparse input embedding lookups may work from pinned host memory | Reclaim GPU memory for KV blocks while paying PCIe traffic only for the selected rows | Compare FP16 TP2 and FP16 EAGLE3 with the original input tables mapped through vLLM UVA. Dense output heads stay in GPU memory. | The original target and head differ at 622,271,839 of 622,329,856 FP16 entries. Each table is 1,244,659,712 bytes across TP ranks. Hardware KV capacity, cold startup and score remain to be measured. [Full embedding comparison](experiments/fp16-eagle3-embeddings.json) · [vLLM UVA implementation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/offloader/uva.py) |
| TP2 ranks can split sampling and speculative verification by request | Reduce repeated target-logit communication and verification on busy batches | Compare FP16 and FP16 + K=3 EAGLE3 with the upstream batch-sharded sampling option, keeping model and standard rejection fixed | Awaiting full measurements. The target sampling path and the local draft argmax are independent experiments. [Pinned vLLM implementation](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/batch_shard.py) |
| Reading queued prompts with resident KV blocks first may improve long-document goodput | Reuse completed prefix blocks before eviction | Unchanged EAGLE3 K=3 plus a 64-request cache-aware admission window, with vLLM's default 50% cache-occupancy threshold | In the two existing controls, S2 reused 0 and 13,632 tokens. The window experiment needs a full T4 comparison. [vLLM scheduling policy](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2790) |
| Fusing normalization of queries and keys with rotary embeddings may reduce GPU launches and memory traffic | Test at low concurrency and under long prefills | Plain FP16 and EAGLE3 with the single vLLM compilation pass enabled, compared with the existing pair | The leading server has the pass disabled. The shipped CUDA library contains four SM75 FP16 kernels for head dimension 128. Disassembly shows 168–344 instructions with global loads and stores. [Binary and queue audit](experiments/serving-primitives.json) Verify kernel dispatch, quality, greedy parity, cold startup and full score on T4. [Qwen attention](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3.py) · [CUDA implementation](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/fused_qknorm_rope_kernel.cu) |
| Quantizing MLP weights while keeping attention dense may free KV space with less loss of quality | Combine mixed-precision TP2 with verified drafting | Compare `mlp-awq-tp` and `mlp-awq-tp-eagle3` on the same GPU pair and original tokenizer | The plain TP2 control reached 226/300 in the live quality output. On 329 teacher-forced positions in twelve original passages, MLP-only AWQ matched the original top token in 296 cases, full AWQ in 290. Mean KL fell from 0.0932 to 0.0675. [CPU distributions](experiments/weight-fidelity.json) Full EAGLE3 performance is unmeasured. |
| Per-token, per-head INT8 KV may admit additional documents alongside an FP16 target | Compare FP16 and EAGLE3 with the same INT8 cache to their FP16-cache controls | Four original passages, 36 layers, duplicate-control CPU fidelity check before the full T4 trial | 271/281 next-token choices matched the FP16-cache control, versus 281/281 for the duplicate. Mean KL 0.00596. The test used teacher-forced contexts of 57–97 tokens and FP32 CPU accumulation. Serving quality and long-context behavior require GPU measurements. [Raw fidelity](experiments/kv8-fidelity.json) · [Reproduction](https://www.kaggle.com/code/wefffwe/qwen3-per-head-kv-fidelity/versions/1) |
| Use measured acceptance to choose draft depth | Save two draft passes when the target rarely accepts the extra tokens | Starting with K=3, track accepted positions two and three over a rolling exponential average. Use K=1 while the average is low, and probe K=3 every eighth drafting step. Standard verification and request ordering stay the same. | In the original K=3 run, the third token survived 43.1% of S1 drafts, 11.5% in S2, 35.2% in S3 and 37.2% in S4. The controller uses observed acceptance across traffic. GPU score pending. [Engine counters](experiments/eagle-v1/fp16-tp-eagle3/engine-metrics.jsonl) |
| A 4,096-token iteration budget admits longer prefills | Better S2 goodput, possible S1/S4 TTFT regression | `tp-batch` versus stock TP2 | S2 rose from 2.90 to 3.00 good/min and same-session score reached +0.9. S1, S3 and S4 matched the control. |
| Two FP16 pipeline stages reduce inter-GPU transfers during decode | Lower PCIe traffic, possible S3 latency loss from pipeline bubbles | `pp2` versus FP16 TP2, same checkpoint | S3 fell from 2.80 to 1.80 good/min and S1 fell from 55.25 to 34.25. Score +0.0. |
| A smaller prefill budget favors interactive decodes | Shorter TPOT tails during S1/S4, possible S2 slowdown | `tp-batch-small` (1,024 tokens) versus stock TP2 | Pending GPU measurement |
| Prefix reuse reduces repeated prefill | Better S1/S4 goodput | `tp-prefix-off` versus stock TP2 with prefix caching | Pending GPU measurement |
| Restricting batch concurrency avoids long decode steps | Lower TPOT at peak concurrency | `tp-seqs` (32 sequences) versus stock TP2 | Pending GPU measurement |
| Changing the GPU memory target alters KV capacity | Observe cache block count, preemptions and in-window completions | `tp-memory` (0.94) versus stock TP2 | S2 rose from 3.30 to 3.40 good/min. Same-session score +0.7. |
| Chunking allows decodes to progress during long prefills | Lower burst TTFT | `tp-chunk-off` versus stock TP2 | Pending GPU measurement |
| Separating quantization from topology reveals which change helps | Identify where bandwidth or communication dominates | `fp16-tp-matched` → `awq-tp` keeps TP2 and the same scheduler. Then `awq-tp` → `awq-replicas` keeps the AWQ model and per-engine settings | Pending GPU measurement |
| Reusing a replica's KV blocks can beat strict shortest-queue routing | Higher S1 prefix hits without an S4 load imbalance | `awq-replicas-locality` remembers up to 4,096 first-turn digests after successful responses and allows a warm worker to be one request busier at selection | Pending GPU measurement |
| INT8 KV cache can retain more long contexts | Fewer S2 preemptions, with a possible quality or decode penalty | `awq-replicas-kv8` changes only `--kv-cache-dtype int8_per_token_head`; compare against the AWQ replicas with FP16 KV. [vLLM Triton attention backend](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_attn.py) | Pending GPU measurement |
| Bounding active sequences reduces KV preemption in long document batches | More S2 documents meet 207 s | `awq-replicas-seqs16` admits 16 active sequences per worker versus 64, with the same waiting queue | S2 fell from 2.80 to 2.70 good/min. S4 fell from 70.50 to 26.00, with 216/300 correct. |
| Target-verified n-gram proposals can accelerate decode without a second model | Higher S3 goodput if enough proposed tokens are accepted, potential extra work in bursts | `awq-replicas-ngram` versus `awq-replicas`, K=3, maximum lookup length 4 | Pending GPU measurement |
| The target and draft could share the input embedding if both store the same FP16 inference values | Save 1.16 GiB per replica | Compared all 622,329,856 entries of the pinned AWQ and Red Hat head on Kaggle CPU, after conversion to FP16 | 622,271,839 entries differed. Maximum absolute difference 0.1171875. Keep the original head embedding in the matched trial. [Raw comparison](experiments/eagle3-embeddings.json) |
| Two AWQ replicas can outperform FP16 TP2 on PCIe | Greater goodput at similar quality | First `awq-single` for API and quality, then `awq-replicas` under full load | +24.5 on the clean run. S1, S3 and S4 improved. S2 fell to 3.00 good/min. Quality was exactly at the published floor. |

vLLM 0.34.0 already enables prefix caching and chunked prefill. Its default OpenAI serving budget for a T4 is 2,048 tokens. The TP trial doubles it to 4,096 while keeping the other launch settings from the baseline. [vLLM engine defaults](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py)

### Reproduce an experiment

From the checked-out repository on Kaggle:

```bash
python scripts/check_api.py
python scripts/measure.py
```

`check_api.py` exercises both generation endpoints, streaming and non-streaming, checks 32 requested tokens against the engine's usage, and prints first/last text arrival times. `measure.py` runs the unchanged public quality client at concurrency 32, then runs the official load client once in S3 → S1 → S2 → S4 order. It stores quality, per-request records, the published-reference score, server and client logs, per-GPU telemetry, package versions, git revision, kit hashes and readiness time under `/kaggle/working/results/<timestamp>-<profile>/`. Raw GPU samples also include SM clock, power and temperature to help interpret throttling. GPU means use samples between the printed start and the earlier of scenario completion or the scoring-window end. At each scenario boundary, `engine-metrics.jsonl` also saves per-worker prefix cache counters, preemptions, queue and decode times, and speculative acceptance counters where exposed. Compare end-minus-start for counters; the sample timestamp is recorded separately from the load generator marker. This matters for S2 because its fixed ten-minute denominator can exceed the actual batch duration.

To test wiring, use `python scripts/measure.py --smoke`. This saves a scaled load run in a separate directory and skips scoring. To compare two full runs in the same Kaggle session:

```bash
python scripts/launch.py --stop    # if a candidate is already running
python scripts/launch.py baseline
baseline=$(python -c 'import json; print(json.load(open("/tmp/qwen3-contest-active.json"))["folder"])')
python scripts/measure.py
python scripts/launch.py --stop
python scripts/launch.py awq-replicas
python scripts/measure.py --baseline "$baseline"
```

To collect the organizer baseline, a TP batch-budget trial, the single-card AWQ API/quality preflight and the dual-replica trial consecutively, run `python scripts/paired.py` in a fresh two-T4 session. Each full candidate is scored against both references. Individual profiles can be passed as positional arguments.

### Scheduling, speculation and 8-bit weights

The `fp16-tp-long-admission` and `awq-tp-long-admission` trials test whether the first wave of long documents can finish earlier. When the first waiting prompt exceeds the 2,048-token iteration budget, the scheduler allows admissions up to eight active long requests. It preserves FIFO order and uses the normal vLLM policy when a shorter prompt heads the queue. On the measured AWQ TP2 run, the first late document finished at 214.20 s. Holding all other measurements fixed, increasing S2 from 17 to 18 on-time documents would move the published-reference score from +19.5 to +21.3. This calculation motivates the trial. The new scheduler still needs a full GPU run. [Scheduler implementation](scripts/long_prefill_scheduler.py)

The FP16 TP2 experiment compares `fp16-tp-matched`, `fp16-tp-eagle3` and `fp16-tp-eagle3-dynamic` on one T4 pair. The static profile proposes up to three tokens. The follow-up `fp16-tp-eagle3-k5` changes only that depth to five. The `fp16-tp-eagle3-short-jobs` profile retains depth three and changes only the order of waiting requests, with a dedicated FP16 greedy control. The dynamic profile proposes three at batch sizes 1–4, one at 5–16, and zero at 17–64. Both use standard target verification and compare greedy output tokens with the matched FP16 control. The thresholds are experimental. [vLLM dynamic speculative decoding](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/speculative_decoding/dynamic_speculative_decoding.md)

A matched 1,024-token experiment uses `fp16-tp-batch1024` and `fp16-tp-eagle3-batch1024`. The first is the greedy control for the second. Both keep the same FP16 weights, 64 active slots and tensor parallelism. The smaller iteration budget tests whether limiting each prefill step gives active decodes enough time to finish long documents.

The 8-bit trial compares `gptq8-tp` with `gptq8-replicas` as a potential way to recover quality. Both profiles use the same public GPTQ INT8 Qwen3-8B weights, symmetric groups of 128 and FP16 activations. They load the original Qwen tokenizer at its pinned revision. The checkpoint is third-party and licensed Apache-2.0. [Checkpoint](https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int8/tree/e131f54dea2ba1f99bbee218f75548ed00646cb9) · [Pinned file hashes](scripts/gptq8-files.json)

The `w8a8-tp` and `w8a8-replicas` experiments target document prefill using INT8 matrix multiply on T4. The Apache-2.0 checkpoint uses SmoothQuant followed by GPTQ, static per-channel INT8 weights and dynamic per-token INT8 activations. The publisher identifies the calibration data as the first 512 examples of UltraChat-200k `train_sft`. Both profiles use the pinned official Qwen tokenizer. The two INT8 checkpoints use different calibration recipes, so the paired benchmark compares complete serving configurations. Throughput and accuracy on this workload still need measurement. [Checkpoint and calibration recipe](https://huggingface.co/ramblingpolymath/Qwen3-8B-W8A8/tree/c950738a755f4698d0de6485edb508a9d3585de9) · [SmoothQuant paper](https://proceedings.mlr.press/v202/xiao23c.html)

The CPU-only Kaggle preparation verified all 14 GPTQ INT8 files (9,619,912,417 bytes) in 352.25 seconds. [GPTQ INT8 report](experiments/gptq8-provisioning.json)

A second CPU run verified all 12 W8A8 files (9,454,520,623 bytes) in 75.67 seconds against their pinned SHA-256 hashes. The timer covers download and verification. Engine initialization is measured separately on each GPU run. [Verified file sizes and hashes](experiments/w8a8-provisioning.json)

### Original attention with 4-bit feed-forward layers

The fixed `mlp-awq-replicas` model keeps the attention projections, attention input norms, embeddings and output head from the official Qwen release. Each MLP and its preceding norm come from the official AWQ release. Both workers use the same six shards for every request. The original attention tensors are stored in their source dtype and the engine runs them in FP16. The CPU build verified both source revisions, packed 615 tensors (8,333,912,064 bytes of parameters) and hashed every output file in 143.55 s. `mlp-awq-tp` splits the same weights across both cards. The accuracy and goodput of each layout require a complete GPU trial. [Build report](experiments/attention-awq-build.json) · [Packing script](scripts/build_attention_awq.py) · [AWQ paper](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html)

To rebuild the weights, install PyTorch, safetensors and huggingface_hub, then run `python scripts/build_attention_awq.py --out attention-awq --report build-report.json`. The script accepts the verified mirrors mounted in Kaggle or downloads the pinned official files. Model files carry the original Apache-2.0 license. [Private preparation run](https://www.kaggle.com/code/wefffwe/qwen3-mlp-awq-checkpoint) · [Prepared Dataset](https://www.kaggle.com/datasets/wefffwe/qwen3-mlp-awq)

The optional CPU diagnostic compares next-token distributions across original Qwen, MLP-only AWQ and full AWQ on the same 12 independently written passages. It reports top-1 agreement, KL divergence and next-token negative log likelihood using a shared dense BF16 forward path. Competition eligibility is measured separately by the official GPU evaluator. [Diagnostic code and passages](scripts/probe_precision.py)

### Request ordering and TP communication

`fp16-tp-short-jobs` changes admission order among new waiting requests. Its key adds an estimated service time (prompt tokens / 1024 plus requested output tokens / 32, capped at eight seconds) to arrival time. An arrival more than eight seconds later cannot overtake an already queued request on this estimate. It preserves existing vLLM handling of active decodes, retries and KV-holding requests. The coefficients are experimental. [Queue implementation](scripts/short_job_scheduler.py)

`fp16-tp-nccl` uses the same FP16 model and scheduling settings as `fp16-tp-matched`, with NCCL handling the TP reductions. After all measured workloads have stopped, `python scripts/bench_collectives.py` records PCIe topology and compares the two CUDA-graph all-reduce implementations at Qwen's 4,096-element hidden width. Results are in milliseconds per collective. The benchmark derives from vLLM's Apache-2.0 implementation. [Pinned source](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/benchmarks/kernels/benchmark_device_communicators.py)

### CPU tokenizer check

Using the pinned FP16 tokenizer and its official chat template, the kit’s public system prompt contains 402 tokens. Two different test questions after that prompt shared 410 leading tokens including the chat framing. At a 16-token cache block size that covers 25 complete blocks. The template with `enable_thinking=false` inserts an empty closed thinking segment before generation. These observations validate the template and establish the maximum common prefix for those two probes. In S1 on the clean run, the two workers together recorded 170,048 prefix hit tokens out of 245,784 queried (69.2%). [Per-worker counters](experiments/awq-replicas-kaggle-v5/engine-metrics.jsonl)

### Failed runs

The first trial stopped before executing any code because the notebook lacked a Python kernelspec. The next trial reached the first code cell but failed to resolve github.com at about 45 seconds. A separate launch of the AWQ notebook also stopped at DNS resolution. The diagnostic trial found the contest kit mounted but reported `torch 2.11.0+cpu`, no `nvidia-smi`, and DNS failures for GitHub, Hugging Face and PyPI despite the saved T4 ×2 and internet settings. None of these runs reached model inference.

### EAGLE3 experiment

On 29 November the organizer clarified that the contest is individual and permits EAGLE3, Medusa, MTP, an external draft model and prompt lookup when Qwen3-8B verifies each token with standard acceptance. At temperature zero the generated tokens must match the target's greedy output within numerical noise. The head counts toward the 900-second cold start and its work counts toward per-card utilization. Training excludes the UltraChat test_sft and GovReport test files used by loadgen, GSM8K test, CRUXEval and TriviaQA validation.

`awq-replicas-eagle3` is an experimental profile. It adds the Red Hat Apache-2.0 EAGLE3 head to each AWQ replica and proposes up to three tokens at a time. The publisher names ShareGPT Vicuna Unfiltered and UltraChat-200k as training corpora and reports training with thinking disabled. The authors’ Qwen data loader, committed on July 16 before the July 27 checkpoint release, calls the loader with its training partition and defaults to the SFT subset. This supports use of training data. The card does not give a run-specific split manifest. [Training recipe at release](https://github.com/vllm-project/speculators/blob/fce9ca14ec53e24fff5e085ca0da5257b18891f9/research/eagle3/ge_data/qwenultrachat.py#L20-L34) The FP16 TP2 head runs on T4. AWQ replicas with the head require their own compatibility and accuracy checks. [Pinned public checkpoint and model card](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/tree/08610ffa01dd9f16731fe8f627b85905b6aa51c4)

A Kaggle CPU session downloaded all four pinned files and verified their published bytes against the local manifest in **16.71 seconds**. The safetensors file is 2,044,116,968 bytes. The EAGLE3 launcher resolves the head once for both workers. A mounted copy is hash-checked, with the public Hugging Face snapshot as fallback. GPU loading and engine setup are measured by the notebook readiness timer. [Kaggle preparation run](https://www.kaggle.com/code/wefffwe/qwen3-eagle3-weight-cache) · [Hashes and timing](experiments/eagle3-provisioning.json)

For an end-to-end experiment, run `python scripts/paired.py awq-replicas awq-replicas-eagle3`. This measures the organizer baseline and both candidate servers on one T4 pair. The token checks run after each candidate's full workload so their prompts do not warm its measured caches.

For a token check on its own, run the first probe with ordinary AWQ replicas, then run the second with the EAGLE3 profile on the same hardware. The probes use six original prompts on both endpoints, with ordinary stopping on half the requests and fixed-length generation on the others. They save every generated token ID, report the position of the first difference in each response and exit with an error for any discrepancy. A passing probe covers those 12 responses.

```bash
python scripts/launch.py awq-replicas
python scripts/greedy_parity.py --out /kaggle/working/greedy-target.json
python scripts/launch.py --stop
python scripts/launch.py awq-replicas-eagle3
python scripts/greedy_parity.py --reference /kaggle/working/greedy-target.json --out /kaggle/working/greedy-eagle3.json
```

## Sources and licenses

- vLLM 0.34.0, the OpenAI serving implementation and scheduler. [Source and Apache-2.0 license](https://github.com/vllm-project/vllm/tree/v0.34.0)
- Official Qwen checkpoints, both Apache-2.0. The baseline uses [Qwen3-8B, revision b968826](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). Replicas use [Qwen3-8B-AWQ, revision 4da05a8](https://huggingface.co/Qwen/Qwen3-8B-AWQ/tree/4da05a8edb55c6046cce958586c33b61da07bb79), the publisher's INT4 safetensors. No participant-prepared weights are required.
- aiohttp for HTTP proxying and benchmark clients, Apache-2.0. [Source and license](https://github.com/aio-libs/aiohttp)
- Hugging Face Hub and Transformers for public snapshots and tokenization, and Apache Arrow for benchmark Parquet input, all Apache-2.0. [Hub](https://github.com/huggingface/huggingface_hub) · [Transformers](https://github.com/huggingface/transformers) · [Arrow](https://github.com/apache/arrow)
- The organizers supply the unchanged benchmark code, settings and data references as an attached Kaggle Dataset with the license label “Other (specified in description)”. [Contest kit](https://www.kaggle.com/datasets/gefghfhrgbnrtbrtbrt/devops-contest-inference-2xt4)
