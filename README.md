# Qwen3 inference on two Tesla T4s

[**Open the submission notebook on Kaggle**](https://www.kaggle.com/code/wefffwe/qwen3-8b-inference-on-two-t4s)

The notebook serves Qwen3-8B through vLLM on port 8000. On December 5 the final notebook (version 10) scored **+151.6** against the published baseline, answered **226/300** quality questions correctly and served **902 load requests with 0 errors**. From the start of the launch cell to HTTP health took 637.3 seconds. Both T4s averaged at least 99.10% utilization in each required scenario. A fresh run of the optional Qwen3-30B-A3B configuration scored **+34.1** against its published baseline. [Executed 8B notebook](https://www.kaggle.com/code/wefffwe/qwen3-8b-inference-on-two-t4s/versions/10) · [8B scorer output](experiments/submission-dec5/8b/score-published.txt) · [30B scorer output](experiments/submission-dec5/30b/score-published.txt)

## Start in a clean notebook

Select **GPU T4 ×2**, enable Internet and attach the public contest kit. The submission already has these settings. Run its first code cell once. It unpacks the checksum-verified serving source at revision `2fc054ca037d4d16fb64742597f46214612d3c76`, installs the dependencies, downloads the weights and waits for `/health`. From the unpacked source directory the single server command is

```bash
python scripts/launch.py gptq8-tp-eagle3-short-decode-tensor-attention
```

Run the two remaining code cells in order. They check streaming and ordinary generation on both API routes, then run the organizers’ quality client, all four load scenarios and the scorer on the same server. The full JSONs, GPU samples and scorer output are saved under `/kaggle/working/results/`. The only attached dataset is the public contest kit. Weights and packages download without participant credentials. [Notebook source](notebook/inference.ipynb) · [Contest kit](https://www.kaggle.com/datasets/gefghfhrgbnrtbrtbrt/devops-contest-inference-2xt4)

For the **30B bonus**, open a fresh two-T4 session, change the first cell’s `model` value to `qwen3-30b-a3b` and run all cells. The client then uses the separate 30B reference.

## Measurements

S1, S3 and S4 show completed requests per minute that met the latency limits. S2 counts the documents completed within 207 seconds. Scores in this table use the published baseline for the indicated model.

| Model and run | Ready (s) | S1 | S2 | S3 | S4 | Quality | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| [8B · final notebook v10](experiments/submission-dec5/8b/score-published.txt) | 637 | 133.50 | 64/64 | 10.20 | 109.00 | 226/300 | +151.6 |
| 8B · main notebook v8 | 637 | 131.50 | 64/64 | 10.00 | 106.00 | 226/300 | +147.9 |
| 8B · independent clean repeat | 833 | 130.00 | 64/64 | 10.20 | 107.00 | 224/300 | +148.4 |
| 8B · self-contained run, December 3 | 701 | 133.75 | 64/64 | 10.20 | 108.50 | 226/300 | +151.6 |
| 30B · paired bonus trial | 642 | 84.00 | 64/64 | 10.80 | 86.50 | 239/300 | +30.6 |
| [30B · December 5 replay](experiments/submission-dec5/30b/score-published.txt) | 623 | 88.50 | 64/64 | 11.00 | 88.50 | 237/300 | +34.1 |

Across the eight 8B runs tabulated in the experiment log, the published-reference score ranged from +139.7 to +153.4, with a median of +147.2. In a separate same-card comparison the released 8B configuration scored +135.3. Two disjoint external sets gave the released model 1,594 correct answers out of 2,000, versus 1,596 for the organizers’ server. These sets use MBPP as the code proxy. The contest uses CRUXEval and hidden examples for its final evaluation. [Full run table](docs/experiments.md) · [Paired external quality checks](experiments/short-decode-clean-v1/low-drift-serving.json) · [30B scorer output](experiments/bonus-30b-v1/bonus-native/score-published.txt)

## Serving configuration

vLLM splits the GPTQ8 target across both T4s using tensor parallelism. Prefix caching reuses shared prompt blocks. Chunked prefill schedules long inputs alongside decoding within a 16,384-token context. The native SM75 attention kernels handle long prefill and batched short decode. EAGLE3 proposes up to three tokens at a time and Qwen3-8B verifies them using standard acceptance. All requests use the same target, draft and quantization. [Launch configuration](scripts/serve.sh) · [CUDA implementation](plugins/t4_tensor_attention)

In version 10, 14/16 sequential greedy outputs matched the archived plain-target control. The first differences were on probes 9 and 12. [Version 10 token comparison](experiments/submission-dec5/8b/greedy-comparison.json)

In the independent clean repeat, the speculative server reproduced 14/16 plain-target greedy outputs sequentially and 15/16 concurrently. Comparing first divergences found nearly tied logits and one isolated token choice whose cause remains open. The notebook saves the greedy diagnostic after the full score. [Prefix comparisons](experiments/short-decode-clean-v1/prefix-controls.json) · [FP32 replay of the same prefixes](experiments/short-decode-clean-v1/gptq8-cpu-margins.json)

## Tested hypotheses

| Hypothesis | Test | Measurement | Decision |
|---|---|---|---|
| Native short-decode attention would improve busy batches | Compare both kernels on the same two T4s | S1 rose from 105.75 to 134.75 good requests/min and S4 from 93.50 to 109.00 | Use the native kernel. |
| A deeper draft would reduce decoding time | Compare 2, 3 and 5 proposals with FP16 and native attention | Published scores were +106.6, +112.4 and +85.9 | Use three proposals. |
| Mixed 4/8-bit weights would reduce decode cost | Quantize selected MLP projections and compare against the same-session baseline | The restored model scored +172.0 paired (+145.4 published). On a separate 1,000-question check it answered 783 versus 814 for baseline, a 3.1-point loss | Use GPTQ8 for the submission’s quality margin. |
| More prefill tokens per iteration would raise 8B throughput | Compare budgets of 4,096 and 2,048 on the same cards | Published score moved from +147.1 to +147.8 | Retain the measured 2,048-token configuration. |

The full log records negative trials, CUDA profiling, fresh-prompt tests, the +166.3 published-reference mixed-weight run, independent baselines and scripts for reproducing individual experiments. [Experiment log](docs/experiments.md) · [All tested hypotheses](docs/experiments.md#tested-hypotheses) · [Download the 30-run archive with source JSONs and reproduction instructions](experiments/dec2-4-validation.zip)

## Sources and licenses

The submitted 8B target uses JunHowie’s symmetric GPTQ INT8 weights with 128-element groups. The EAGLE3 head’s model card lists ShareGPT and UltraChat-200k. Its published data preparation selects the training partition. The card provides no run-specific split manifest. The bonus uses Qwen’s official GPTQ INT4 weights. All three checkpoints are public and licensed under Apache-2.0. [8B weights](https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int8/tree/e131f54dea2ba1f99bbee218f75548ed00646cb9) · [Draft checkpoint](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/tree/08610ffa01dd9f16731fe8f627b85905b6aa51c4) · [Training loader](https://github.com/vllm-project/speculators/blob/fce9ca14ec53e24fff5e085ca0da5257b18891f9/research/eagle3/ge_data/qwenultrachat.py) · [30B weights](https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4/tree/9b534e4318b7ebc3c961a839f13eb18b1833f441)

The recorded 8B environment used vLLM 0.34.0, PyTorch 2.14.0, Triton 3.8.0, Transformers 5.20.2, Hugging Face Hub 2.5.0, aiohttp 3.14.5 and PyArrow 23.0.1. [Package manifest](experiments/release-v8/packages.txt) · [vLLM](https://github.com/vllm-project/vllm/tree/v0.34.0) · [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [Triton](https://github.com/triton-lang/triton/blob/main/LICENSE) · [Client libraries and licenses](docs/experiments.md#sources-and-licenses)
