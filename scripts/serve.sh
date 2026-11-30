#!/usr/bin/env bash
# Foreground supervisor. The notebook launcher owns its process group.
set -euo pipefail
cd "$(dirname "$0")/.."
profile=${PROFILE:-fp16-tp-eagle3}
cards=$(nvidia-smi --query-gpu=name --format=csv,noheader)
if [[ $(grep -ci 'T4' <<<"$cards") != 2 ]]; then
    echo "Expected two NVIDIA T4 GPUs; detected: $cards" >&2
    exit 1
fi
case "$profile" in
    baseline)
        cd "${KIT:?set KIT to the copied contest kit}"
        exec bash serve_baseline.sh
        ;;
    tp-prefix-off|tp-batch|tp-batch-small|tp-memory|tp-seqs|tp-chunk-off|fp16-tp-matched|fp16-tp-nccl|fp16-tp-short-jobs|fp16-tp-batch1024|fp16-tp-long-admission|fp16-tp-dflash|fp16-tp-eagle3-feedback|fp16-tp-sharded-sampling|fp16-tp-eagle3-sharded-sampling|fp16-tp-host-embeddings|fp16-tp-eagle3-host-embeddings|fp16-tp-eagle3|fp16-tp-eagle3-local-argmax|fp16-tp-eagle3-k5|fp16-tp-eagle3-short-jobs|fp16-tp-eagle3-dynamic|fp16-tp-eagle3-batch1024|pp2)
        repo=Qwen/Qwen3-8B
        revision=b968826d9c46dd6066d109eabc6255188de91218
        ;;
    awq-single|awq-tp|awq-tp-batch4096|awq-tp-seqs32|awq-tp-long-admission|awq-replicas|awq-replicas-ngram|awq-replicas-eagle3|awq-replicas-locality|awq-replicas-seqs16|awq-replicas-kv8)
        repo=Qwen/Qwen3-8B-AWQ
        revision=4da05a8edb55c6046cce958586c33b61da07bb79
        ;;
    gptq8-tp|gptq8-replicas|gptq8-replicas-eagle3)
        repo=JunHowie/Qwen3-8B-GPTQ-Int8
        revision=e131f54dea2ba1f99bbee218f75548ed00646cb9
        ;;
    w8a8-tp|w8a8-replicas|w8a8-replicas-eagle3)
        repo=ramblingpolymath/Qwen3-8B-W8A8
        revision=c950738a755f4698d0de6485edb508a9d3585de9
        ;;
    mlp-awq-tp|mlp-awq-replicas|mlp-awq-replicas-eagle3)
        ;;
    *) echo "Unknown profile: $profile" >&2; exit 2 ;;
esac
wheel_manifest=$(find /kaggle/input -path '*qwen3-t4-wheel-cache*/wheels/manifest.json' -print -quit)
if [[ -n "$wheel_manifest" ]] && echo "ca996c61bc78b78d38dd2d7c773ae9f4fdad77042f2384128c0dbbffbe406d1f  $wheel_manifest" | sha256sum --check --status; then
    wheel_dir=$(dirname "$wheel_manifest")
    echo "Installing vLLM from the attached Kaggle wheel cache"
    python -m pip install -q --no-index --find-links "$wheel_dir" 'vllm==0.34.0' ||
        python -m pip install -q 'vllm==0.34.0'
else
    python -m pip install -q 'vllm==0.34.0'
fi
if [[ "$profile" == mlp-awq-* ]]; then
    model=$(python scripts/weights.py --attention-awq)
else
    model=$(python scripts/weights.py "$repo" "$revision")
fi
args=(serve "$model" --host 127.0.0.1 --served-model-name qwen3-8b --dtype half)
if [[ "$profile" == pp2 ]]; then
    exec vllm "${args[@]}" --pipeline-parallel-size 2 --port 8000
fi
if [[ "$profile" == tp-* ]]; then
    case "$profile" in
        tp-prefix-off) change=(--no-enable-prefix-caching) ;;
        tp-batch) change=(--max-num-batched-tokens 4096) ;;
        tp-batch-small) change=(--max-num-batched-tokens 1024) ;;
        tp-seqs) change=(--max-num-seqs 32) ;;
        tp-memory) change=(--gpu-memory-utilization 0.94) ;;
        tp-chunk-off) change=(--no-enable-chunked-prefill) ;;
    esac
    exec vllm "${args[@]}" --tensor-parallel-size 2 "${change[@]}" --port 8000
fi
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
max_seqs=64
batch_tokens=2048
if [[ "$profile" == awq-tp-batch4096 ]]; then batch_tokens=4096; fi
if [[ "$profile" == fp16-tp-batch1024 || "$profile" == fp16-tp-eagle3-batch1024 ]]; then batch_tokens=1024; fi
if [[ "$profile" == awq-tp-seqs32 ]]; then max_seqs=32; fi
if [[ "$profile" == awq-replicas-seqs16 ]]; then max_seqs=16; fi
args+=(--max-model-len 16384 --enable-prefix-caching --enable-chunked-prefill
       --max-num-batched-tokens "$batch_tokens" --max-num-seqs "$max_seqs" --gpu-memory-utilization 0.92)
case "$profile" in
    fp16-tp-eagle3-feedback) scheduler_class=acceptance_scheduler.AcceptanceScheduler ;;
    *-long-admission) scheduler_class=long_prefill_scheduler.LongPrefillScheduler ;;
    fp16-tp-short-jobs|fp16-tp-eagle3-short-jobs) scheduler_class=short_job_scheduler.ShortJobScheduler ;;
    *) scheduler_class= ;;
esac
if [[ -n "$scheduler_class" ]]; then
    export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
    args+=(--scheduler-cls "$scheduler_class" --async-scheduling)
fi
case "$profile" in
    fp16-tp-eagle3-local-argmax) plugin=eagle_argmax ;;
    fp16-tp-host-embeddings|fp16-tp-eagle3-host-embeddings) plugin=host_embeddings ;;
    *) plugin= ;;
esac
if [[ -n "$plugin" ]]; then
    plugin_dir=$(mktemp -d)
    python -m pip install -q --no-build-isolation --no-deps --target "$plugin_dir" "./plugins/$plugin"
    export PYTHONPATH="$plugin_dir${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ "$profile" == *eagle3* ]]; then
    draft=$(python scripts/weights.py RedHatAI/Qwen3-8B-speculator.eagle3 08610ffa01dd9f16731fe8f627b85905b6aa51c4)
    spec=$(python - "$draft" "$profile" <<'PYCONFIG'
import json
import sys

depth = 5 if sys.argv[2] == "fp16-tp-eagle3-k5" else 3
config = dict(method="eagle3", model=sys.argv[1], num_speculative_tokens=depth,
              rejection_sample_method="standard")
if sys.argv[2].endswith("-local-argmax"):
    config["use_local_argmax_reduction"] = True
if sys.argv[2].endswith("-feedback"):
    config["num_speculative_tokens_per_batch_size"] = [[1, 64, 3]]
if sys.argv[2].endswith("-dynamic"):
    config["num_speculative_tokens_per_batch_size"] = [[1, 4, 3], [5, 16, 1], [17, 64, 0]]
print(json.dumps(config))
PYCONFIG
    )
    args+=(--speculative-config "$spec")
fi
if [[ "$profile" == fp16-tp-dflash ]]; then
    draft=$(python scripts/weights.py z-lab/Qwen3-8B-DFlash-b16 9b41424b7109f9c5413454f481b09a82b85333f4)
    spec=$(python - "$draft" <<'PYCONFIG'
import json
import sys

print(json.dumps(dict(method="dflash", model=sys.argv[1], num_speculative_tokens=15,
                      attention_backend="TRITON_ATTN", rejection_sample_method="standard",
                      num_speculative_tokens_per_batch_size=[[1, 4, 15], [5, 16, 7], [17, 64, 3]])))
PYCONFIG
    )
    args+=(--speculative-config "$spec")
fi
if [[ "$profile" == fp16-tp-* ]]; then
    if [[ "$profile" == *-sharded-sampling ]]; then args+=(--enable-batch-sharded-sampling); fi
    if [[ "$profile" == fp16-tp-nccl ]]; then args+=(--disable-custom-all-reduce); fi
    exec vllm "${args[@]}" --tensor-parallel-size 2 --port 8000
fi
if [[ "$profile" == gptq8-* || "$profile" == w8a8-* ]]; then
    quantization=gptq
    if [[ "$profile" == w8a8-* ]]; then quantization=compressed-tensors; fi
    args+=(--quantization "$quantization" --tokenizer Qwen/Qwen3-8B
           --tokenizer-revision b968826d9c46dd6066d109eabc6255188de91218)
else
    args+=(--quantization awq)
fi
if [[ "$profile" == awq-tp* || "$profile" == gptq8-tp || "$profile" == w8a8-tp || "$profile" == mlp-awq-tp ]]; then
    exec vllm "${args[@]}" --tensor-parallel-size 2 --port 8000
fi
if [[ "$profile" == awq-replicas-kv8 ]]; then
    args+=(--kv-cache-dtype int8_per_token_head)
fi
if [[ "$profile" == awq-replicas-ngram ]]; then
    args+=(--speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_max":4}')
fi
if [[ "$profile" == awq-single ]]; then
    export CUDA_VISIBLE_DEVICES=0
    exec vllm "${args[@]}" --port 8000
fi
pids=()
cleanup() {
    if (( ${#pids[@]} )); then kill "${pids[@]}" 2>/dev/null || true; fi
}
trap cleanup EXIT
for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES=$gpu vllm "${args[@]}" --port "$((8100+gpu))" &
    pids+=("$!")
done
if [[ "$profile" == awq-replicas-locality ]]; then export ROUTING_POLICY=locality; fi
python -u scripts/router.py &
pids+=("$!")
wait -n "${pids[@]}"
exit 1
