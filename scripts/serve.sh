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
    bonus-baseline)
        cd "${KIT:?set KIT to the copied contest kit}"
        exec bash serve_baseline_30b.sh
        ;;
    bonus-native)
        repo=Qwen/Qwen3-30B-A3B-GPTQ-Int4
        revision=9b534e4318b7ebc3c961a839f13eb18b1833f441
        ;;
    baseline)
        cd "${KIT:?set KIT to the copied contest kit}"
        exec bash serve_baseline.sh
        ;;
    tp-prefix-off|tp-batch|tp-batch-small|tp-memory|tp-seqs|tp-chunk-off|fp16-tp-matched|fp16-tp-nccl|fp16-tp-short-jobs|fp16-tp-batch1024|fp16-tp-long-admission|fp16-tp-dflash|fp16-tp-eagle3-feedback|fp16-tp-sharded-sampling|fp16-tp-eagle3-sharded-sampling|fp16-tp-qk-rope|fp16-tp-eagle3-qk-rope|fp16-tp-prefill-tile|fp16-tp-eagle3-prefill-tile|fp16-tp-tensor-attention|fp16-tp-eagle3-tensor-attention|fp16-tp-eagle3-short-decode-tensor-attention|fp16-tp-eagle3-k2-tensor-attention|fp16-tp-eagle3-k5-tensor-attention|fp16-tp-eagle3-profile|fp16-tp-prefill-graphs|fp16-tp-eagle3-prefill-graphs|fp16-tp-kv8|fp16-tp-eagle3-kv8|fp16-tp-eagle3-cache-window|fp16-tp-host-embeddings|fp16-tp-eagle3-host-embeddings|fp16-tp-eagle3|fp16-tp-eagle3-local-argmax|fp16-tp-eagle3-embedexact-tensor-attention|fp16-tp-eagle3-embedshared-tensor-attention|fp16-tp-eagle3-embedexact|fp16-tp-eagle3-embed4|fp16-tp-eagle3-embed8|fp16-tp-eagle3-embedshared|fp16-tp-eagle3-k5|fp16-tp-eagle3-short-jobs|fp16-tp-eagle3-dynamic|fp16-tp-eagle3-batch1024|pp2)
        repo=Qwen/Qwen3-8B
        revision=b968826d9c46dd6066d109eabc6255188de91218
        ;;
    awq-single|awq-tp|awq-tp-batch4096|awq-tp-seqs32|awq-tp-long-admission|awq-replicas|awq-replicas-ngram|awq-replicas-eagle3|awq-replicas-locality|awq-replicas-seqs16|awq-replicas-kv8)
        repo=Qwen/Qwen3-8B-AWQ
        revision=4da05a8edb55c6046cce958586c33b61da07bb79
        ;;
    gptq8-tp|gptq8-tp-tensor-attention|gptq8-tp-eagle3-tensor-attention|gptq8-tp-short-decode-tensor-attention|gptq8-tp-eagle3-short-decode-tensor-attention|mixed-gate-tp-low-drift-12-eagle3-short-decode-tensor-attention|gptq8-tp-eagle3-ranked-draft-short-decode-tensor-attention|gptq8-tp-eagle3-fused-swiglu-short-decode-tensor-attention|gptq8-tp-eagle3-batch4096-short-decode-tensor-attention|gptq8-tp-eagle3-grouped-single-short-decode-tensor-attention|gptq8-tp-grouped-single-short-decode-tensor-attention|gptq8-replicas|gptq8-replicas-eagle3)
        repo=JunHowie/Qwen3-8B-GPTQ-Int8
        revision=e131f54dea2ba1f99bbee218f75548ed00646cb9
        ;;
    mixed-gate-tp-short-decode-tensor-attention|mixed-gate-tp-eagle3-short-decode-tensor-attention)
        repo=wefffwe/qwen3-mixed-gptq-target
        revision=933ace0a25ad034ebc9eadb4d849f56c82d824d3d9bfd7f7ed6a8f8ca744f307
        ;;
    mixed-gate-tp-restored-short-decode-tensor-attention|mixed-gate-tp-restored-eagle3-short-decode-tensor-attention|mixed-gate-tp-restored-eagle3-sharded-sampling-short-decode-tensor-attention|restored-replicas-eagle3-short-decode-tensor-attention)
        repo=${QWEN_RESTORED_TARGET:-vladimir0804/qwen3-gptq-layer-restoration}
        revision=1a39516f96257a9d7ea37f33053912ef2fb1e0a092651f73af63da756615ed4d
        if [[ -n "${QWEN_RESTORED_TARGET:-}" && "$repo" != /* ]]; then
            echo "Expected an absolute checkpoint path" >&2
            exit 2
        fi
        ;;
    w8a8-tp|w8a8-replicas|w8a8-replicas-eagle3)
        repo=ramblingpolymath/Qwen3-8B-W8A8
        revision=c950738a755f4698d0de6485edb508a9d3585de9
        ;;
    mlp-awq-tp|mlp-awq-tp-eagle3|mlp-awq-replicas|mlp-awq-replicas-eagle3)
        repo=
        revision=
        ;;
    *) echo "Unknown profile: $profile" >&2; exit 2 ;;
esac
wheel_manifest=$(find /kaggle/input -path '*qwen3-t4-wheel-cache*/wheels/manifest.json' -print -quit)
case "$profile" in
    *eagle3*) draft_kind=eagle3 ;;
    fp16-tp-dflash) draft_kind=dflash ;;
    *) draft_kind= ;;
esac
checkpoints=$(python scripts/prepare.py "$wheel_manifest" "$repo" "$revision" "$draft_kind")
mapfile -t paths <<<"$checkpoints"
model=${paths[0]}
if [[ "$profile" == mixed-gate-tp-low-drift-12-eagle3-short-decode-tensor-attention ]]; then
    mixed_dir=$(mktemp -d)
    python scripts/build_mixed_gptq.py --variant w4_low_drift_12 --out "$mixed_dir/target"
    model="$mixed_dir/target"
fi
served=qwen3-8b
if [[ "$profile" == bonus-native ]]; then served=qwen3-30b-a3b; fi
args=(serve "$model" --host 127.0.0.1 --served-model-name "$served" --dtype half)

install_plugin() {
    local plugin_dir
    plugin_dir=$(mktemp -d)
    python -m pip install -q --no-build-isolation --no-deps --target "$plugin_dir" "./plugins/$1"
    export PYTHONPATH="$plugin_dir${PYTHONPATH:+:$PYTHONPATH}"
}

if [[ "$profile" == bonus-native ]]; then
    install_plugin t4_tensor_attention
    export QWEN_T4_TENSOR_ATTN=1
    exec vllm "${args[@]}" --tensor-parallel-size 2 --max-model-len 8192 --gpu-memory-utilization 0.92 --port 8000
fi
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
max_len=16384
batch_tokens=2048
if [[ "$profile" == restored-replicas-* ]]; then
    max_seqs=32
    max_len=8192
    export QWEN_T4_REPLICA_SHORT_DECODE=1
fi
if [[ "$profile" == awq-tp-batch4096 || "$profile" == gptq8-tp-eagle3-batch4096-short-decode-tensor-attention ]]; then batch_tokens=4096; fi
if [[ "$profile" == fp16-tp-batch1024 || "$profile" == fp16-tp-eagle3-batch1024 ]]; then batch_tokens=1024; fi
if [[ "$profile" == awq-tp-seqs32 ]]; then max_seqs=32; fi
if [[ "$profile" == awq-replicas-seqs16 ]]; then max_seqs=16; fi
args+=(--max-model-len "$max_len" --enable-prefix-caching --enable-chunked-prefill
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
# Both the native attention wrapper and a draft table can be active.
case "${profile%-tensor-attention}" in
    fp16-tp-eagle3-embedexact|fp16-tp-eagle3-embed4|fp16-tp-eagle3-embed8|fp16-tp-eagle3-embedshared)
        table_profile=${profile%-tensor-attention}
        export QWEN_DRAFT_EMBED_FORMAT="${table_profile##*embed}"
        # vLLM keys EAGLE3 AOT artifacts on forward(), which these table implementations share.
        # The serialized dense graph still looks up embed_tokens.weight after packed formats remove it.
        table_digest=$(sha256sum plugins/draft_embeddings/qwen_draft_embeddings/*.py | sha256sum)
        cache_root=${VLLM_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/vllm}
        export VLLM_CACHE_ROOT="$cache_root/draft-tables/$QWEN_DRAFT_EMBED_FORMAT-${table_digest%% *}"
        install_plugin draft_embeddings
        ;;
esac
case "$profile" in
    fp16-tp-eagle3-local-argmax) plugin=eagle_argmax ;;
    *-tensor-attention) plugin=t4_tensor_attention; export QWEN_T4_TENSOR_ATTN=1 ;;
    *-prefill-tile) plugin=t4_prefill; export VLLM_T4_PREFILL_TILE=1 VLLM_T4_PREFILL_STRICT=1 ;;
    fp16-tp-host-embeddings|fp16-tp-eagle3-host-embeddings) plugin=host_embeddings ;;
    *) plugin= ;;
esac
if [[ "$profile" == *-short-decode-tensor-attention ]]; then
    export QWEN_T4_SHORT_DECODE=1
    export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/vllm}/tg1-short-decode"
fi
if [[ "$profile" == *-fused-swiglu-short-decode-tensor-attention ]]; then
    export QWEN_T4_FUSED_SWIGLU=1
    export VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT/fused-swiglu-v1"
fi
if [[ "$profile" == *-grouped-single-short-decode-tensor-attention ]]; then
    export QWEN_T4_GROUPED_SINGLE=1
    export VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT/grouped-single-s8-n64"
fi
if [[ "$profile" == gptq8-tp-eagle3-ranked-draft-short-decode-tensor-attention ]]; then
    draft_dir=$(mktemp -d)
    python scripts/compact_draft.py --source "${paths[1]}" --out "$draft_dir/head" \
        --tokenizer "$model" --width 12288 --vocab 24576 --ranking experiments/draft-vocab-ranking.json
    paths[1]="$draft_dir/head"
    install_plugin eagle_argmax
    export VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT/ranked-draft-24576"
fi
if [[ -n "$plugin" ]]; then
    install_plugin "$plugin"
fi
if [[ "$profile" == *eagle3* ]]; then
    spec=$(python - "${paths[1]}" "$profile" <<'PYCONFIG'
import json
import sys

depths = {"fp16-tp-eagle3-k5": 5, "fp16-tp-eagle3-k5-tensor-attention": 5,
          "fp16-tp-eagle3-k2-tensor-attention": 2}
depth = depths.get(sys.argv[2], 3)
config = dict(method="eagle3", model=sys.argv[1], num_speculative_tokens=depth,
              rejection_sample_method="standard")
if sys.argv[2].endswith("-local-argmax") or sys.argv[2] == "gptq8-tp-eagle3-ranked-draft-short-decode-tensor-attention":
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
if [[ "${QWEN_PROFILE_DECODE:-0}" == 1 && "$profile" == gptq8-tp-eagle3-short-decode-tensor-attention ]]; then
    args+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/kaggle/working/results/device-traces","torch_profiler_with_stack":false,"torch_profiler_activities":["CUDA"],"ignore_frontend":true}')
fi
if [[ "$profile" == fp16-tp-dflash ]]; then
    spec=$(python - "${paths[1]}" <<'PYCONFIG'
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
    if [[ "$profile" == fp16-tp-eagle3-profile ]]; then
        args+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/kaggle/working/results/device-traces","torch_profiler_with_stack":false,"ignore_frontend":true}')
    fi
    if [[ "$profile" == *-kv8 ]]; then args+=(--kv-cache-dtype int8_per_token_head); fi
    if [[ "$profile" == *-prefill-graphs ]]; then
        args+=(--compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,4,8,16,32,64,128,256]}')
    fi
    if [[ "$profile" == *-qk-rope ]]; then
        args+=(--compilation-config '{"pass_config":{"enable_qk_norm_rope_fusion":true}}')
    fi
    if [[ "$profile" == fp16-tp-eagle3-cache-window ]]; then
        args+=(--cache-aware-admission-window "$max_seqs")
    fi
    if [[ "$profile" == *-sharded-sampling ]]; then args+=(--enable-batch-sharded-sampling); fi
    if [[ "$profile" == fp16-tp-nccl ]]; then args+=(--disable-custom-all-reduce); fi
    exec vllm "${args[@]}" --tensor-parallel-size 2 --port 8000
fi
if [[ "$profile" == gptq8-* || "$profile" == mixed-gate-tp* || "$profile" == restored-replicas-* || "$profile" == w8a8-* ]]; then
    if [[ "$profile" == mixed-gate-tp-restored-eagle3-sharded-sampling-short-decode-tensor-attention ]]; then
        args+=(--enable-batch-sharded-sampling)
    fi
    quantization=gptq
    if [[ "$profile" == w8a8-* ]]; then quantization=compressed-tensors; fi
    args+=(--quantization "$quantization" --tokenizer Qwen/Qwen3-8B
           --tokenizer-revision b968826d9c46dd6066d109eabc6255188de91218)
else
    args+=(--quantization awq)
fi
if [[ "$profile" == awq-tp* || "$profile" == gptq8-tp* || "$profile" == mixed-gate-tp* || "$profile" == w8a8-tp || "$profile" == mlp-awq-tp* ]]; then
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
