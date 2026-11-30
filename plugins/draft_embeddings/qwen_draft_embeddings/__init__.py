import os


def register():
    mode = os.environ.get("QWEN_DRAFT_EMBED_FORMAT")
    if mode is None:
        return
    if mode not in ("shared", "exact", "4", "8"):
        raise ValueError(f"Unknown EAGLE3 draft input table format {mode!r}")
    from vllm import ModelRegistry

    model = ("ShareDraftEmbedding" if mode == "shared"
             else "CompactDraftEmbedding")
    if mode == "exact":
        ModelRegistry.register_model("Qwen3ForCausalLM", "qwen_draft_embeddings.model:ExactTargetQwen")
        model = "ExactDraftEmbedding"
    ModelRegistry.register_model("Eagle3LlamaForCausalLM", f"qwen_draft_embeddings.model:{model}")
