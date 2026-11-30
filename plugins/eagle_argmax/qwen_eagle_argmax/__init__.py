def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "Eagle3LlamaForCausalLM", "qwen_eagle_argmax.model:CompactDraftSelection"
    )
