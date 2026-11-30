def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model("Qwen3ForCausalLM", "qwen_host_embeddings.model:HostQwen3")
    ModelRegistry.register_model("Eagle3LlamaForCausalLM", "qwen_host_embeddings.model:HostEagle3")
