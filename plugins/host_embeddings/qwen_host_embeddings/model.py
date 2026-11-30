from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.offloader.uva import UVAOffloader


class HostInputEmbedding:
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        embedding = self.model.embed_tokens
        weight = embedding.weight
        if weight.data_ptr() == self.lm_head.weight.data_ptr():
            raise ValueError("This profile requires independent input and output weights")
        size = weight.numel() * weight.element_size()
        offload = UVAOffloader(cpu_offload_max_bytes=size)
        if not (offload.pin_memory and offload.uva_offloading):
            raise RuntimeError("Pinned memory with direct GPU access is unavailable")
        offload.wrap_modules(iter((embedding,)))
        if offload.cpu_offload_bytes != size or not getattr(weight, "_vllm_is_uva_offloaded", False):
            raise RuntimeError("The input embedding was not mapped to pinned host memory")
        return loaded


class HostQwen3(HostInputEmbedding, Qwen3ForCausalLM):
    pass


class HostEagle3(HostInputEmbedding, Eagle3LlamaForCausalLM):
    pass
