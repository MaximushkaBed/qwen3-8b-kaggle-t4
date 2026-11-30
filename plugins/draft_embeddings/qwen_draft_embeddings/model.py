import logging
import os
import weakref

import torch
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

from .exact import lookup_exact, pack_exact
from .storage import lookup, pack_table


_target_embedding = None


class RowwiseDraftLookup(UnquantizedEmbeddingMethod):
    def embedding(self, layer, input_):
        return lookup(input_, layer.packed_embedding_codes, layer.row_scales)


class CompactDraftEmbedding(Eagle3LlamaForCausalLM):
    @torch.no_grad()
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        table = self.model.embed_tokens
        if (not self.has_own_embed_tokens or table.weight.data_ptr() == self.lm_head.weight.data_ptr()
                or type(table.quant_method) is not UnquantizedEmbeddingMethod):
            raise ValueError("Expected the draft's independent dense input embedding")
        bits = int(os.environ["QWEN_DRAFT_EMBED_FORMAT"])
        original_bytes = table.weight.nbytes
        codes, scales = pack_table(table.weight, bits)
        table.register_buffer("packed_embedding_codes", codes)
        table.register_buffer("row_scales", scales)
        table.quant_method = RowwiseDraftLookup()
        # Keep vLLM's vocabulary shard masking and all-reduce. Its dense fused
        # gather reads table.weight directly and cannot read packed rows.
        table.use_fused_embedding = False
        del table.weight
        logging.getLogger(__name__).warning(
            "Packed draft input embedding: bits=%d original_bytes=%d stored_bytes=%d",
            bits, original_bytes, codes.nbytes + scales.nbytes)
        return loaded


def reject_private_table(module, inputs):
    raise RuntimeError("vLLM retained the original draft input table despite requested sharing")


class ShareDraftEmbedding(Eagle3LlamaForCausalLM):
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        table = self.model.embed_tokens
        if not self.has_own_embed_tokens or table.weight.data_ptr() == self.lm_head.weight.data_ptr():
            raise ValueError("Expected the draft's independent input table before sharing")
        # The pinned vLLM loader now replaces this whole module with the target
        # module. If that contract changes, the first lookup must fail loudly.
        table.register_forward_pre_hook(reject_private_table)
        self.has_own_embed_tokens = False
        logging.getLogger(__name__).warning(
            "Sharing target input embedding with draft: original_bytes_per_rank=%d", table.weight.nbytes)
        return loaded


# vLLM loads the target and then the drafter on the same process and TP rank.
# A weak reference leaves ownership of the target embedding with the target.
class ExactTargetQwen(Qwen3ForCausalLM):
    def load_weights(self, weights):
        global _target_embedding
        loaded = super().load_weights(weights)
        _target_embedding = weakref.ref(self.model.embed_tokens)
        return loaded


class ExactLookup(UnquantizedEmbeddingMethod):
    def embedding(self, layer, input_):
        return lookup_exact(input_, layer.target_rows, layer.row_scales, layer.packed_codes,
                            layer.override_indexes, layer.verbatim_blocks)


class ExactDraftEmbedding(Eagle3LlamaForCausalLM):
    @torch.no_grad()
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        source = _target_embedding() if _target_embedding is not None else None
        table = self.model.embed_tokens
        if (source is None or source.shard_indices != table.shard_indices or not self.has_own_embed_tokens
                or source.weight.device != table.weight.device
                or type(table.quant_method) is not UnquantizedEmbeddingMethod):
            raise ValueError("The exact draft lookup requires the matching dense target vocabulary shard")
        original_bytes = table.weight.nbytes
        storage = pack_exact(source.weight, table.weight)
        for start in range(0, len(table.weight), 256):
            end = min(start + 256, len(table.weight))
            ids = torch.arange(start, end, device=table.weight.device)
            rebuilt = lookup_exact(ids, source.weight, *storage)
            if not torch.equal(rebuilt.view(torch.int16), table.weight[start:end].view(torch.int16)):
                raise ValueError(f"Draft input reconstruction differs at rows {start}:{end}")
        table.register_buffer("target_rows", source.weight.detach(), persistent=False)
        for name, tensor in zip(("row_scales", "packed_codes", "override_indexes", "verbatim_blocks"), storage):
            table.register_buffer(name, tensor)
        table.quant_method = ExactLookup()
        table.use_fused_embedding = False
        del table.weight
        logging.getLogger(__name__).warning(
            "Verified exact draft input embedding: original_bytes=%d stored_bytes=%d",
            original_bytes, sum(t.nbytes for t in storage))
        return loaded
