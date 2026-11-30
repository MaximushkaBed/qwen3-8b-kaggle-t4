from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM


class CompactDraftSelection(Eagle3LlamaForCausalLM):
    """Select in the draft vocabulary, then translate the winner to a target ID."""

    def get_top_tokens(self, hidden_states):
        draft_ids = self.logits_processor.get_top_tokens(self.lm_head, hidden_states)
        if self.draft_id_to_target_id is None:
            return draft_ids
        return draft_ids + self.draft_id_to_target_id[draft_ids]
