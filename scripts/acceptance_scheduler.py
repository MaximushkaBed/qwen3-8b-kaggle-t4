"""Choose EAGLE3 depth from recently verified proposals, before reserving placeholders."""
import logging

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class AcceptanceScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.num_spec_tokens != 3 or self.dynamic_sd_lookup is None:
            raise ValueError("AcceptanceScheduler requires dynamic EAGLE3 with a maximum depth of three")
        self.extra_tokens = 1.0
        self.short_drafts = False
        self.probe_step = 0

    def make_spec_decoding_stats(self, spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
                                 num_invalid_spec_tokens, request_id):
        # A shortened or grammar-filtered attempt cannot tell us whether positions 2 and 3 would survive.
        invalid = (num_invalid_spec_tokens or {}).get(request_id, 0)
        if num_draft_tokens == 3 and not invalid:
            extra = min(2, max(0, num_accepted_tokens - 1))
            self.extra_tokens += (extra - self.extra_tokens) / 128
        return super().make_spec_decoding_stats(spec_decoding_stats, num_draft_tokens,
                                                num_accepted_tokens, num_invalid_spec_tokens, request_id)

    def _update_after_schedule(self, output):
        if output.num_scheduled_tokens and not output.skip_drafts:
            shortened = self.extra_tokens < (0.65 if self.short_drafts else 0.45)
            if shortened != self.short_drafts:
                self.probe_step = 0
                self.short_drafts = shortened
                logging.getLogger(__name__).info("EAGLE3 draft depth %d, mean extra accepted tokens %.3f",
                                                 1 if shortened else 3, self.extra_tokens)
            output.num_spec_tokens_to_schedule = 3
            if shortened:
                # Periodically try all three positions to detect a change in traffic.
                self.probe_step = (self.probe_step + 1) % 8
                if self.probe_step:
                    output.num_spec_tokens_to_schedule = 1
        super()._update_after_schedule(output)
