"""Experimental FIFO admission policy for vLLM 0.34.0."""
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class LongPrefillScheduler(AsyncScheduler):
    """When a queued prompt spans iterations, bound concurrent long jobs."""

    long_request_limit = 8

    def schedule(self, throttle_prefills=False):
        budget = self.max_num_scheduled_tokens
        if not self.waiting or self.waiting.peek_request().num_prompt_tokens <= budget:
            return super().schedule(throttle_prefills)

        active_long = sum(req.num_prompt_tokens > budget for req in self.running)
        available = max(0, self.long_request_limit - active_long)
        original = self.max_num_active_reqs
        self.max_num_active_reqs = min(original, len(self.running) + available)
        try:
            return super().schedule(throttle_prefills)
        finally:
            self.max_num_active_reqs = original
