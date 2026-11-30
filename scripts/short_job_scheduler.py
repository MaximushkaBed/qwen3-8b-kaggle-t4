"""Order new, waiting requests by a bounded estimate of service time."""
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.request import RequestStatus


class ShortJobQueue(FCFSRequestQueue):
    @staticmethod
    def order_key(request):
        # Coarse estimates. An arrival more than eight seconds later cannot
        # pass an older request on this estimate, even if its output is tiny.
        estimated_seconds = request.num_prompt_tokens / 1024 + request.max_tokens / 32
        return request.arrival_time + min(8.0, estimated_seconds)

    def add_request(self, request):
        if request.status != RequestStatus.WAITING or request.num_computed_tokens:
            return super().add_request(request)
        key = self.order_key(request)
        index = len(self)
        for other in reversed(self):
            if (other.status != RequestStatus.WAITING or other.num_computed_tokens
                    or self.order_key(other) <= key):
                break
            index -= 1
        self.insert(index, request)


class ShortJobScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.waiting, FCFSRequestQueue) or self.waiting:
            raise ValueError("ShortJobScheduler requires an empty initial FCFS waiting queue")
        self.waiting = ShortJobQueue()
