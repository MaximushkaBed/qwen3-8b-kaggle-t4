"""Optional SM75 tensor-core paged prefill attention for vLLM TRITON_ATTN.

Off by default. ``QWEN_T4_TENSOR_ATTN=1`` makes ``register()`` (the vLLM
general-plugin entry point) wrap ``triton_attn.unified_attention``; calls that
do not qualify go to the stock function untouched. See README.md.
"""

import logging
import os

logger = logging.getLogger("vllm.qwen_t4_tensor_attention")


def register():
    if os.environ.get("QWEN_T4_TENSOR_ATTN") != "1":
        return
    try:
        from . import dispatch

        dispatch.install()
    except Exception as exc:  # never break vLLM start-up
        logger.warning("t4_tensor_attention not installed: %r", exc)

    if os.environ.get("QWEN_T4_FUSED_SWIGLU") == "1":
        from . import swiglu
        swiglu.install()
