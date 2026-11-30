"""Opt-in SM75 prefill tile for vLLM v0.34.0 TRITON_ATTN (see ../README.md).

Enabled only with VLLM_T4_PREFILL_TILE=1. If the pinned-source check or the
patch fails, the stock function stays in place (VLLM_T4_PREFILL_STRICT=1 raises).
"""

import logging
import os

logger = logging.getLogger("vllm.qwen_t4_prefill")
_TRUE = ("1", "true", "yes", "on")


def register():
    if os.environ.get("VLLM_T4_PREFILL_TILE", "0").lower() not in _TRUE:
        return
    from .patch import PatchError, install

    try:
        install()
    except PatchError as e:
        if os.environ.get("VLLM_T4_PREFILL_STRICT", "0").lower() in _TRUE:
            raise
        logger.warning("SM75 prefill tile NOT installed, stock attention kept: %s", e)
