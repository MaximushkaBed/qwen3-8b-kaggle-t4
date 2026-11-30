"""Load the prebuilt SM75 cubin with the CUDA driver API (ctypes) and launch it.

No compiler runs on the GPU host: the cubin produced offline by ``build.py`` is
loaded with ``cuModuleLoadData`` into the device's primary context (the one
PyTorch uses) and launched with ``cuLaunchKernel`` on PyTorch's current stream.
The manifest's ``source_sha256`` must match ``kernel.cu``; a stale cubin is
refused, never silently used. Opt-in ``QWEN_T4_TENSOR_ATTN_ALLOW_NVRTC=1`` lets
a process build a missing or stale cubin in memory with NVRTC instead.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import threading

from . import build

LOG2E = 1.4426950408889634
CU_FUNC_ATTRIBUTE_NUM_REGS = 4
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3


class Params(ctypes.Structure):
    """Mirror of ``struct Params`` in kernel.cu (natural C alignment)."""

    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("cu_seqlens_q", ctypes.c_void_p),
        ("seqused_k", ctypes.c_void_p),
        ("block_table", ctypes.c_void_p),
        ("q_stride_t", ctypes.c_int64),
        ("q_stride_h", ctypes.c_int64),
        ("o_stride_t", ctypes.c_int64),
        ("o_stride_h", ctypes.c_int64),
        ("k_stride_b", ctypes.c_int64),
        ("k_stride_t", ctypes.c_int64),
        ("k_stride_h", ctypes.c_int64),
        ("v_stride_b", ctypes.c_int64),
        ("v_stride_t", ctypes.c_int64),
        ("v_stride_h", ctypes.c_int64),
        ("bt_stride", ctypes.c_int64),
        ("num_seqs", ctypes.c_int),
        ("block_size", ctypes.c_int),
        ("num_q_heads", ctypes.c_int),
        ("num_kv_heads", ctypes.c_int),
        ("scale_log2", ctypes.c_float),
        ("pad0", ctypes.c_int),
    ]


assert ctypes.sizeof(Params) == 168, ctypes.sizeof(Params)


class CudaError(RuntimeError):
    pass


class _Driver:
    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        self.check(self.lib.cuInit(0), "cuInit")

    def check(self, status: int, what: str) -> None:
        if status != 0:
            msg = ctypes.c_char_p()
            self.lib.cuGetErrorString(status, ctypes.byref(msg))
            raise CudaError(f"{what} failed: {status} {msg.value.decode() if msg.value else ''}")


class Kernel:
    """One loaded variant on one device."""

    def __init__(self, drv: _Driver, device_index: int, variant: str, image: bytes):
        self.drv = drv
        self.variant = variant
        macros = build.VARIANTS[variant]
        self.block_q = 16 * macros["TOKEN_GROUPS"]
        self.threads = 128 * macros["TOKEN_GROUPS"]
        lib = drv.lib
        dev = ctypes.c_int()
        drv.check(lib.cuDeviceGet(ctypes.byref(dev), device_index), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        drv.check(lib.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), dev),
                  "cuDevicePrimaryCtxRetain")
        with self._in_primary_ctx():
            self._image = ctypes.create_string_buffer(image, len(image))
            self.module = ctypes.c_void_p()
            drv.check(lib.cuModuleLoadData(ctypes.byref(self.module), self._image),
                      "cuModuleLoadData")
            self.func = ctypes.c_void_p()
            drv.check(lib.cuModuleGetFunction(ctypes.byref(self.func), self.module,
                                              build.KERNEL_NAME.encode()),
                      "cuModuleGetFunction")
            regs, local = ctypes.c_int(), ctypes.c_int()
            lib.cuFuncGetAttribute(ctypes.byref(regs), CU_FUNC_ATTRIBUTE_NUM_REGS, self.func)
            lib.cuFuncGetAttribute(ctypes.byref(local), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                                   self.func)
            self.num_regs, self.local_bytes = regs.value, local.value

    class _Ctx:
        def __init__(self, k):
            self.k = k
            self.pushed = False

        def __enter__(self):
            cur = ctypes.c_void_p()
            self.k.drv.check(self.k.drv.lib.cuCtxGetCurrent(ctypes.byref(cur)), "cuCtxGetCurrent")
            if cur.value != self.k.ctx.value:
                self.k.drv.check(self.k.drv.lib.cuCtxPushCurrent_v2(self.k.ctx), "cuCtxPushCurrent")
                self.pushed = True

        def __exit__(self, *exc):
            if self.pushed:
                old = ctypes.c_void_p()
                self.k.drv.lib.cuCtxPopCurrent_v2(ctypes.byref(old))

    def _in_primary_ctx(self):
        return Kernel._Ctx(self)

    def launch(self, q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale,
               stream: int) -> None:
        num_seqs = seqused_k.shape[0]
        p = Params(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
            cu_seqlens_q.data_ptr(), seqused_k.data_ptr(), block_table.data_ptr(),
            q.stride(0), q.stride(1), out.stride(0), out.stride(1),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            block_table.stride(0),
            num_seqs, k.shape[1], q.shape[1], k.shape[2],
            float(softmax_scale) * LOG2E, 0,
        )
        args = (ctypes.c_void_p * 1)(ctypes.addressof(p))
        grid_x = q.shape[0] // self.block_q + num_seqs
        with self._in_primary_ctx():
            self.drv.check(
                self.drv.lib.cuLaunchKernel(self.func, grid_x, k.shape[2], 1,
                                            self.threads, 1, 1, 0, stream, args, None),
                "cuLaunchKernel")


_lock = threading.Lock()
_driver: _Driver | None = None
_kernels: dict[tuple[int, str], Kernel] = {}


def _cubin_image(variant: str) -> bytes:
    """Cached cubin if it matches the current source, else NVRTC if allowed."""
    reason = None
    try:
        manifest = json.loads(build.MANIFEST.read_text())
        entry = manifest["variants"][variant]
        image = (build.CUBIN_DIR / entry["file"]).read_bytes()
        if manifest["source_sha256"] != build.source_sha256():
            reason = "manifest source_sha256 does not match kernel.cu"
        elif hashlib.sha256(image).hexdigest() != entry["cubin_sha256"]:
            reason = "cubin sha256 does not match manifest"
        else:
            return image
    except (OSError, KeyError, ValueError) as exc:
        reason = f"cached cubin unavailable: {exc}"
    if os.environ.get("QWEN_T4_TENSOR_ATTN_ALLOW_NVRTC") == "1":
        return build.compile_variant(variant)[0]
    raise CudaError(f"{variant}: {reason} (rebuild offline with build.py)")


def get_kernel(device_index: int, variant: str = build.DEFAULT_VARIANT) -> Kernel:
    global _driver
    key = (device_index, variant)
    kern = _kernels.get(key)
    if kern is not None:
        return kern
    with _lock:
        kern = _kernels.get(key)
        if kern is None:
            if _driver is None:
                _driver = _Driver()
            kern = Kernel(_driver, device_index, variant, _cubin_image(variant))
            _kernels[key] = kern
    return kern


def default_scale(head_size: int = 128) -> float:
    return 1.0 / math.sqrt(head_size)
