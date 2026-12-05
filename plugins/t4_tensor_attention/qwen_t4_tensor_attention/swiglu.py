"""Optional byte-preserving GPTQ8 gate/up projection for short Qwen3 TP2 batches."""
import ctypes
from functools import lru_cache
import logging
from pathlib import Path

import torch

from .runtime import _Driver

LOGGER = logging.getLogger("vllm.qwen_t4_swiglu")
K = 4096
WIDTH = 6144


def pack_weights(weight, scales):
    # Marlin stores K16 x N64 tiles. Within a lane each word interleaves
    # adjacent inputs and the two K8 steps; the tensor-core kernel needs the
    # two output halves together for each step. Both transforms are bijections.
    groups, channels = scales.shape
    k = groups * 128
    tiles = weight.view(torch.uint8).reshape(k//32, 2, channels//64, 32, 4, 2, 2, 2)
    native = tiles.permute(2, 4, 0, 3, 1, 7, 5, 6).contiguous()
    native_scales = scales.reshape(groups, -1, 8, 8).transpose(-1, -2).contiguous()
    return native, native_scales


@lru_cache(maxsize=None)
def load_kernel(device):
    with torch.cuda.device(device):
        torch.cuda.current_stream()
        driver = _Driver()
        image = (Path(__file__).parent / "cubin" / "gptq8_swiglu.sm75.cubin").read_bytes()
        module = ctypes.c_void_p()
        function = ctypes.c_void_p()
        driver.check(driver.lib.cuModuleLoadData(ctypes.byref(module), image), "load SwiGLU module")
        driver.check(driver.lib.cuModuleGetFunction(ctypes.byref(function), module, b"swiglu_s1"),
                     "load SwiGLU function")
        return driver, module, function


def install():
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
    from vllm.model_executor.models.qwen2 import Qwen2MLP
    from vllm.scalar_type import scalar_types

    if getattr(Qwen2MLP, "_t4_gptq8_fused", False):
        return

    @torch.library.custom_op("qwen_t4::gptq8_swiglu", mutates_args=(), device_types="cuda")
    def fused(x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, zp: torch.Tensor,
              native: torch.Tensor, native_scales: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        result = torch.empty((batch, WIDTH), device=x.device, dtype=x.dtype)
        short = 1 <= batch <= 4 and x.is_contiguous() and x.data_ptr() % 4 == 0
        log_path(x.device.index, short)
        if short:
            driver, _, function = load_kernel(x.device.index)
            args = [ctypes.c_void_p(t.data_ptr()) for t in (x, native, native_scales, result)]
            args.extend(ctypes.c_int(v) for v in (batch, WIDTH, K))
            params = (ctypes.c_void_p * len(args))(*(ctypes.addressof(v) for v in args))
            driver.check(driver.lib.cuLaunchKernel(function, WIDTH//16, 1, 1, 64, 1, 1, 0,
                         torch.cuda.current_stream(x.device).cuda_stream, params, None), "SwiGLU")
        else:
            both = apply_gptq_marlin_linear(input=x, weight=w, weight_scale=scales,
                        weight_zp=zp, workspace=None, wtype=scalar_types.uint8b128,
                        input_size_per_partition=K, output_size_per_partition=WIDTH*2, bias=None)
            torch.ops._C.silu_and_mul(result, both)
        return result

    @fused.register_fake
    def fake(x, w, scales, zp, native, native_scales):
        return x.new_empty((x.shape[0], WIDTH))

    @lru_cache(maxsize=None)
    def log_path(device, short):
        LOGGER.info("GPTQ8 SwiGLU device=%s path=%s", device, "native" if short else "marlin")

    prepare = MarlinLinearKernel.process_weights_after_loading
    forward = Qwen2MLP.forward

    def prepare_layer(kernel, layer):
        prepare(kernel, layer)
        config = kernel.config
        if not (layer.prefix.endswith(".mlp.gate_up_proj") and layer.bias is None
                and not layer.gather_output and layer.tp_size == 2
                and config.partition_weight_shape == (K, WIDTH*2)
                and config.weight_type == scalar_types.uint8b128 and not config.zero_points
                and config.group_size == 128 and config.act_type == torch.float16):
            return
        w, scales, _ = kernel._get_weight_params(layer)
        if torch.cuda.get_device_capability(w.device) != (7, 5):
            return
        native, native_scales = pack_weights(w, scales)
        layer.register_buffer("_t4_weight", native, persistent=False)
        layer.register_buffer("_t4_scales", native_scales, persistent=False)
        layer._t4_weight_names = (kernel.w_q_name, kernel.w_s_name, kernel.w_zp_name)
        load_kernel(w.device.index)
        LOGGER.info("GPTQ8 SwiGLU prepared %s", layer.prefix)

    def fused_forward(self, x):
        layer = self.gate_up_proj
        if not hasattr(layer, "_t4_weight_names") or x.ndim != 2 or x.dtype != torch.float16:
            return forward(self, x)
        w, s, z = layer._t4_weight_names
        intermediate = torch.ops.qwen_t4.gptq8_swiglu(x, getattr(layer, w), getattr(layer, s),
                               getattr(layer, z), layer._t4_weight, layer._t4_scales)
        result, _ = self.down_proj(intermediate)
        return result

    MarlinLinearKernel.process_weights_after_loading = prepare_layer
    Qwen2MLP.forward = fused_forward
    Qwen2MLP._t4_gptq8_fused = True
