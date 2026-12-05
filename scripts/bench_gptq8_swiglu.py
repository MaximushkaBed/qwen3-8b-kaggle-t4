"""Time fused, byte-preserving gate/up + SiLU on a Qwen3 GPTQ8 TP2 shard."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import statistics

import numpy as np


def fragment_bytes(codes):
    # [output tile, low/high outputs, group, K tile, K step, lane pair, byte]
    n, k = codes.shape
    if codes.dtype != np.uint8 or n % 16 or k % 128:
        raise ValueError('Expected uint8 [N, K] with 16 output and 128 input alignment')
    tiles = codes.reshape(n // 16, 2, 8, k // 32, 4, 4, 2)
    return np.ascontiguousarray(tiles.transpose(0, 3, 2, 5, 4, 1, 6)).reshape(n//16, k//32, 32, 16)


def check_layout():
    rng = np.random.default_rng(931)
    codes = rng.integers(0, 256, size=(64, 384), dtype=np.uint8)
    packed = fragment_bytes(codes)
    restored = np.empty_like(codes)
    for nt, kt, lane, byte in np.ndindex(packed.shape):
        channel = nt * 16 + lane // 4 + 8 * ((byte // 2) % 2)
        column = kt * 32 + 8 * (byte // 4) + (lane % 4) * 2 + byte % 2
        restored[channel, column] = packed[nt, kt, lane, byte]
    np.testing.assert_array_equal(restored, codes)
    q = np.arange(256, dtype=np.uint16)
    np.testing.assert_array_equal((0x6400 | q).view(np.float16) - 1152, q.astype(np.float16) - 128)


def layer_weights(layer, rank, manifest):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from probe_gptq8_margins import dequantize

    def fetch(filename):
        return hf_hub_download(manifest['repo'], filename, revision=manifest['revision'])

    files = json.loads(Path(fetch('model.safetensors.index.json')).read_bytes())['weight_map']
    matrices, scales, references = [], [], []
    with ExitStack() as opened:
        readers = {}
        for proj in ('gate_proj', 'up_proj'):
            prefix = f'model.layers.{layer}.mlp.{proj}.'
            tensors = []
            for suffix in ('qweight', 'qzeros', 'scales', 'g_idx'):
                filename = files[prefix + suffix]
                if filename not in readers:
                    readers[filename] = opened.enter_context(safe_open(fetch(filename), framework='pt', device='cpu'))
                tensors.append(readers[filename].get_tensor(prefix + suffix))
            w, z, s, g = tensors
            width = w.shape[1] // 2
            start, end = rank * width, (rank + 1) * width
            w, s = w[:,start:end].contiguous(), s[:,start:end].contiguous()
            ref = dequantize(w, z[:,start//4:end//4], s, g).half()
            matrices.append(w)
            scales.append(s)
            references.append(ref)
    return torch.cat(matrices, 1), torch.cat(scales, 1), torch.cat(references, 0)


def benchmark(out):
    import cupy as cp
    import torch
    from vllm import _custom_ops as ops
    from vllm.scalar_type import scalar_types
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_make_workspace_new, marlin_permute_scales, MARLIN_MAX_BLOCKS_PER_SM)
    from bench_marlin_projections import capture, elapsed, relative_rms

    if torch.cuda.get_device_capability() != (7,5):
        raise RuntimeError('Expected a Tesla T4')
    base = Path(__file__).parent
    manifest = json.loads((base/'gptq8-files.json').read_text())
    module = cp.RawModule(code=(base/'sm75/gptq8_swiglu.cu').read_text(), options=('--std=c++17',))
    kernels = {(layout,i):module.get_function(f'{layout}_s{i}')
               for layout in ('swiglu','marlin','wide') for i in (1,2,4,8)}
    rng = random.Random(1661)
    torch.manual_seed(1661)
    rows = []
    report = dict(device=torch.cuda.get_device_name(), checkpoint=manifest['repo'],
                  revision=manifest['revision'], torch=torch.__version__, seed=1661, rows=rows)
    for layer, rank in ((0,0),(18,1)):
        w, scales, ref = layer_weights(layer, rank, manifest)
        packed = w.numpy().view(np.uint32)
        shifts = np.array([0,8,16,24],dtype=np.uint32)
        codes = (packed[:,None,:] >> shifts[None,:,None]).astype(np.uint8).reshape(-1,w.shape[1]).T
        fragments = fragment_bytes(codes)
        weight = torch.from_numpy(fragments).cuda()
        sc = scales.cuda().half()
        n, k = ref.shape
        assert (n,k)==(12288,4096)
        marlin = ops.gptq_marlin_repack(w.cuda(), k, n, 8)
        reordered_sc = marlin_permute_scales(sc,k,n,128)
        dense = ref.cuda().double()
        ws = marlin_make_workspace_new(sc.device,MARLIN_MAX_BLOCKS_PER_SM)
        for m in (1,2,4,8):
            x = torch.randn(m,k,device='cuda',dtype=torch.float16)
            y = torch.empty(m,n//2,device='cuda',dtype=x.dtype)
            arguments = {}
            for layout, w_layout, s_layout in (('swiglu',weight,sc),('marlin',marlin,reordered_sc)):
                arrays = tuple(cp.from_dlpack(a) for a in (x,w_layout,s_layout,y))
                arguments[layout] = arrays + (np.int32(m),np.int32(n//2),np.int32(k))
            gate, up = (x.double() @ dense.T).half().chunk(2,dim=1)
            reference = (torch.nn.functional.silu(gate.float()).half() * up).float()
            def stock():
                both=ops.marlin_gemm(x,None,marlin,None,reordered_sc,None,None,ws,scalar_types.uint8b128,
                                     m,n,k,False,True,False)
                torch.ops._C.silu_and_mul(y,both)
                return y
            def fused(layout,split):
                with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                    kernels[layout,split]((n//128 if layout=='wide' else n//32,),
                                          (64*split,),arguments['marlin' if layout=='wide' else layout])
                return y
            variants={'marlin':stock}
            for layout, split in kernels:
                variants[f'{layout}_s{split}'] = lambda layout=layout,split=split:fused(layout,split)
            snapshots = {}
            graphs, errors = {}, {}
            for key,fn in variants.items():
                y.fill_(float('nan'))
                graph, _ = capture(fn)
                graph.replay()
                err = relative_rms(y,reference)
                if not err < 0.003:
                    raise ValueError(f'Layer {layer} M={m} {key}: relative RMS {err}')
                if key.startswith('swiglu_'):
                    snapshots[key.split('_')[1]]=y.clone()
                elif key.startswith(('marlin_','wide_')) and not torch.equal(y,snapshots[key.split('_')[1]]):
                    raise ValueError(f'Weight layouts disagree at layer {layer}, M={m}, {key}')
                errors[key]=err
                graphs[key]=graph
            samples={key:[] for key in variants if key!='marlin'}
            for _ in range(7):
                order=list(samples)
                rng.shuffle(order)
                for key in order:
                    before=elapsed(graphs['marlin'])
                    value=elapsed(graphs[key])
                    after=elapsed(graphs['marlin'])
                    samples[key].append((before,value,after))
            speedups={key:statistics.median((a+c)/(2*b) for a,b,c in times) for key,times in samples.items()}
            rows.append(dict(layer=layer,rank=rank,m=m,n=n,k=k,relative_rms=errors,
                             median_speedup=speedups,bracket_us=samples))
            out.write_text(json.dumps(report, indent=2)+'\n')
            print('Layer',layer,'M',m,'speedup',speedups,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    check_layout()
    if args.out:
        benchmark(args.out)
