"""Compare next-token distributions on original prose, using one dense CPU execution path."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from build_attention_awq import INDEX, mlp_parameter
from weights import resolve

PASSAGES = [
    "The morning train stopped just outside the station. Through the mist, the conductor could see a fallen branch lying across the track.",
    "A baker measures flour by weight because the volume of a cup changes when the flour settles. She writes the mass in grams beside each ingredient.",
    "When the water level fell, an old stone bridge emerged near the shore. Nobody in the village remembered the road that had once crossed it.",
    "A database transaction groups several operations into one unit. If a failure happens before the commit, the client can roll back the whole transaction.",
    "A triangle with two equal sides has two equal angles. Drawing the line from the vertex to the midpoint of the base reveals the symmetry.",
    "The astronomer marked the position of the comet on three successive nights. The points described a gentle curve against the background stars.",
    "def running_total(values):\n    result = []\n    total = 0\n    for value in values:\n        total += value\n        result.append(total)\n    return result",
    "На остановке стоял велосипед с плетёной корзиной. Когда дождь закончился, хозяйка вытерла сиденье, положила в корзину книгу и поехала домой.",
    "Проверьте результат двумя способами. Сначала сложите числа в прямом порядке, затем объедините самое большое и самое маленькое числа в пары.",
    "Мұғалім тақтаға екі шеңбер сызды. Оқушылар олардың радиустарын өлшеп, нәтижелерін дәптерге жазды.",
    "Pour conserver les graines, le jardinier les a placées dans des enveloppes en papier. Il a noté sur chacune la variété et la date de récolte.",
    "The clock on the wall was seven minutes fast. Before calling the next witness, the clerk checked the time on her phone and corrected the record.",
]


def unpack(packed):
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32)
    return ((packed.unsqueeze(-1) >> shifts) & 15).flatten(-2)


def replace_weights(model, awq, mlp):
    index = json.loads((awq / INDEX).read_text())["weight_map"]
    group_size = json.loads((awq / "config.json").read_text())["quantization_config"]["group_size"]
    with ExitStack() as stack:
        shards = {s: stack.enter_context(safe_open(awq / s, framework="pt", device="cpu")) for s in set(index.values())}
        def tensor(name):
            return shards[index[name]].get_tensor(name)
        for name, param in model.named_parameters():
            if mlp_parameter(name) != mlp:
                continue
            if name in index:
                param.copy_(tensor(name))
                continue
            prefix = name.removesuffix("weight")
            packed, zeros, scales = (tensor(prefix + suffix) for suffix in ("qweight", "qzeros", "scales"))
            assert packed.shape == (param.shape[1], param.shape[0] // 8)
            assert scales.shape == (param.shape[1] // group_size, param.shape[0])
            zeros = unpack(zeros)
            for group in range(scales.shape[0]):
                rows = slice(group * group_size, (group + 1) * group_size)
                dense = (unpack(packed[rows]).float() - zeros[group]) * scales[group].float()
                param[:, rows].copy_(dense.T)


def cpu_linear(module, x):
    # On CPU hosts without native BF16 GEMM, convert just the active weight.
    bias = module.bias.float() if module.bias is not None else None
    return torch.nn.functional.linear(x.float(), module.weight.float(), bias).to(x.dtype)


def valid_predictions(logits, batch):
    # In an unpadded passage the old probe uses logits[7:-1] to predict ids[8:].
    valid = batch.attention_mask[:, 8:].bool()
    return logits[:, 7:-1][valid].float().log_softmax(-1), batch.input_ids[:, 8:][valid]


@torch.inference_mode()
def run():
    fp16, awq = (Path(resolve(m["repo"], m["revision"])) for m in (
        json.loads((Path(__file__).parent / name).read_text()) for name in ("fp16-files.json", "awq-files.json")))
    tokenizer = AutoTokenizer.from_pretrained(fp16, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    batch = tokenizer(PASSAGES, padding=True, return_tensors="pt")
    model = AutoModelForCausalLM.from_pretrained(fp16, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = MethodType(cpu_linear, module)
    report = {"dtype": "BF16 weights and layer outputs, FP32 linear accumulation", "device": "cpu",
              "passages": len(PASSAGES), "variants": {}}
    target = None
    for variant in ("original", "mlp-awq", "awq"):
        if variant != "original":
            replace_weights(model, awq, mlp=(variant == "mlp-awq"))
        print(f"Starting batched forward for {variant}", flush=True)
        logits = model(**batch, use_cache=False).logits
        predictions, next_ids = valid_predictions(logits, batch)
        del logits
        if target is None:
            target = predictions
        nll = -predictions.gather(1, next_ids[:, None]).mean().item()
        kl = (target.exp() * (target - predictions)).sum(-1).mean().item()
        agreement = (target.argmax(-1) == predictions.argmax(-1)).float().mean().item()
        report["variants"][variant] = dict(positions=len(next_ids), top1_agreement=agreement,
                                           mean_kl=kl, next_token_nll=nll)
        print(variant, report["variants"][variant], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(), indent=2) + "\n")
