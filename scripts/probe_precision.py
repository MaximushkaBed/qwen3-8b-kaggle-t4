"""Compare next-token distributions on original prose, using one dense CPU execution path."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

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


@torch.inference_mode()
def run():
    fp16, awq = (Path(resolve(m["repo"], m["revision"])) for m in (
        json.loads((Path(__file__).parent / name).read_text()) for name in ("fp16-files.json", "awq-files.json")))
    tokenizer = AutoTokenizer.from_pretrained(fp16)
    model = AutoModelForCausalLM.from_pretrained(fp16, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    report = {"dtype": "bfloat16", "device": "cpu", "passages": len(PASSAGES), "variants": {}}
    with TemporaryDirectory() as temp:
        for variant in ("original", "mlp-awq", "awq"):
            if variant != "original":
                replace_weights(model, awq, mlp=(variant == "mlp-awq"))
            tokens = matches = 0
            kl = nll = 0.0
            for i, text in enumerate(PASSAGES):
                ids = tokenizer(text, return_tensors="pt").input_ids
                predictions = model(input_ids=ids, use_cache=False).logits[0, 7:-1].float().log_softmax(-1)
                ref = Path(temp) / f"{i}.pt"
                if variant == "original":
                    torch.save(predictions, ref)
                    target = predictions
                else:
                    target = torch.load(ref, weights_only=True)
                kl += (target.exp() * (target - predictions)).sum().item()
                matches += (target.argmax(-1) == predictions.argmax(-1)).sum().item()
                nll -= predictions.gather(1, ids[0, 8:, None]).sum().item()
                tokens += len(predictions)
            report["variants"][variant] = dict(positions=tokens, top1_agreement=matches/tokens,
                                                mean_kl=kl/tokens, next_token_nll=nll/tokens)
            print(variant, report["variants"][variant], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(), indent=2) + "\n")
