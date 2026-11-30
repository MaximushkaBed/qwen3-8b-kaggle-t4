"""Compare first EAGLE3 proposals on fixed, independently authored target prefixes."""
import argparse
import json
import os
from pathlib import Path
import time
from types import MethodType

from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from compact_draft import mlp_rows, neuron_order, target_ids, vocabulary_rows
from weights import matches

ROOT = Path(__file__).resolve().parents[1]
# Held independent of the original short probes. Only fixed demonstration text is used.
PASSAGES = [
    ("The pressure gauge reads zero even though the pump is running.", " First close the isolation valve and compare the gauge with a calibrated reference. A blocked impulse line can trap an old reading."),
    ("A student is learning what a Python generator does.", " The generator keeps its local variables between calls. Calling next resumes it at the yield expression and returns the next value."),
    ("For the museum lighting plan, explain how to protect a watercolor.", " Limit the time the paper spends under bright light. Measure illumination at the surface and rotate the work into dark storage."),
    ("Как испечь хлеб с хрустящей корочкой?", " Разогрей духовку заранее. В начале выпечки подай немного пара, а ближе к концу открой заслонку, чтобы корочка подсохла."),
    ("Le tram est en retard et le quai est plein.", " La conductrice annonce un changement de voie. Les voyageurs se déplacent vers le panneau bleu pour attendre le prochain départ."),
    ("Write a small SQL expression that keeps rows whose timestamp is present.", " SELECT account_id, event_time FROM events WHERE event_time IS NOT NULL ORDER BY event_time DESC;"),
    ("Two clocks lose different numbers of seconds each day.", " After a week, subtract the total loss of the faster clock from the loss of the slower clock to obtain their separation."),
    ("Why does a bicycle tire become soft over the winter?", " Gas diffuses slowly through the inner tube. The temperature also affects pressure, so a cold tire can feel softer before any air escapes."),
]


def linear_fp16_weights(module, x):
    bias = None if module.bias is None else module.bias.half().float()
    return F.linear(x.float(), module.weight.half().float(), bias)


def read_verified(folder, name):
    manifest = json.loads((ROOT / "scripts" / name).read_text())
    if not matches(folder, manifest["files"]):
        raise ValueError(f"Unverified weights in {folder}")
    return manifest["revision"]


def cases(tokenizer):
    historical = json.loads((ROOT / "experiments/eagle-v1/fp16-tp-matched/greedy-tokens.json").read_text())
    for i, sample in enumerate(historical):
        req = sample["request"]
        if "messages" in req:
            prompt = tokenizer.apply_chat_template(req["messages"], tokenize=False, add_generation_prompt=True,
                                                   **req["chat_template_kwargs"])
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
        else:
            prefix = tokenizer.encode(req["prompt"], add_special_tokens=True)
        assert len(prefix) == sample["usage"]["prompt_tokens"]
        yield "historical", i, prefix, sample["token_ids"]
    for i, (prompt, passage) in enumerate(PASSAGES):
        yield "independent", i, tokenizer.encode(prompt), tokenizer.encode(passage, add_special_tokens=False)


def draft_attention(embedding, aux, weights):
    def norm(x, key):
        return F.rms_norm(x, (x.shape[-1],), weights[key + ".weight"], eps=1e-6)

    residual = norm(F.linear(aux, weights["fc.weight"]), "layers.0.hidden_norm")
    x = torch.cat([norm(embedding, "layers.0.input_layernorm"), residual], -1)
    length = x.shape[1]
    inv = 1000000.0 ** (-torch.arange(0, 128, 2).float() / 128)
    angles = torch.outer(torch.arange(length).float(), inv).repeat(1, 2)
    def projection(name, heads, rotate):
        weight = weights[f"layers.0.self_attn.{name}_proj.weight"]
        y = F.linear(x, weight).reshape(1, length, heads, 128).transpose(1, 2)
        if rotate:
            left, right = y.chunk(2, -1)
            y = y * angles.cos() + torch.cat([-right, left], -1) * angles.sin()
        return y
    q = projection("q", 32, True)
    k = projection("k", 8, True).repeat_interleave(4, dim=1)
    v = projection("v", 8, False).repeat_interleave(4, dim=1)
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    attn = attn.transpose(1, 2).reshape(1, length, 4096)
    h = residual + F.linear(attn, weights["layers.0.self_attn.o_proj.weight"])
    return h, norm(h, "layers.0.post_attention_layernorm")


@torch.inference_mode()
def evaluate(target, head, out):
    started = time.monotonic()
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    target_revision = read_verified(target, "fp16-files.json")
    head_revision = read_verified(head, "eagle3-files.json")
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(target, dtype=torch.bfloat16, attn_implementation="eager").eval()
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = MethodType(linear_fp16_weights, module)
        elif "RMSNorm" in type(module).__name__:
            module.to(dtype=torch.float32)

    original = load_file(str(head / "model.safetensors"))
    ids = target_ids(original)
    embed = original.pop("embed_tokens.weight")
    full_vocab, full_width = len(ids), original["layers.0.mlp.up_proj.weight"].shape[0]
    order = neuron_order(original)
    widths = (full_width, 9216, 6144)
    vocabs = (full_vocab, 24576, 16384, 8192)
    selections = {v: vocabulary_rows(ids, v, tokenizer.all_special_ids) for v in vocabs}
    weights = {k: v.half().float() for k, v in original.items() if k.endswith(".weight")}
    mlps = {w: mlp_rows(weights, order[:w].sort().values) for w in widths[1:]}
    mlps[full_width] = weights
    prior = json.loads((ROOT / "experiments/draft-embedding-proposals.json").read_text())
    records = []
    control_differences = []
    for split, index, prefix, continuation in cases(tokenizer):
        tokens = torch.tensor([prefix + continuation])
        inputs = model.get_input_embeddings()(tokens).half().float()
        states = model.model(inputs_embeds=inputs[:, :-1], use_cache=False, output_hidden_states=True).hidden_states
        start = len(prefix) - 2
        ordinary = model.lm_head(states[-1][:, start + 1:]).argmax(-1)[0]
        reference = torch.tensor(continuation) if split == "historical" else ordinary
        assert len(reference) == len(continuation)
        aux = torch.cat([states[layer] for layer in (2, 18, 33)], -1)
        h, norm = draft_attention(embed[tokens[:, 1:]].half().float(), aux, weights)
        proposals = {}
        for width, mlp in mlps.items():
            base = "layers.0.mlp."
            gate = F.silu(F.linear(norm, mlp[base + "gate_proj.weight"]))
            middle = gate * F.linear(norm, mlp[base + "up_proj.weight"])
            hidden = h + F.linear(middle, mlp[base + "down_proj.weight"])
            hidden = F.rms_norm(hidden, (4096,), weights["norm.weight"], eps=1e-6)
            logits = F.linear(hidden, weights["lm_head.weight"])[0, start:-1]
            for v, rows in selections.items():
                proposals[f"{v}x{width}"] = ids[rows][logits[:, rows].argmax(-1)].tolist()
        full = proposals[f"{full_vocab}x{full_width}"]
        if split == "historical":
            saved = prior["probes"][index]["predictions"]["original"]
            if full != saved:
                control_differences.append(index)
        assert all(len(x) == len(reference) for x in proposals.values())
        records.append(dict(split=split, index=index, target=reference.tolist(), proposals=proposals))
        print(split, index, len(reference), flush=True)
    summary = {}
    for v in vocabs:
        for w in widths:
            key = f"{v}x{w}"
            data = {"removed_weight_bytes": (full_vocab-v + 3*(full_width-w)) * 4096 * 2}
            for split in ("historical", "independent"):
                pairs = [(x, y) for row in records if row["split"] == split
                         for x, y in zip(row["proposals"][key], row["target"])]
                data[split] = {"matches": sum(x == y for x, y in pairs), "positions": len(pairs)}
            summary[key] = data
    report = dict(target_revision=target_revision, head_revision=head_revision,
                  reference="Historical native target tokens or CPU greedy Qwen at fixed independent prefixes",
                  summary=summary, records=records, control_differences=control_differences, seconds=time.monotonic()-started)
    out.write_text(json.dumps(report, separators=(",", ":")))
    print(json.dumps(summary), flush=True)
    if control_differences:
        raise RuntimeError(f"Original head changed on probes {control_differences}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    evaluate(a.target, a.head, a.out)
