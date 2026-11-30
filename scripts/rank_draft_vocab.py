"""Rank Qwen tokens on public training text and Python library sources for draft-only pruning."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

import fsspec
import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

CORPUS = "3ba9d605774198c5868892d7a8deda78031a781f"
PYTHON = "4f8bb3947cfbc20f970ff9d9531e1132a9e95396"
PARQUET = {
    "fineweb-edu-dedup/train-00000-of-00234.parquet": 2395121191,
    "cosmopedia-v2/train-00000-of-00104.parquet": 1174424341,
}
PER_SOURCE = 262144


def training_documents(path, size):
    url = f"https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/{CORPUS}/{path}"
    with fsspec.filesystem("http").open(url, size=size, block_size=1024 * 1024) as stream:
        shard = pq.ParquetFile(stream, pre_buffer=False)
        for batch in shard.iter_batches(batch_size=32, columns=["text"]):
            yield from batch.column(0).to_pylist()


def python_documents():
    url = f"https://codeload.github.com/python/cpython/tar.gz/{PYTHON}"
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
            for member in archive:
                path = Path(member.name)
                if (member.isfile() and path.suffix == ".py" and path.parts[1:2] == ("Lib",)
                        and not any(p in ("test", "tests") for p in path.parts)):
                    yield archive.extractfile(member).read().decode("utf-8", errors="replace")


def count_tokens(tokenizer, documents):
    counts = Counter()
    used = 0
    try:
        for text in documents:
            ids = tokenizer.encode(text[:32768], add_special_tokens=False).ids[:min(4096, PER_SOURCE - used)]
            counts.update(ids)
            used += len(ids)
            if used == PER_SOURCE:
                return counts
    finally:
        documents.close()
    raise ValueError(f"Source ended after {used} tokens")


def rank(tokenizer_path, out):
    manifest = json.loads(Path(__file__).with_name("fp16-files.json").read_text())
    with tokenizer_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["files"]["tokenizer.json"]["sha256"]:
            raise ValueError("Tokenizer did not match the pinned Qwen snapshot")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    totals = Counter()
    sources = {}
    for name, documents in [(p, training_documents(p, s)) for p, s in PARQUET.items()] + [("cpython/Lib", python_documents())]:
        counts = count_tokens(tokenizer, documents)
        totals.update(counts)
        sources[name] = {"tokens": counts.total(), "distinct": len(counts)}
        print(name, sources[name], flush=True)
    ranking = sorted(totals, key=lambda i: (-totals[i], i))
    out.write_text(json.dumps(dict(smollm_revision=CORPUS, cpython_revision=PYTHON, qwen_revision=manifest["revision"],
        per_source=PER_SOURCE, sources=sources, ranked_target_ids=ranking), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rank(args.tokenizer, args.out)
