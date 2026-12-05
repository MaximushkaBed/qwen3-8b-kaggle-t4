"""Compare frozen servers on external quality examples with the contest's three graders."""
import argparse
import ast
import asyncio
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import aiohttp

MBPP_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
COUNTS = {"gsm8k": 400, "cruxeval": 300, "triviaqa": 300}


def load_kit(path):
    module = importlib.util.spec_from_file_location("transfer_kit_quality", path / "quality.py")
    kit = importlib.util.module_from_spec(module)
    module.loader.exec_module(kit)
    return kit


def mbpp_case(row):
    for test in row["test_list"]:
        try:
            statement, = ast.parse(test).body
            if not isinstance(statement, ast.Assert):
                continue
            comparison = statement.test
            if not (isinstance(comparison, ast.Compare) and len(comparison.ops) == 1
                    and isinstance(comparison.ops[0], ast.Eq)
                    and isinstance(comparison.left, ast.Call) and isinstance(comparison.left.func, ast.Name)):
                continue
            for node in [*comparison.left.args, *(arg.value for arg in comparison.left.keywords)]:
                ast.literal_eval(node)
            gold = ast.get_source_segment(test, comparison.comparators[0])
            ast.literal_eval(gold)
            call = ast.get_source_segment(test, comparison.left)
        except (SyntaxError, ValueError, TypeError):
            continue
        return {"prompt": "What does this Python call return?\n\n```python\n" + row["code"]
                          + "\n\n" + call + "\n```\n\nThink briefly if you need to, then finish with a line "
                            "'Answer: <Python literal>'.",
                "gold": gold, "max_tokens": 400, "task_id": row["task_id"]}
    return None


def build_plan(kit, seed, *, excluded_ids=frozenset()):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    # Redirect only the two corpus loaders in this standalone test process to training partitions.
    kit.Q = {**kit.Q, "data": {k: dict(v) for k, v in kit.Q["data"].items()}}
    kit.Q["data"]["gsm8k"]["file"] = "main/train-00000-of-00001.parquet"
    kit.Q["data"]["triviaqa"]["file"] = "rc.nocontext/train-00000-of-00001.parquet"
    code = []
    for split in ("train", "validation", "test"):
        file = hf_hub_download("google-research-datasets/mbpp", f"full/{split}-00000-of-00001.parquet",
                               repo_type="dataset", revision=MBPP_REVISION)
        for row in pq.read_table(file, columns=["task_id", "code", "test_list"]).to_pylist():
            item = mbpp_case(row)
            if item is not None:
                code.append(item)
    pools = {"gsm8k": kit.math_items(), "cruxeval": code, "triviaqa": kit.facts_items()}
    rng = random.Random(seed)
    plan = []
    for grader, pool in pools.items():
        unique = {item["prompt"]: item for item in pool}
        keyed = {hashlib.sha256(prompt.encode()).hexdigest(): item for prompt, item in unique.items()}
        eligible = [key for key in keyed if key not in excluded_ids]
        for key in rng.sample(eligible, COUNTS[grader]):
            plan.append({**keyed[key], "grader": grader, "id": key})
    rng.shuffle(plan)
    return plan


async def evaluate(kit, items, out, digest):
    limit = asyncio.Semaphore(32)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as session:
        async def request(item):
            body = {"model": "qwen3-8b", "temperature": 0, "max_tokens": item["max_tokens"],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": item["prompt"]}]}
            result = {"id": item["id"], "grader": item["grader"]}
            try:
                async with limit, session.post("http://127.0.0.1:8000/v1/chat/completions", json=body) as response:
                    response.raise_for_status()
                    data = await response.json()
                choice = data["choices"][0]
                answer = choice["message"]["content"]
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("Empty answer")
                result.update(correct=bool(kit.SOURCES[item["grader"]][1](answer, item["gold"])),
                              finish=choice["finish_reason"], completion_tokens=data["usage"]["completion_tokens"],
                              answer=answer)
            except (aiohttp.ClientError, TimeoutError, ValueError, IndexError, TypeError, KeyError) as exc:
                result.update(correct=False, error=f"{type(exc).__name__}: {exc}")
            return result

        rows = await asyncio.gather(*(request(item) for item in items))
    report = {"plan_sha256": digest, "count": len(rows), "correct": sum(r["correct"] for r in rows),
              "errors": sum("error" in r for r in rows), "items": rows}
    out.write_text(json.dumps(report, ensure_ascii=False))
    print({key: report[key] for key in ("count", "correct", "errors")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--exclude-plan", type=Path, help="Generate a new plan excluding every prompt in this plan")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.exclude_plan and args.seed is None:
        parser.error("--exclude-plan requires --seed")
    kit = load_kit(args.kit)
    if args.seed is not None:
        excluded_ids = {item["id"] for item in json.loads(args.exclude_plan.read_bytes())} if args.exclude_plan else set()
        items = build_plan(kit, args.seed, excluded_ids=excluded_ids)
        with args.plan.open("x") as stream:
            json.dump(items, stream, ensure_ascii=False)
    else:
        blob = args.plan.read_bytes()
        items = json.loads(blob)
        if {k: sum(i["grader"] == k for i in items) for k in COUNTS} != COUNTS or len({i["id"] for i in items}) != 1000:
            raise ValueError("Incomplete or duplicate transfer plan")
        asyncio.run(evaluate(kit, items, args.out, hashlib.sha256(blob).hexdigest()))
