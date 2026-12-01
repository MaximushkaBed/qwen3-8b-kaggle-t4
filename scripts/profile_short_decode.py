"""Capture short, warmed decode traces on the GPTQ8 release server with one and 32 clients."""
import json
from concurrent.futures import ThreadPoolExecutor
from profile_prefill import post, summarize, TRACE_DIR
from greedy_parity import PROMPTS


def complete(index, batch, tokens):
    request = dict(model='qwen3-8b', prompt=f'Work order {batch}-{index}. {PROMPTS[index % len(PROMPTS)]}',
                   ignore_eos=True, max_tokens=tokens, temperature=0)
    result = post('/v1/completions', request)
    if result['usage']['completion_tokens'] != tokens:
        raise ValueError('Wrong completion length during decode profiling')


def measure(clients):
    # Warm the model and the relevant CUDA graphs independently of the recorded requests.
    with ThreadPoolExecutor(max_workers=clients) as pool:
        list(pool.map(lambda i: complete(i, 'warmup', 32), range(clients)))
        before = set(TRACE_DIR.rglob('*.pt.trace.json*'))
        post('/start_profile', dict(profile_prefix=f'clients-{clients}', delay_iterations=4))
        try:
            list(pool.map(lambda i: complete(i, 'trace', 48), range(clients)))
        finally:
            post('/stop_profile', {})
    paths = sorted(set(TRACE_DIR.rglob('*.pt.trace.json*')) - before)
    rows = [summarize(p) for p in paths]
    if len([r for r in rows if r['kernel_duration_us_sum'] > 0]) < 2:
        raise RuntimeError(f'Missing GPU kernel events for the two ranks: {paths}')
    return rows


if __name__ == '__main__':
    output = TRACE_DIR.parent / 'decode-attribution.json'
    report = dict(method='Warmed, authored prompts. Per-worker shares sum CUDA kernel durations, including overlaps.')
    for clients in (1, 32):
        report[str(clients)] = measure(clients)
        output.write_text(json.dumps(report, indent=2) + '\n')
        print(clients, [r['kernel_time_share'] for r in report[str(clients)]], flush=True)
