"""Private transfer check on new requests. Run as a client of the unmodified server."""
import argparse
import asyncio
import hashlib
import json
import random
import time
from pathlib import Path

import aiohttp

DOLLY = 'databricks/databricks-dolly-15k'
REVISION = 'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a'
ARC = 'allenai/ai2_arc'
ARC_REVISION = '210d026faf9955653af8916fad021475a3f00453'
LANG = (
    ('Read the notes and explain the main point.', 'Answer only with the integer.'),
    ('Прочитай заметки и объясни главную мысль.', 'Ответь только целым числом.'),
    ('Lee las notas y explica la idea principal.', 'Responde solo con el número entero.'),
)


def make_plan(seeds, rows, tokenizer, exam):
    # Mix contexts from different human-written examples; draw new notes for each request.
    docs = [row['context'] for row in rows if len(row['context']) >= 800]
    def passage(rng, size):
        tokens = []
        while len(tokens) < size:
            tokens.extend(tokenizer.encode(rng.choice(docs) + '\n\n', add_special_tokens=False))
        return tokenizer.decode(tokens[:size])

    groups = []
    exam_order = random.Random(seeds[0]).sample(exam,48*len(seeds))
    for seed_index, seed in enumerate(seeds):
        rng = random.Random(seed)
        for phase, widths in [('single', (3,)), ('chat', (32,)), ('documents', (64,)),
                              ('burst', (8, 64, 8)), ('questions', (24,)), ('science', (48,))]:
            for wave, width in enumerate(widths):
                requests = []
                for index in range(width):
                    lang = index % len(LANG)
                    instruction, answer_format = LANG[lang]
                    row = rng.choice(rows)
                    body = dict(model='qwen3-8b', temperature=rng.choice([0, 0.35, 0.7]),
                                seed=rng.randrange(2**31), ignore_eos=True)
                    route = 'chat/completions'
                    expected = None
                    if phase == 'questions':
                        a,b,c = rng.sample(range(10,90),3)
                        kind = (index // len(LANG)) % 4
                        problems = [
                            (f'({a} + {b}) - {c} = ?', a+b-c),
                            (f'Python: xs = [{a}, {b}, {c}]; xs.reverse(); xs[1] + xs[-1] = ?', a+b),
                            (f'ID 41 → {a}; ID 72 → {b}; ID 93 → {c}. ID 72 → ?', b),
                            (f'max({a}, {b}, {c}) - min({a}, {b}, {c}) = ?', max(a,b,c)-min(a,b,c)),
                        ]
                        text, expected = problems[kind]
                        messages = [dict(role='user',content=text+' '+answer_format)]
                        body.update(temperature=0, max_tokens=32, ignore_eos=False, stream=False)
                    elif phase == 'science':
                        item = exam_order[48*seed_index+index]
                        labels = item['choices']['label']
                        answers = item['choices']['text']
                        choices = '\n'.join(f'{label}. {answer}' for label,answer in zip(labels,answers))
                        expected = item['answerKey']
                        if expected not in labels:
                            raise ValueError(f"Unknown answer label in ARC item {item['id']}")
                        text = item['question']+'\n'+choices+'\nReply with just the label of the correct option.'
                        messages = [dict(role='user',content=text)]
                        body.update(temperature=0,max_tokens=24,ignore_eos=False,stream=False)
                    else:
                        span, outputs = {
                            'single': ((180,620),(400,650)), 'chat': ((380,2800),(84,430)),
                            'documents': ((2800,4600),(24,96)), 'burst': ((160,2600),(90,530))
                        }[phase]
                        text = passage(rng,rng.randint(*span)) + '\n\n' + instruction
                        messages = [dict(role='user',content=text)]
                        if phase=='chat':
                            messages = [dict(role='system',content='You are a multilingual reading assistant.'),
                                        dict(role='user',content=row['instruction']),
                                        dict(role='assistant',content=row['response'][:900]), *messages]
                        elif index % 4 == 1:
                            route = 'completions'
                            body['prompt'] = text
                        body.update(max_tokens=rng.randint(*outputs), stream=index%4 != 3)
                    if route == 'chat/completions':
                        body.update(messages=messages,chat_template_kwargs={'enable_thinking':False})
                    if body['stream']:
                        body['stream_options'] = {'include_usage':True}
                    requests.append(dict(route=route,body=body,expected=expected))
                groups.append(dict(seed=seed,phase=phase,wave=wave,requests=requests))
    return groups


async def call(session, case):
    body = case['body']
    start = time.monotonic()
    result = dict(route=case['route'],stream=body['stream'],want=body['max_tokens'])
    try:
        async with session.post('http://127.0.0.1:8000/v1/'+case['route'],json=body) as response:
            response.raise_for_status()
            if body['stream']:
                if response.content_type!='text/event-stream':
                    raise ValueError('wrong SSE content type')
                events,usage,done,first,last = 0,None,False,None,None
                async for line in response.content:
                    if not line.startswith(b'data:'):
                        continue
                    data=line[5:].strip()
                    if data==b'[DONE]':
                        done=True
                        break
                    if usage is not None:
                        raise ValueError('event after usage')
                    chunk=json.loads(data)
                    for choice in chunk['choices']:
                        piece=choice.get('text') or choice.get('delta',{}).get('content')
                        if piece:
                            now=time.monotonic()
                            if first is None:first=now
                            last=now
                            events+=1
                    usage=chunk.get('usage')
                if not (done and usage and events>=2 and last>first):
                    raise ValueError('incomplete or non-incremental stream')
                result.update(events=events,ttft_s=first-start,stream_span_s=last-first)
            else:
                data=await response.json()
                choice=data['choices'][0]
                text=choice.get('text') if case['route']=='completions' else choice['message']['content']
                if not isinstance(text,str) or not text.strip():
                    raise ValueError('empty answer')
                if case['expected'] is not None:
                    result['correct']=text.strip()==str(case['expected'])
                    result.update(expected=case['expected'],answer=text,finish_reason=choice.get('finish_reason'))
                usage=data['usage']
            prompt,answer=usage['prompt_tokens'],usage['completion_tokens']
            if prompt<=0 or not 0<answer<=body['max_tokens'] or usage['total_tokens']!=prompt+answer:
                raise ValueError('invalid usage')
            if body['ignore_eos'] and answer!=body['max_tokens']:
                raise ValueError('truncated answer')
            result.update(prompt_tokens=prompt,completion_tokens=answer,ok=True)
    except (aiohttp.ClientError,TimeoutError,ValueError,KeyError,TypeError,IndexError) as exc:
        result.update(ok=False,error=f'{type(exc).__name__}: {exc}')
    result['seconds']=time.monotonic()-start
    return result


async def check_context(plan, out, context_tokens):
    from transformers import AutoTokenizer

    groups = json.loads(plan.read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(
        'Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218')
    ids = []
    for group in groups:
        if group['phase'] == 'documents':
            for case in group['requests']:
                body = case['body']
                passage = body['prompt'] if 'prompt' in body else body['messages'][-1]['content']
                ids.extend(tokenizer.encode(passage + '\n\n', add_special_tokens=False))
                if len(ids) > context_tokens:
                    break
        if len(ids) > context_tokens:
            break
    output_tokens = 16
    if context_tokens <= output_tokens or len(ids) <= context_tokens:
        raise ValueError('Insufficient context for the boundary check')

    def completion(length):
        return {'route': 'completions', 'expected': None,
                'body': {'model': 'qwen3-8b', 'prompt': ids[:length], 'temperature': 0,
                         'max_tokens': output_tokens, 'ignore_eos': True, 'stream': False}}

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=440)) as session:
        limit = await call(session, completion(context_tokens - output_tokens))
        async with session.post('http://127.0.0.1:8000/v1/completions',
                                json=completion(context_tokens + 1)['body']) as response:
            status = response.status
            error = (await response.text())[:500]
        recovery = await call(session, completion(64))
    passed = (limit['ok'] and limit['prompt_tokens'] + limit['completion_tokens'] == context_tokens
              and status == 400 and recovery['ok'] and recovery['prompt_tokens'] == 64)
    out.write_text(json.dumps({'context_tokens': context_tokens, 'at_limit': limit,
                               'oversized_status': status, 'oversized_body': error,
                               'following_request': recovery, 'passed': passed}))
    print('Context check:', passed, 'oversized HTTP status:', status, flush=True)


async def replay(plan, out, *, quality_only=False):
    groups=json.loads(plan.read_bytes())
    report=dict(plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),waves=[])
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=440)) as session:
        for group in groups:
            if quality_only and group['phase'] not in ('questions','science'):
                continue
            start=time.monotonic()
            if group['phase']=='single':
                results=[await call(session,c) for c in group['requests']]
            else:
                results=await asyncio.gather(*(call(session,c) for c in group['requests']))
            wave={k:group[k] for k in ('seed','phase','wave')}
            wave.update(monotonic_start=start,seconds=time.monotonic()-start,requests=results)
            report['waves'].append(wave)
            out.write_text(json.dumps(report))
            print(group['seed'],group['phase'],sum(r['ok'] for r in results),'/',len(results),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--seeds',type=int,nargs='+')
    mode.add_argument('--out',type=Path)
    mode.add_argument('--context-out',type=Path,help='Check the full context and recovery on the running server')
    parser.add_argument('--context-tokens',type=int,default=16384)
    parser.add_argument('--quality-only',action='store_true',help='Replay the two graded groups of an existing plan')
    args=parser.parse_args()
    if args.seeds:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer
        import pyarrow.parquet as pq
        if len(set(args.seeds))!=len(args.seeds):parser.error('seeds must be distinct')
        source=hf_hub_download(DOLLY,'databricks-dolly-15k.jsonl',repo_type='dataset',revision=REVISION)
        rows=[json.loads(line) for line in Path(source).read_text().splitlines()]
        questions=hf_hub_download(ARC,'ARC-Challenge/test-00000-of-00001.parquet',repo_type='dataset',revision=ARC_REVISION)
        exam=pq.read_table(questions).to_pylist()
        tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218')
        with args.plan.open('x') as stream:
            json.dump(make_plan(args.seeds,rows,tok,exam),stream,ensure_ascii=False)
    elif args.context_out:
        asyncio.run(check_context(args.plan,args.context_out,args.context_tokens))
    else:
        asyncio.run(replay(args.plan,args.out,quality_only=args.quality_only))
