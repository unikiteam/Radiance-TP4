#!/usr/bin/env python3
"""Measure an explicit burst of synthetic OpenAI chat streams. Dry run by default."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import statistics
import sys
import threading
import time
import urllib.request


def events(lines):
    """Read SSE records, ignoring comments, keepalives and metadata."""
    data = []
    for line in lines:
        line = line.rstrip(b'\r\n')
        if line.startswith(b'data:'):
            data.append(line[5:].lstrip(b' '))
        elif not line and data:
            yield b'\n'.join(data)
            data.clear()


def measure(lines, start, clock=time.perf_counter):
    first = usage = None
    for data in events(lines):
        if data == b'[DONE]':
            break
        chunk = json.loads(data)
        if 'error' in chunk:
            raise ValueError('server reported a streaming error')
        usage = chunk.get('usage') or usage
        for choice in chunk.get('choices') or []:
            delta = choice.get('delta') or {}
            if first is None and any(delta.get(k) for k in ('reasoning_content', 'reasoning', 'content')):
                first = clock()
    else:
        raise ValueError('stream ended without [DONE]')
    end = clock()
    if first is None or not usage:
        raise ValueError('missing content, reasoning or final usage')
    prompt, output = usage['prompt_tokens'], usage['completion_tokens']
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    if prompt <= 0 or output <= 0 or (cached is not None and not 0 <= cached <= prompt):
        raise ValueError('invalid token usage')
    return dict(start=start, first=first, end=end, ttft_s=first-start, elapsed_s=end-start,
                input_tokens=prompt, output_tokens=output, cached_tokens=cached,
                reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                client_decode_tps=(output-1)/(end-first) if output > 1 and end > first else None)


def summarize(rows):
    start = min(r['start'] for r in rows)
    first = max(r['first'] for r in rows) - start
    wall = max(r['end'] for r in rows) - start
    # Half-open response intervals. End events sort before starts at a tie.
    changes = [(r[k], d) for r in rows if r['end'] > r['first']
               for k, d in (('first', 1), ('end', -1))]
    peak = active = 0
    for _, delta in sorted(changes):
        active += delta
        peak = max(active, peak)
    cached = [r['cached_tokens'] for r in rows]
    rates = [r['client_decode_tps'] for r in rows if r['client_decode_tps'] is not None]
    inputs = sum(r['input_tokens'] for r in rows)
    outputs = sum(r['output_tokens'] for r in rows)
    return dict(input_tokens=inputs, output_tokens=outputs,
                cached_tokens=sum(cached) if None not in cached else None,
                wall_s=wall, last_first_s=first, median_ttft_s=statistics.median(r['ttft_s'] for r in rows),
                effective_input_tps=inputs/first if first > 0 else None,
                end_to_end_output_tps=outputs/wall if wall > 0 else None,
                median_client_decode_tps=statistics.median(rates) if rates else None,
                peak_overlapping_streams=peak)


def records(seed, index, count):
    # A stable leading identifier prevents sharing the synthetic body across clients.
    for i in range(count):
        digest = hashlib.sha256(f'{seed}/{index}/{i}'.encode()).digest()
        yield (f'{digest[:6].hex()} pump {i} flow {digest[6]} L/min '
               f'pressure {digest[7]} kPa temperature {digest[8]} C\n')


def prompt(args, index, tokenize):
    suffix = '\nWrite a detailed engineering assessment of these records, including anomalies.'
    if args.prompt_tokens is None:
        return ''.join(records(args.seed, index, args.records)) + suffix

    # Calibrate with the server's own chat template before starting any timers.
    target = args.prompt_tokens
    room = target - tokenize(suffix) - 48
    if room < 1:
        raise ValueError('target too small for this chat template')
    text = ''.join(records(args.seed, index, target // 10 + 1))
    length = min(len(text), room * 2)
    for _ in range(6):
        actual = tokenize(text[:length] + suffix)
        if abs(actual - target) <= 64:
            break
        length = max(1, min(len(text), int(length * (target - 32) / actual)))
    pad = 0
    for _ in range(6):
        message = text[:length] + ' x' * pad + suffix
        delta = target - tokenize(message)
        if delta == 0:
            return message
        if pad + delta < 0:
            length = max(1, length + 3 * delta - 16)
            pad = 0
        else:
            pad += delta
    raise ValueError('could not calibrate prompt length, try --records')


def chat(args, text):
    return {'model': args.model, 'messages': [{'role': 'user', 'content': text}]}


def post(url, body):
    headers = {'Content-Type': 'application/json'}
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    if os.getenv('TP4_BENCH_API_KEY'):
        request.add_unredirected_header('Authorization', 'Bearer ' + os.environ['TP4_BENCH_API_KEY'])
    return request


def burst(args, prompts):
    requests = []
    for text in prompts:
        body = dict(chat(args, text), temperature=0, stream=True, max_tokens=args.max_tokens,
                    stream_options={'include_usage': True})
        if args.ignore_eos:
            body['ignore_eos'] = True
        requests.append(post(args.base_url + '/chat/completions', body))
    barrier = threading.Barrier(len(prompts), timeout=30)

    def send(request):
        barrier.wait()
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            row = measure(response, start)
        if args.ignore_eos and row['output_tokens'] != args.max_tokens:
            raise ValueError('fixed-length stream returned unexpected output count')
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        rows = list(pool.map(send, requests))
    summary = summarize(rows)
    origin = min(r['start'] for r in rows)
    for text, row in zip(prompts, rows):
        row['prompt_sha256'] = hashlib.sha256(text.encode()).hexdigest()
        row['start_offset_s'] = row.pop('start') - origin
        del row['first'], row['end']
    return {'summary': summary, 'requests': rows}


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true', help='send requests to the specified server')
    p.add_argument('--model', required=True)
    p.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    p.add_argument('--concurrency', type=positive, default=1)
    p.add_argument('--seed', type=int, default=1)
    size = p.add_mutually_exclusive_group()
    size.add_argument('--records', type=positive, default=8)
    size.add_argument('--prompt-tokens', type=positive, help='calibrate with Radiance /tokenize')
    p.add_argument('--max-tokens', type=positive, default=64)
    p.add_argument('--ignore-eos', action='store_true', help='require fixed output length on Radiance')
    p.add_argument('--followup', action='store_true', help='append a question and repeat the burst')
    p.add_argument('--timeout', type=positive, default=1800, help='socket timeout in seconds')
    args = p.parse_args(argv)
    args.base_url = args.base_url.rstrip('/')
    if args.concurrency > 256:
        p.error('at most 256 concurrent client threads')
    plan = {k: v for k, v in vars(args).items() if k != 'base_url'}
    if args.prompt_tokens:
        del plan['records']
    if not args.run:
        print(json.dumps({'plan': plan, 'sent': 0, 'next': 'Pass --run to measure.'}))
        return

    def tokenize(text):
        url = args.base_url.removesuffix('/v1') + '/tokenize'
        with urllib.request.urlopen(post(url, chat(args, text)), timeout=args.timeout) as response:
            return json.load(response)['count']

    prompts = [prompt(args, i, tokenize) for i in range(args.concurrency)]
    result = {'plan': plan, 'initial': burst(args, prompts)}
    if args.prompt_tokens and any(r['input_tokens'] != args.prompt_tokens for r in result['initial']['requests']):
        raise ValueError('actual prompt usage differs from tokenizer calibration')
    if args.followup:
        result['followup'] = burst(args, [s + '\nWhich fault should be investigated first?' for s in prompts])
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, threading.BrokenBarrierError) as e:
        sys.exit(f'Incomplete benchmark: {e}')
