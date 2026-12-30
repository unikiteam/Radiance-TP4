#!/usr/bin/env python3
"""Measure an explicit burst of synthetic OpenAI chat streams. Dry run by default."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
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
    first = last = gap = usage = None
    content = hashlib.sha256()
    reasoning = hashlib.sha256()
    for data in events(lines):
        if data == b'[DONE]':
            break
        chunk = json.loads(data)
        if 'error' in chunk:
            raise ValueError('server reported a streaming error')
        usage = chunk.get('usage') or usage
        for choice in chunk.get('choices') or []:
            delta = choice.get('delta') or {}
            answer = delta.get('content') or ''
            thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
            if answer or thought:
                now = clock()
                if first is None:
                    first = now
                else:
                    gap = max(gap or 0, now - last)
                last = now
                content.update(answer.encode())
                reasoning.update(thought.encode())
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
                max_stream_gap_s=gap, content_sha256=content.hexdigest(),
                reasoning_sha256=reasoning.hexdigest(),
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
    # Nearest-rank p95 also works for a single client.
    p95 = sorted(r['ttft_s'] for r in rows)[math.ceil(.95 * len(rows)) - 1]
    return dict(input_tokens=inputs, output_tokens=outputs, p95_ttft_s=p95,
                cached_tokens=sum(cached) if None not in cached else None,
                wall_s=wall, last_first_s=first, median_ttft_s=statistics.median(r['ttft_s'] for r in rows),
                effective_input_tps=inputs/first if first > 0 else None,
                end_to_end_output_tps=outputs/wall if wall > 0 else None,
                median_client_decode_tps=statistics.median(rates) if rates else None,
                max_stream_gap_s=max((r['max_stream_gap_s'] for r in rows
                                      if r['max_stream_gap_s'] is not None), default=None),
                peak_overlapping_streams=peak)


def records(seed, index, count):
    # A stable leading identifier prevents sharing the synthetic body across clients.
    for i in range(count):
        digest = hashlib.sha256(f'{seed}/{index}/{i}'.encode()).digest()
        yield (f'{digest[:6].hex()} pump {i} flow {digest[6]} L/min '
               f'pressure {digest[7]} kPa temperature {digest[8]} C\n')


def prompt(args, index, tokenize):
    suffix = '\nWrite a detailed engineering assessment of these records, including anomalies.'
    if getattr(args, 'task', 'analysis') == 'copy':
        suffix = ('\nCopy the records above verbatim, one per line in the original order. '
                  'Return only the records, without commentary.')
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


# The Radiance exporter uses model, engine and optional position/direction labels.
# Take differences around a single isolated burst. Never use process-lifetime ratios.
COUNTERS = {
    'prefill_tokens', 'decode_tokens', 'engine_steps_decode', 'engine_step_seconds_decode',
    'engine_steps_mixed', 'engine_steps_prefill', 'draft_tokens', 'draft_accepted',
    'draft_position_accepted', 'draft_position_reached', 'suffix_rows', 'suffix_accepted',
    'mixed_step_target_steps', 'mixed_step_target_misses', 'attn_cached_tokens',
    'kv_stream_misses', 'kv_stream_bytes', 'draft_gated_steps',
    'prefix_checkpoint_tokens', 'linear_cached_tokens', 'prefix_window_seed_failures',
    'prefix_restore_cuts', 'draft_window_stale_ckpt',
    'prefix_cache_evictions', 'prefix_cache_ckpt_evictions', 'linear_checkpoints_written',
    'http_admission_rejected', 'client_disconnect', 'stream_overflow',
}


def snapshot(args):
    request = urllib.request.Request(args.base_url.removesuffix('/v1') + '/metrics')
    if os.getenv('TP4_BENCH_API_KEY'):
        request.add_unredirected_header('Authorization', 'Bearer ' + os.environ['TP4_BENCH_API_KEY'])
    labels = r'\{model_name=' + re.escape(json.dumps(args.model, ensure_ascii=False))
    pattern = re.compile(r'(radiance:\w+|vllm:num_preemptions)_total' + labels +
                         r',engine="0"(?:,position="(\d+)"|,dir="in")?\}\s+(\S+)')
    values = {}
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        for line in response:
            m = pattern.fullmatch(line.decode().strip())
            if not m:
                continue
            key, pos, value = m.groups()
            key = key.split(':')[1]
            if key in COUNTERS or key == 'num_preemptions':
                values[key if pos is None else f'{key}.{pos}'] = float(value)
    if not {'decode_tokens', 'prefill_tokens'} <= values.keys():
        raise ValueError('missing Radiance metrics for the selected model')
    return values


def counters(before, after):
    diff = {key: value - before.get(key, 0) for key, value in after.items()}
    if before.keys() - after.keys() or any(v < 0 for v in diff.values()):
        raise ValueError('Radiance counters reset during benchmark')
    if diff.get('draft_tokens'):
        diff['draft_acceptance'] = diff['draft_accepted'] / diff['draft_tokens']
    if diff.get('kv_stream_misses') and 'kv_stream_bytes' in diff:
        diff['bytes_per_stream_miss'] = diff['kv_stream_bytes'] / diff['kv_stream_misses']
    for name in after:
        if name.startswith('draft_position_reached.') and diff[name]:
            pos = name.split('.')[1]
            diff['acceptance.' + pos] = diff['draft_position_accepted.' + pos] / diff[name]
    return diff


def burst(args, prompts):
    requests = []
    for text in prompts:
        body = dict(chat(args, text), temperature=args.temperature, stream=True, max_tokens=args.max_tokens,
                    stream_options={'include_usage': True})
        if args.temperature > 0:
            # One stable, independent RNG seed per input, regardless of thread order.
            body['seed'] = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) & 0x7fffffff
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

    before = snapshot(args) if args.radiance_metrics else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        rows = list(pool.map(send, requests))
    summary = summarize(rows)
    if before is not None:
        summary['engine'] = counters(before, snapshot(args))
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
    p.add_argument('--radiance-metrics', action='store_true',
                   help='take per-burst /metrics deltas on an isolated Radiance instance')
    p.add_argument('--temperature', type=float, default=0,
                   help='positive values exercise sampled drafting with a fixed seed per input')
    p.add_argument('--task', choices=['analysis', 'copy'], default='analysis',
                   help='copy exercises repeated suffixes and prompt lookup')
    size = p.add_mutually_exclusive_group()
    size.add_argument('--records', type=positive, default=8)
    size.add_argument('--prompt-tokens', type=positive, help='calibrate with Radiance /tokenize')
    p.add_argument('--max-tokens', type=positive, default=64)
    p.add_argument('--ignore-eos', action='store_true', help='require fixed output length on Radiance')
    p.add_argument('--followup', action='store_true', help='append a question and repeat the burst')
    p.add_argument('--timeout', type=positive, default=1800, help='socket timeout in seconds')
    args = p.parse_args(argv)
    args.base_url = args.base_url.rstrip('/')
    if not 0 <= args.temperature <= 2:
        p.error('temperature must be between 0 and 2')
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
