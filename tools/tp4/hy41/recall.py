#!/usr/bin/env python3
"""Isolated Hy4.1 TP4 long-context probe. JSONL results on stdout, progress on stderr.
Use --followup for a different question about the same register. Change --seed
for a fresh run. --hold N extends output after the exact answer for overlap tests.
Only measures observed concurrent computation. Sending N prompts does not prove
they fit simultaneously. No HTTP requests without --run.
"""
import argparse
import json
import queue
import random
import re
import statistics
import sys
import threading
import time
import urllib.request

clock = time.monotonic
METRICS = re.compile(r'(?:radiance|vllm):(\w+)_total\{model_name="uniki-large",engine="0"(?:,dir="in")?\}\s+(\S+)')
COUNTERS = set(('prefill_tokens decode_tokens kv_stream_bytes kv_stream_misses num_preemptions '
                'linear_cached_tokens attn_cached_tokens prefix_checkpoint_tokens draft_tokens '
                'draft_accepted prefix_restore_cuts prefix_window_seed_failures '
                'client_disconnect http_admission_rejected stream_overflow').split())


def log(event, **kw):
    print(json.dumps(dict(event=event, **kw)), file=sys.stderr, flush=True)


class LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError('unexpected HTTP redirect')


def call(args, path, body=None, timeout=5):
    url = 'http://127.0.0.1:%d%s' % (args.port, path)
    req = urllib.request.Request(url, body, {'Content-Type': 'application/json'})
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly()).open(req, timeout=timeout)


def stats(args):
    with call(args, '/stats') as res:
        data = json.load(res)
    if data['model'] != 'uniki-large':
        raise ValueError('unexpected model')
    return data


def metrics(args):
    with call(args, '/metrics') as res:
        matches = [METRICS.fullmatch(line.decode().strip()) for line in res]
    values = {m[1]: int(float(m[2])) for m in matches if m and m[1] in COUNTERS}
    if not {'prefill_tokens', 'decode_tokens'} <= values.keys():
        raise ValueError('missing Radiance metrics')
    return values


def tier_counters(args):
    with call(args, '/sessions', timeout=15) as res:
        data = json.load(res)
    return {key: data.get(key, {}) for key in ('moved', 'stall')}


def answer_match(content, code, hold):
    """Report retrieval and first-line formatting separately for the copying load."""
    answer = content.strip()
    if not hold:
        return answer == code, answer == code
    return bool(re.match(re.escape(code) + r'(?![0-9])', answer)), answer.splitlines()[:1] == [code]


def chat(text):
    return {'model': 'uniki-large', 'messages': [{'role': 'user', 'content': text}],
            'chat_template_kwargs': {'enable_thinking': False}}


def count(args, text):
    with call(args, '/tokenize', json.dumps(chat(text)).encode(), timeout=60) as res:
        data = json.load(res)
    return data['count'] if 'count' in data else len(data['tokens'])


def prepare(args, client):
    rng = random.Random(f'{args.seed}/records/{client}')
    # Sample without replacement, including between rounds.
    codes = random.Random(f'{args.seed}/codes').sample(range(100000, 1000000), 2 * args.concurrency)
    codes = list(map(str, codes[2*client:2*client+2]))
    pos = (.37, .63, .05, .93, .2, .8, .45, .55)[client % 8]
    names = ['Juniper', 'Magnolia']
    header = (f'Shipping register {args.seed}/{client}. Locate the special authorization '
              'records among these unrelated parcels.\n')
    lines = []
    for _ in range(args.tokens // 10 + 16):
        lines.append('Parcel %d on route %s at depot %s has %d crates of %s.\n' %
                     (rng.randint(1,27000), rng.choice(['C7','J8','H2','A6','B3','Q3']),
                      rng.choice(['Oak','Ash','Ivy','Lime','Pine','Elm']), rng.randint(1,62),
                      rng.choice(['paper','copper','glass','sand','wheat','tea'])))
    def build(n, pad, turn):
        rows = lines[:n]
        for i, f in sorted(enumerate((pos, 1-pos)), key=lambda p: -p[1]):
            rows.insert(int(n*f), f'\nSPECIAL AUTHORIZATION: The six-digit code for project {names[i]} is {codes[i]}.\n\n')
        suffix = 'Respond only with the six digits. Do not explain.'
        if args.hold:
            suffix = ('On the first line write only the six digits. Then on subsequent lines '
                      'copy the parcel records in order, one per line until you run out of space.')
        return (header + ''.join(rows) + ' x'*pad +
                f'\nWhat is the six-digit authorization code for project {names[turn]}? ' + suffix)

    n = max(1, (args.tokens - 160)//24)
    pad = 0
    for _ in range(10):
        first = build(n, pad, 0)
        length = count(args, first)
        delta = args.tokens - length
        if not delta:
            break
        if 0 <= pad + delta <= 128:
            pad += delta
        else:
            n = max(1, min(len(lines), int(n * (args.tokens - 32) / length)))
            pad = 0
    else:
        raise ValueError('cannot calibrate prompt length')
    items = {}
    for turn in args.turns:
        text = build(n, pad, turn)
        actual = count(args, text) if turn else length
        if abs(actual - args.tokens) > 8 or actual + (args.hold or 64) > 262144:
            raise ValueError('prompt exceeds target')
        payload = dict(chat(text), temperature=0, max_tokens=args.hold or 64, stream=True,
                       stream_options={'include_usage': True})
        if args.hold:
            payload['ignore_eos'] = True
        items[turn] = (codes[turn], pos if not turn else round(1-pos, 2), actual, json.dumps(payload).encode())
    log('prepared', client=client, records=n, prompt_tokens=length)
    return items


def stream(args, item):
    code, position, actual, payload = item
    start = clock()
    content, thought, finish, usage, done = '', '', None, {}, False
    first = last = None
    gap = 0
    with call(args, '/v1/chat/completions', payload, args.timeout) as res:
        for line in res:
            if not line.startswith(b'data:'):
                continue
            if line[5:].strip() == b'[DONE]':
                done = True
                break
            event = json.loads(line[5:])
            if 'error' in event:
                raise ValueError('server SSE error')
            usage = event.get('usage') or usage
            for choice in event.get('choices') or []:
                d = choice.get('delta') or {}
                thought += d.get('reasoning_content') or d.get('reasoning') or ''
                if d.get('content'):
                    now = clock()
                    first = first or now
                    gap = max(gap, now - (last or now))
                    last = now
                    content += d['content']
                finish = choice.get('finish_reason') or finish
    end = clock()
    if not (first and done and usage):
        raise ValueError('incomplete stream, missing usage or empty answer')
    out = usage['completion_tokens']
    correct, formatted = answer_match(content, code, args.hold)
    complete = (finish == 'length' and out == args.hold) if args.hold else finish == 'stop'
    reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens', 0)
    return dict(formatted=formatted, expected=code, observed=content[:75], ok=correct and complete and not (thought or reasoning) and usage['prompt_tokens'] == actual,
                correct=correct, record_fraction=position, finish=finish, thinking_chars=len(thought),
                reasoning_tokens=reasoning, prompt_tokens=usage['prompt_tokens'], target_tokens=actual,
                cached_tokens=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
                output_tokens=out, ttft_s=first-start, duration_s=end-start, max_stream_gap_s=gap,
                decode_tps=(out-1)/(end-first) if out > 1 and end > first else None,
                start=start, first=first, end=end)


def summarize(rows):
    if not rows or any('error' in r for r in rows):
        return {}
    first = max(r['first'] for r in rows)
    start = min(r['start'] for r in rows)
    end = max(r['end'] for r in rows)
    overlap = max(0, min(r['end'] for r in rows)-first)
    cached = [r['cached_tokens'] for r in rows]
    total = sum(r['prompt_tokens'] for r in rows)
    output = sum(r['output_tokens'] for r in rows)
    return dict(input_tokens=total, output_tokens=output, cached_tokens=sum(cached) if None not in cached else None,
                wall_s=end-start, last_first_s=first-start, all_streams_overlap_s=overlap,
                median_ttft_s=statistics.median(r['ttft_s'] for r in rows),
                effective_input_tps=total/(first-start), end_to_end_output_tps=output/(end-start))


def burst(args, items, turn):
    n = args.concurrency
    initial = stats(args)
    for attempt in range(80):
        if not any(initial[k] for k in ('running', 'waiting', 'in_flight')) and not initial['requests']:
            break
        time.sleep(.25)
        idle = stats(args)
        if idle['total_requests'] != initial['total_requests']:
            raise RuntimeError('mixed traffic during drain')
        initial = idle
    else:
        raise RuntimeError('private endpoint busy')
    tier_before = tier_counters(args)
    before = metrics(args)
    log('starting', turn=turn, kv_max=initial['kv_tokens_max'], slots=initial['max_num_seqs'])
    done = queue.Queue()
    barrier = threading.Barrier(n+1, timeout=15)

    def send(i):
        try:
            barrier.wait()
            row = stream(args, items[i][turn])
        except Exception as exc:
            row = dict(ok=False, error=str(exc)[:180])
        done.put(dict(client=i, **row))

    for i in range(n):
        threading.Thread(target=send, args=(i,), daemon=True).start()
    barrier.wait()
    start = progress = clock()
    report = start
    previous = None
    peaks = {}
    rows = []
    samples = errors = overlap_tokens = seconds = min_output = 0
    window = None
    while len(rows) < n:
        now = clock()
        if now-start > args.timeout or now-progress > args.stall:
            raise TimeoutError(f'no forward progress or deadline reached, {len(rows)}/{n} finished, peak {peaks}')
        try:
            s = stats(args)
        except (OSError, ValueError) as exc:
            errors += 1
            if errors in (1, 5):
                log('stats_error', detail=str(exc)[:100])
        else:
            samples += 1
            if initial['started_at'] != s['started_at']:
                raise RuntimeError('engine restarted')
            # Scheduler::admit increments total_requests on *every* admission,
            # including the readmission of a preempted prompt.
            requeued = s['preemptions'] - initial['preemptions']
            if s['total_requests'] - initial['total_requests'] > n + requeued or len(s['requests']) > n:
                raise RuntimeError('mixed traffic')
            active = [r for r in s['requests'] if r['state'] in ('prefill', 'decode') and r['computed'] > 0]
            decoding = [r for r in active if r['state'] == 'decode' and r['computed'] >= r['prompt']]
            signature = sorted((r['id'], r['computed'], r['output']) for r in active)
            if signature != previous:
                progress = now
                previous = signature
            live = dict(running=s['running'], waiting=s['waiting'], computed_clients=len(active),
                        decoding_clients=len(decoding), computed_tokens=sum(r['computed'] for r in active),
                        kv_used=s['kv_tokens_used'], kv_uncached=s['kv_tokens_used']-s['kv_tokens_cached'],
                        active_request_kv=sum(r['kv_tokens'] for r in active))
            for k, v in live.items():
                peaks[k] = max(peaks.get(k, 0), v)
            if len(decoding) == n:
                outputs = {r['id']:r['output'] for r in decoding}
                if window and window[1].keys() == outputs.keys():
                    delta = [v-window[1][k] for k,v in outputs.items()]
                    if min(delta) > 0:
                        overlap_tokens += sum(delta)
                        min_output += min(delta)
                        seconds += now-window[0]
                        window = (now, outputs)
                else:
                    window = (now, outputs)
            else:
                window = None
            if now >= report:
                log('progress', turn=turn, elapsed_s=round(now-start, 1), finished=len(rows), **live)
                report = now + 15
        try:
            row = done.get(timeout=args.poll)
        except queue.Empty:
            continue
        rows.append(row)
        progress = clock()
        log('client_complete', client=row['client'], ok=row['ok'], ttft_s=row.get('ttft_s'), error=row.get('error'))
    # Give engine request/accounting snapshots a chance to settle.
    for _ in range(10):
        time.sleep(.15)
        final = stats(args)
        if not final['requests'] and not final['in_flight'] and final['total_requests']-initial['total_requests'] >= n:
            break
    after = metrics(args)
    tier_after = tier_counters(args)
    tier_delta = {k: v - tier_before[m].get(k, 0)
                  for m in tier_after for k, v in tier_after[m].items()}
    diff = {k: v-before.get(k, 0) for k,v in after.items()}
    for key in ('kv_stream_bytes', 'kv_stream_misses'):
        diff.setdefault(key, None)
    if before.keys()-after.keys() or any(v is not None and v<0 for v in diff.values()) or initial['started_at'] != final['started_at']:
        raise RuntimeError('engine counters reset')
    admitted = final['total_requests']-initial['total_requests']
    preemptions = final['preemptions']-initial['preemptions']
    ok = admitted == n + preemptions and all(r['ok'] for r in rows)
    if args.require_overlap:
        ok = ok and not preemptions and seconds > 0 and min_output > 0
    summary = summarize(rows)
    for r in rows:
        for key in ('start', 'first', 'end'):
            r.pop(key, None)
    result = dict(phase='followup' if turn else 'initial', ok=ok, seed=args.seed, clients=n, hold=args.hold,
                  kv_max=initial['kv_tokens_max'], slots=initial['max_num_seqs'], admitted=admitted, tiers=tier_delta,
                  preemptions=preemptions, peak=peaks, samples=samples, sample_errors=errors,
                  all_decode_s=seconds, all_decode_tokens=overlap_tokens, min_common_advance=min_output,
                  all_decode_tps=overlap_tokens/seconds if seconds else None, engine=diff,
                  summary=summary, rows=sorted(rows, key=lambda r:r['client']))
    print(json.dumps(result), flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--require-overlap', action='store_true',
                        help='fail unless all requests advance together with no preemption')
    parser.add_argument('--port', type=int, default=11437)
    parser.add_argument('--tokens', '--prompt-tokens', type=int, default=252000)
    parser.add_argument('-c', '--concurrency', type=int, default=3)
    parser.add_argument('--seed', type=int, default=92173)
    parser.add_argument('--hold', type=int, default=0, help='fixed-length decode, first line must be correct')
    parser.add_argument('--timeout', type=float, default=3600, help='total deadline per burst in seconds')
    parser.add_argument('--stall', type=float, default=120, help='max seconds without progress')
    parser.add_argument('--poll', type=float, default=.25)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--followup', action='store_true')
    group.add_argument('--followup-only', action='store_true')
    args = parser.parse_args()
    args.turns = [1] if args.followup_only else [0,1] if args.followup else [0]
    if not (1 <= args.port <= 65535 and 1 <= args.concurrency <= 128 and
            512 <= args.tokens <= 262144 - (args.hold or 64) and
            (args.hold == 0 or args.hold >= 16) and min(args.timeout, args.stall, args.poll)>0):
        parser.error('invalid port, concurrency, length or time limits')
    log('plan', **vars(args))
    if not args.run:
        return 0
    if args.require_overlap and not args.hold:
        parser.error('--require-overlap needs an extended --hold generation')
    state = stats(args)
    if state['running'] or state['waiting'] or state['in_flight']:
        raise RuntimeError('private endpoint busy')
    items = [prepare(args, i) for i in range(args.concurrency)]
    for turn in args.turns:
        if not burst(args, items, turn):
            return 1
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        log('aborted', error=str(exc)[:500])
        sys.exit(2)
