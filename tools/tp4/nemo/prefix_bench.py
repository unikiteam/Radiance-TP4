#!/usr/bin/env python3
"""Measure a private, idle Nano trial. Synthetic inputs only, no prompt or response logs."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import statistics
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def pack(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def trace(key):
    return str(uuid.UUID(hex=digest(key)[:32], version=4))


def overlap(a, b):
    return next((i for i, t in enumerate(zip(a, b)) if t[0] != t[1]), min(len(a), len(b)))


def tally(rows):
    possible = sum(r['common'] for r in rows)
    covered = sum(min(r['common'], r['cached']) for r in rows)
    waits = [r['ttft_s'] for r in rows]
    return dict(n=len(rows), prompt=sum(r['prompt'] for r in rows),
                cached=sum(r['cached'] for r in rows), hits=sum(r['cached'] > 0 for r in rows),
                at_least_4096=sum(r['cached'] >= 4096 for r in rows),
                common=possible, covered=covered, reuse=covered/possible if possible else None,
                ttft_sum_s=sum(waits), ttft_median_s=statistics.median(waits),
                ttft_mean_s=statistics.mean(waits), ttft_max_s=max(waits),
                markers=sum(r.get('marker') is not None for r in rows),
                errors=sum(r.get('marker') is False for r in rows))


def read_stream(lines, start):
    first = answer = usage = finish = None
    content, reasoning, calls = [], [], {}
    for line in lines:
        if not line.startswith(b'data:'):
            continue
        data = line[5:].strip()
        if data == b'[DONE]':
            break
        event = json.loads(data)
        require('error' not in event, 'stream error')
        usage = event.get('usage') or usage
        for choice in event.get('choices') or []:
            delta = choice.get('delta') or {}
            finish = choice.get('finish_reason') or finish
            text = delta.get('content') or ''
            thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
            tools = delta.get('tool_calls') or []
            if text or thought or tools:
                now = time.monotonic() - start
                if first is None:
                    first = now
                if answer is None and (text or tools):
                    answer = now
                content.append(text)
                reasoning.append(thought)
            for part in tools:
                call = calls.setdefault(part.get('index', 0), dict(id='', type='function',
                    function=dict(name='', arguments='')))
                call['id'] += part.get('id') or ''
                for field in ('name', 'arguments'):
                    call['function'][field] += (part.get('function') or {}).get(field) or ''
    else:
        raise RuntimeError('stream ended before DONE')
    require(first is not None and usage and finish in ('stop', 'length', 'tool_calls'),
            'incomplete stream or usage')
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    require(isinstance(cached, int) and 0 <= cached <= usage['prompt_tokens'], 'bad cache accounting')
    row = dict(prompt=usage['prompt_tokens'], cached=cached, output=usage['completion_tokens'],
               ttft_s=first, first_answer_s=answer, wall_s=time.monotonic()-start, finish=finish)
    msg = dict(role='assistant', content=''.join(content))
    if any(reasoning):
        msg['reasoning_content'] = ''.join(reasoning)
    if calls:
        msg['tool_calls'] = [calls[i] for i in sorted(calls)]
    return row, msg


class Trial:
    def __init__(self, args):
        u = urlsplit(args.base_url)
        require(u.scheme == "http" and u.hostname in ('127.0.0.1', '::1') and
                u.port and u.port >= 10000 and not u.username and not u.password and
                u.path in ('', '/', '/v1', '/v1/') and not u.query and not u.fragment,
                'requires an isolated loopback test port >=10000')
        self.url = u
        self.args = args
        self.previous = {}
        self.bos = 0
        self.start = time.monotonic()
        self.report = dict(model=args.model, seed=args.seed, jobs=args.jobs, status='running',
                           rows=[], cases={}, sections={})
        self.rows = self.report['rows']
        self.initial = self.snapshot()
        self.last = self.initial
        self.report['initial'] = self.initial

    def request(self, path, body=None, group=None):
        con = http.client.HTTPConnection(self.url.hostname, self.url.port, timeout=50)
        headers = {'Content-Type': 'application/json'}
        if group is not None:
            headers['X-Taibles-Prefix-Trace'] = trace(self.args.seed + '/' + group)
        try:
            wire = pack(body) if body is not None else None
            start = time.monotonic()
            con.request('GET' if wire is None else 'POST', path, wire, headers)
            with con.getresponse() as r:
                require(r.status == 200, f'{path} HTTP {r.status}')
                if group is not None:
                    return read_stream(r, start)
                return json.load(r)
        finally:
            con.close()

    def snapshot(self):
        for _ in range(25):
            s = self.request('/stats')
            require(s['model'] == self.args.model, 'model mismatch')
            if not any(s.get(k) for k in ('running', 'waiting', 'in_flight', 'preempted')):
                if not hasattr(self, 'initial') or s['total_requests'] >= self.initial['total_requests'] + len(self.rows):
                    break
            time.sleep(.045)
        else:
            raise RuntimeError('busy server or incomplete counters')
        fields = ('total_requests', 'preemptions', 'attn_cached_tokens', 'prefix_checkpoint_tokens',
                  'linear_cached_tokens', 'hit_cut_tokens', 'checkpoints_written', 'ckpt_refused',
                  'prefix_evictions', 'kv_tokens_max', 'max_num_seqs')
        totals = {k:v for k,v in s.items() if k.startswith('prefix_trace_') or k in fields}
        for key in ('ckpt_evictions', 'hit_cuts'):
            totals.update({key+'_'+k:v for k,v in s.get(key, {}).items()})
        return totals

    def save(self):
        self.report['elapsed_s'] = round(time.monotonic()-self.start, 3)
        self.report['cases'] = {name:tally([r for r in self.rows if r['case']==name])
                                for name in dict.fromkeys(r['case'] for r in self.rows)}
        path = self.args.out
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix+'.tmp')
        tmp.write_text(json.dumps(self.report, indent=2)+'\n')
        tmp.replace(path)

    def close_section(self, name, begin):
        end = self.snapshot()
        delta = {k:v-self.last.get(k, 0) for k,v in end.items() if k not in ('kv_tokens_max','max_num_seqs')}
        part = self.rows[begin:]
        self.report['sections'][name] = dict(metrics=delta, summary=tally(part))
        self.last = end
        self.save()
        require(delta['total_requests'] == len(part), 'foreign traffic or request counter reset')
        require(not delta.get('preemptions'), 'preemption detected')
        for label in dict.fromkeys(r['case'] for r in part):
            t = self.report['cases'][label]
            print(f"{label} n={t['n']} hits={t['hits']} 4k_hits={t['at_least_4096']} cached={t['cached']} matched={t['covered']}/{t['common']} "
                  f"TTFT median={1000*t['ttft_median_s']:.1f}ms sum={t['ttft_sum_s']:.3f}s "
                  f"errors={t['errors']}", flush=True)

    def chat(self, messages, **opts):
        return dict(model=self.args.model, messages=messages, reasoning_effort='low', **opts)

    def tokens(self, body):
        # /tokenize applies chat templates but does not parse a forced tool_choice.
        # Have the same parser as /chat/completions render that controlled input.
        if body.get('tool_choice'):
            rendered = self.request('/apply-template', body)['prompt']
            payload = dict(model=self.args.model, content=rendered, parse_special=True, add_special=False)
        else:
            payload = dict(body, add_special_tokens=False)
        result = self.request('/tokenize', payload)
        require(len(result['tokens']) == result['count'], 'tokenizer count disagrees with IDs')
        return result['tokens']

    def calibrated(self, group, length, marker):
        key = digest(self.args.seed+'/'+group)
        intro = key[:18] + ' Inspection record.\n'
        filler = 'The sample passed inspection without a change.\n'
        tail = f'\nFinal numeric receipt {marker}. Output only this six-digit receipt.'
        n, pad = max(1, length//9), 0
        for _ in range(12):
            text = intro + filler*n + ' x'*pad + tail
            body = self.chat([dict(role='user', content=text)])
            ids = self.tokens(body)
            measured = len(ids) + self.bos
            diff = length - measured
            if diff == 0:
                return body, ids
            if 0 <= pad+diff <= 96:
                pad += diff
            else:
                n = max(1, round(n*(length-40)/(measured-pad)))
                pad = 0
        raise RuntimeError('could not calibrate prompt length')

    def send(self, group, label, body, ids=None, limit=4, marker=None, target=None):
        if ids is None:
            ids = self.tokens(body)
        wire = dict(body, stream=True, temperature=0, max_tokens=limit,
                    stream_options={'include_usage': True})
        row, msg = self.request('/v1/chat/completions', wire, group)
        if label == 'warmup':
            self.bos = row['prompt']-len(ids)
            require(self.bos in (0,1), 'chat tokenizer disagreement')
            self.report['bos_correction'] = self.bos
        diff = row['prompt'] - len(ids)
        require(diff in (0,1), 'tool rendering changed tokenization')
        actual = ([-1] if diff else []) + ids
        previous = self.previous.get(group, [])
        common = overlap(actual, previous)
        self.previous[group] = actual
        if target is not None:
            require(row['prompt'] == target, 'calibrated length mismatch')
        row.update(case=label, common=common, pair=bool(previous),
                   input_sha256=hashlib.sha256(pack(actual)).hexdigest())
        if marker is not None:
            row['marker'] = marker in msg['content'] and row['finish'] == 'stop'
        self.rows.append(row)
        return msg

    def tails(self):
        begin = len(self.rows)
        for i, target in enumerate((1024, 1153, 1535, 2048, 2179, 3072, 3967, 4095)):
            g = 'tail-'+str(i)
            pin = str(410110+i)
            body, ids = self.calibrated(g, target, pin)
            for label in ('tail_cold', 'tail_repeat'):
                self.send(g, label, body, ids, target=target)
            alt = self.chat([dict(role='user', content=body['messages'][0]['content'].replace(pin, '559887'))])
            self.send(g, 'tail_edit', alt)
        self.close_section('tails', begin)

    def tools(self):
        begin = len(self.rows)
        schema = dict(type='object', properties={'ref':dict(type='string', enum=['DEMO'])},
                      required=['ref'], additionalProperties=False)
        fn = dict(name='lookup_receipt', description='Return a receipt for the DEMO inspection record.',
                  parameters=schema, strict=True)
        tools = [dict(type='function',function=fn)]
        named = dict(type='function',function={'name':fn['name']})
        for i in range(2):
            group = 'agent-'+str(i)
            pre = digest(self.args.seed+'/'+group)[:16]+' Inspection desk.\n'
            pre += 'Check the review date and report only the requested value.\n'*(173+i*61)
            pre += ('If the user provides a receipt, answer with only its digits. If asked to look up '
                    'a receipt, call lookup_receipt once, then answer only with the digits in the tool result.')
            system = dict(role='system', content=pre)
            for j, branch in enumerate(('Alpha','Bravo','Charlie')):
                marker = str(531100+10*i+j)
                question = dict(role='user',content=f'{branch}. I provide receipt {marker}. Return its digits only. No tool needed.')
                body = self.chat([system, question], tools=tools)
                self.send(group, 'head_cold' if j==0 else 'head_fork', body, limit=12)
            question = dict(role='user', content='Call lookup_receipt once with ref DEMO. Return only the six-digit receipt from its result.')
            body = self.chat([system, question], tools=tools, tool_choice=named, parallel_tool_calls=False)
            assistant = self.send(group, 'agent_forced', body, limit=320)
            calls = assistant.get('tool_calls') or []
            require(len(calls)==1 and calls[0]['id'] and calls[0]['function']['name']==fn['name'] and
                    json.loads(calls[0]['function']['arguments'])=={'ref':'DEMO'}, 'forced tool failed')
            self.rows[-1]['forced_tool_ok'] = True
            stable = 'Current revision is approved and archived.\n'*(179+i*27)
            for j in range(3):
                pin = str(672000+100*i+j*11)
                tool = dict(role='tool',tool_call_id=calls[0]['id'],
                            content=stable+f'Final six-digit receipt: {pin}')
                history = [system, question, assistant, tool]
                answer = self.send(group, 'agent_result' if j==0 else 'agent_edit', self.chat(history, tools=tools),
                                   limit=256, marker=pin)
            require(not answer.get('tool_calls'), 'unexpected additional tool request')
            confirm = dict(role='user',content='Repeat just the six-digit receipt from the previous result.')
            self.send(group, 'agent_append', self.chat(history+[answer,confirm], tools=tools), limit=256, marker=pin)
        self.close_section('tools', begin)

    def churn(self):
        begin = len(self.rows)
        prompts = []
        for i in range(64):
            g = 'churn-'+str(i)
            body, ids = self.calibrated(g, 4201, str(810000+i))
            prompts.append((g,body,ids))
        def run(item):
            i, label = item
            g, body, ids = prompts[i]
            self.send(g, label, body, ids, target=4201)
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.args.jobs) as pool:
            for a in range(0, 64, self.args.jobs):
                list(pool.map(run, [(i,'fill') for i in range(a,min(64,a+self.args.jobs))]))
        self.close_section('fill', begin)
        begin = len(self.rows)
        for i in range(8):
            run((i,'oldest'))
        for i in range(60,64):
            run((i,'recent'))
        self.close_section('returns', begin)

    def run(self):
        try:
            probe = self.chat([dict(role='user',content='The verification code is 648294. Output that code only.')])
            self.send('warmup', 'warmup', probe, limit=320, marker='648294')
            self.close_section('warmup', 0)
            self.tails()
            self.tools()
            self.churn()
            self.report['status'] = 'ok' if not any(r.get('marker') is False for r in self.rows) else 'marker_failed'
        except Exception as exc:
            self.report.update(status='failed', error=str(exc) if type(exc) is RuntimeError else type(exc).__name__)
            raise
        finally:
            self.save()
            print('Saved', self.args.out, self.report['status'], self.report['elapsed_s'], flush=True)
        return self.report['status']=='ok'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url',default='http://127.0.0.1:18001')
    parser.add_argument('--model',default='nemo-nano')
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--seed',default='nano-prefix-v1')
    parser.add_argument('--jobs',default=8,type=int,choices=(1,2,4,8))
    args = parser.parse_args()
    try:
        raise SystemExit(0 if Trial(args).run() else 1)
    except Exception as exc:
        raise SystemExit(str(exc) if type(exc) is RuntimeError else type(exc).__name__)
