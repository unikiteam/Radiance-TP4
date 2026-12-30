# NemoChonk Nano TP4 experiments

Generate isolated trials for the native BF16 trunk with MXFP4 experts and FP8 KV.
All trials retain the interactive profile's 48 slots, 262,144-token context,
1,024 running and waiting choices combined, 4,194,304 long-token budget and four short-request slots.
The generator does not start or change a service.

## Prepare offline

From the repository root, using a configured build with tools enabled, run

```sh
cmake --build build --target rad-draft-rank
out=$(mktemp -d)
python3 tools/tp4/nemo/corpus.py > "$out/corpus.txt"
build/bin/rad-draft-rank /models/nemochonk-nano-native.rad "$out/corpus.txt" > "$out/draft-vocab.txt"
python3 tools/tp4/nemo/profiles.py --out "$out" --experimental --vocab "$out/draft-vocab.txt"
python3 tools/tp4/nemo/profiles.py --out "$out" --experimental --check
python3 -m unittest discover -s tools/tp4/nemo
```

The ranking tool uses only the embedded tokenizer. The synthetic English and German
responses include JSON, tool calls, prose, code and some additional languages.
The sample is narrow. Most rows are unseen and filled by ascending token ID.
In-sample coverage is illustrative and cannot predict draft acceptance.
The ranking file must contain all 262,144 IDs exactly once. Mount it read-only
at `/draft-vocab.txt` for the `v` trials. The selected rows apply to the draft head.
The target still verifies over the full vocabulary. The coupled trials need
`spechub` and about 72 MiB per GPU for a 49,152-row BF16 shortlist, plus scratch.

Each output directory contains `serve.yaml` and `runtime.env`. Defaults come from
[the interactive profile](../../../configs/concurrency/nemo-interactive.yaml)
and [its environment](nemo-interactive.env). Use `--base PATH --env PATH` for
a deployment-specific baseline with different listener and model paths.
Use a fresh output directory to avoid mixing experiments from different builds.

| Trial | Change from MTP2 |
| --- | --- |
| m1, m2, m3, m4 | Fixed depth sweep. m2 is the unchanged control. |
| m4a | Adaptive verify window with up to four drafts, no shortlist |
| m2s | Suffix selector with up to four history rows |
| m2v, m4v | Coupled traversal over a 49,152-row shortlist at fixed depth |
| m4va | m4v with adaptive depth and load-aware decisions from two drafting requests |
| m2vs, m4vas | m2v or m4va with the suffix selector |
| m4va32, m4va64 | m4va with 32,768 and 65,536 shortlist rows |

`--experimental` adds the following MTP2 trials. Each row inherits the defaults unless a parent profile is named.

| Trial | Switch |
| --- | --- |
| m2-bf16-prefill | `RADIANCE_NEMO_BF16_PREFILL=1` |
| m2-shared-ar | `RADIANCE_NEMO_BF16_PREFILL=2` |
| m2-shared-ar-keys | `RADIANCE_NEMO_BF16_PREFILL=2` and `RADIANCE_NEMO_STREAM_KEYS=1` |
| m2-mtp-rows | `RADIANCE_NEMO_MTP_ROWS=1` |
| m2-balanced-rows | `RADIANCE_NEMO_BALANCED_ROWS=1` |
| m2-mixed-200 | `RADIANCE_NEMO_MIXED_MS=200` |
| m2-stream-keys | `RADIANCE_NEMO_STREAM_KEYS=1` |
| m2-mixed | m2-shared-ar-keys plus `RADIANCE_NEMO_MIXED_OVERLAP=1` |
| m2-busy | m2-mixed plus `RADIANCE_NEMO_MTP1_FROM=8` |
| m2-busy-turn | m2-busy plus `RADIANCE_NEMO_MIXED_TURN=1` |
| m2-keys-32k | m2-shared-ar-keys plus `RADIANCE_NEMO_STREAM_KEYS_32K=1` |
| m2-keys-wide | m2-shared-ar-keys plus `RADIANCE_NEMO_STREAM_KEYS_WIDE=1` |

For the shortlist plus suffix trial, use the generated `m2vs/serve.yaml` and
`m2-mixed/runtime.env` together with the read-only draft vocabulary. Coupled
verification can change generated text at a fixed seed.

## Compare draft settings

Start with m2, m4a, m4va and m4vas on an isolated server. Use the same
build, warm-up, model and prompt seeds across variants. Repeat with fresh
seeds to avoid measuring prefix hits. Measure both greedy and sampled decoding.
A high copying score alone says little about ordinary requests. The following
commands only print the plan unless you pass `--run`.

```sh
python3 tools/tp4/bench.py --model nemo-nano --prompt-tokens 8192 --concurrency 1 --max-tokens 512 --ignore-eos
python3 tools/tp4/bench.py --model nemo-nano --prompt-tokens 8192 --concurrency 8 --max-tokens 512 --ignore-eos --temperature 1
python3 tools/tp4/bench.py --model nemo-nano --prompt-tokens 8192 --concurrency 8 --max-tokens 512 --ignore-eos --temperature 1 --task copy
```

Also compare long inputs and higher concurrency before choosing a profile.
Check first-token latency, per-client decode, aggregate output, cache hits,
overlap and draft acceptance by position. Compare full-length streams separately
from natural stops. Check tool calls, structured output and representative
answers before enabling a candidate. Adaptive widths can change rounding even
at zero temperature.

## What each engine switch changes

Each switch defaults to off. Use the same candidate build for the control and each variant.
The interactive profile keeps 48 slots, a 4,194,304-token budget for long requests,
four short slots, exact TP4 transfers, FP8 attention KV and a 1,024-choice queue.
Every trial keeps these limits. A long request that lacks budget waits on its existing connection.

### Native BF16 prefill

In mode 1, each of Nano's 28 shortcut MoE blocks offers two
opportunities to overlap work. The shortcut projection and activation quantization can run
during the mixer reduction. The shared MLP can then run alongside the routed experts.
The two router gathers and all reductions stay in their original order on lane 0.
The model declares concurrent buffer lifetimes for the lane 1 work. Check free VRAM and
decode performance after the first prefill creates the second queue.

Mode 2 (`m2-shared-ar`) keeps the shortcut projection overlap. It runs the shared
expert beside routing, then overlaps the shared expert's 24 MiB all-reduce at
4,096 tokens with the two routed expert matrix multiplications. The router gathers,
shared reduction and latent reduction all run on lane 0 in that order. Each reduction
keeps its own rank order and rounding. A chunk requiring multiple routing passes uses
mode 1. The setting is process-wide. Set it consistently across all four ranks.

Both modes require the native 3,072-wide BF16 trunk with 768-wide latent projections,
MXFP4 experts and exact TP4. By default the overlap requires a pure text prefill of
at least 2,048 rows in multiples of 16. Internal checkpoint cuts, adapters, media,
steering and draft passes stay on the existing path. Mode 1 falls back during calibration, weight prefetch and DFlash.
Mode 2 rejects incompatible configurations at initialization, including file-tier
experts and protected experts on any rank, because all ranks must agree on reduction order.

### Serving short bursts

The three profiles below keep the MTP2 model, full target vocabulary and all memory
and admission limits. These switches default to off. The two scheduler switches
identify Nano by architecture, hidden width (3,072) and vocabulary size (262,144).
They apply to matching deployments regardless of TP size or weight precision.
The measured configuration uses TP4 and a native BF16 trunk.

- **m2-mixed** also uses mode 2 on mixed text batches that contain at least 2,048
  prompt tokens and fit a single routing pass. It leaves the decode rows in front
  and overlaps the shared reduction with expert computation on the complete batch.
- **m2-busy** keeps two proposals for small groups. When at least eight requests
  can actually draft, each issues one proposal. A change in the number of requests
  never truncates an existing verification. The threshold counts eligible sequences. Set it to zero to disable. The option only applies to the Nano
  fixed serial MTP2 setup without coupling, suffixes, n-grams or adaptive depth.
- **m2-busy-turn** counts a mixed step as the scheduled generation turn when every
  running decoder already has a token-producing row. It requires interleave 1,
  busy chunking off, ordinary single chunks and no mixed latency target. A skipped
  decoder, long history, spill, media or interrupted prefill retains normal scheduling.
  Test gaps between tokens as well as time to first token. Faster admissions can
  mean fewer output tokens for the earliest arrivals during a burst.

#### Measured on four R9700s

Each short burst used 16 independent 8,193-token prompts. The first comparison
matched the production control's inputs and 512-token generation length.
The repeat used fresh prompts and 768 output tokens. Rates count input through
the last first token and output while every stream was decoding. Both are in tokens/s.

| Profile | Prefill | Joint decode | Last first token | Longest pause |
| --- | ---: | ---: | ---: | ---: |
| `m2-shared-ar-keys` on b011369a | 9,797 | 879 | 13.38 s | 390 ms |
| `m2-mixed` | 10,292 | 845 | 12.74 s | 362 ms |
| `m2-busy` | 10,401 | 992 | 12.60 s | 362 ms |
| `m2-busy-turn` | 10,994 | 997 | 11.92 s | 373 ms |
| `m2-busy-turn` repeat | 10,932 | 1,024 | 11.99 s | 375 ms |

The matched burst finished in 19.91 s, down from 21.88 s. A single 252k prompt
measured 10,910 prefill and 144.3 decode, versus 10,942 and 146.9 for b011369a.
In a separate two-wave run of eight then sixteen 252k clients, joint decode
was 454 and 764 tokens/s. The [earlier long run](../../../docs/tp4/interactive-213.md#concurrent-long-histories)
predated b011369a and measured 468 and 729. Keep these profiles opt-in and test
the threshold on the intended mix of histories. The separate seventeenth
reservation waited and completed successfully on its original connection.

### Long-history scoring

The three sparse attention trials use the replicated index and shared FP8 mirror.
Their cutover is a **rounded table width** of 65,536 tokens. Measured speed will depend
on the cost of the new gathers, merges and copies.

| Trial | Eligible work | What changes |
| --- | --- | --- |
| m2-stream-keys | 1–3 sequences, up to 16 query rows, index width divisible by 64 | Each rank scores a contiguous quarter of the keys. Each sends up to 2,048 index and score pairs per row (16 KiB). The merge returns one-token host IDs for the usual KV resolver. |
| m2-mtp-rows | Pruned MTP history, at least eight proposal rows | Split proposals by sequence across TP4. Each rank uses the separate core and index table pitches. Gather selections before resolving the cache. |
| m2-balanced-rows | Exactly 8 or 24 sharded decode rows | Assign 2 or 6 rows per rank in place of padded groups of 4 or 8. Only the length vector needs padding. Compact it before KV lookup. |

Two separate crossover experiments keep the same merge and 16-row limit.
`m2-keys-32k` lowers the rounded-width threshold from 65,536 to 32,768.
`m2-keys-wide` extends the sequence limit from three to five. Both require
`RADIANCE_NEMO_STREAM_KEYS=1`. Recheck output on your workload before enabling
the wider path. Concurrent greedy streams can differ across runs.

The last two row-sharding options in the table depend on `RADIANCE_NEMO_DECODE_ROWS=1`. Combining them
also balances eight-row pruned MTP history. An eight-client MTP2 verify can occupy
24 rows, depending on actual draft depth. The quarter-key merge assumes that every
causal index entry has a corresponding host block. Eviction from the GPU ring leaves
that block intact. Do not apply this strategy to independently masked core and index
tables. The new merge has its own kernel name so an old plugin cannot silently treat
a streamed table as 16-token pages.

### Mixed requests

`RADIANCE_NEMO_MIXED_MS=200` sets a soft scheduler target for the
`mistrallarge5` architecture. It enables the existing feedback controller and extends
it to requests whose histories exceed the GPU ring. The controller starts with
1,024 prefill rows on a 4,096-token batch and adapts the aggregate allowance
while another sequence decodes. A lone prefill keeps the full batch.

Once a history spills, mixing prefill and decode would re-stage the decoder's
history. The scheduler keeps the steps separate, gives a held decoder a turn and
combines their measured execution times. An asynchronous prefill can return after
enqueue, so its CPU time alone would give a misleading signal. The target excludes
time spent between steps and is not a bound on client latency. Admission credits
and the queue limit are independent. Zero or an unset variable leaves the baseline
policy intact.

## Reusing Nano prompts

Generate these four alternatives independently of the draft trials. They use
MTP2, exact TP transfers, FP8 attention KV, a 4,096-token checkpoint interval,
and the shared BF16 prefill and streamed-key paths. The number of checkpoints
controls retention of recurrent state in pinned host memory. It does not set
the number of active sequences or change the long-request admission budget.

| Profile | Checkpoints | Pinned state | Resume | What it measures |
| --- | ---: | ---: | --- | --- |
| `prefix-control` | 48 | 1.37 GiB | exact | Existing chunk boundaries |
| `prefix-192` | 192 | 5.47 GiB | exact | Retaining more sessions |
| `prefix-shared` | 192 | 5.47 GiB | nearest | Shared system, tool and first-divergence boundaries |
| `prefix-tail` | 192 | 5.47 GiB | nearest | Also save eligible short prompt tails |

`RADIANCE_NEMO_TAIL_MIN=1024` enables an additional snapshot when at least
1,024 reusable tokens follow a boundary, including the first 4,096 tokens.
The stock longer-prompt rule stays in place. For an aligned short prompt, save
one 16-token block early if the threshold still holds. An identical request
needs at least one fresh token to compute logits. At exactly 1,024 tokens a
new turn can reuse the whole checkpoint, while an identical repeat cannot.
Editing text before the last snapshot can also cause a miss.

The switch defaults to zero. It applies to Nano with prefix caching, tail
snapshots, nearest resume, an enabled checkpoint store, a positive interval and a prefill span of one.
These profiles keep inside-chunk snapshots off for the accelerated prefill
path. An extra split can cost time on a cold prompt. Nearest resume changes
the partitioning of prefill, so even greedy generation may differ at close
logits. Use exact resume when requiring the cold run's chunk boundaries.

```sh
out=$(mktemp -d)
python3 tools/tp4/nemo/profiles.py --out "$out" --prefix
python3 tools/tp4/nemo/profiles.py --out "$out" --prefix --check
```

For each trial, launch a fresh private server with the corresponding YAML and
environment. The following example assumes the model is named `nemo-nano` on
loopback port 18001. Give each run its own result file.

```sh
python3 tools/tp4/nemo/prefix_bench.py --base-url http://127.0.0.1:18001 \
  --model nemo-nano --out "$out/prefix-control.json"
```

The benchmark uses synthetic data. It measures the first streamed delta
(including reasoning), the server's reported cached tokens and common token
IDs across turns. It checks forced tool calls and changed receipt values.
It also fills the cache with 64 independent prompts and returns to older and
recent sessions. It records counts, timings, checks and hashes without saving
the text. Run on a dedicated endpoint. Additional requests invalidate a run.

The profiles enable aggregate tracing with `X-Taibles-Prefix-Trace`. Use a
fresh random identifier per tool loop. The scheduler compares consecutive
text prefixes for up to 32 recent traces at 16-token precision. A trace expires
after 10 minutes without a new observation. The identifier
only groups measurements. It grants no cache hits or tenant separation.
Monitor `prefix_trace_common_tokens` and `prefix_trace_covered_tokens` in
`/stats` as differences over the same time window. Requests without that
header still use the cache.

### Four R9700s with 128 GiB of host RAM

We ran 117 synthetic requests per profile on a fresh server each time,
using low reasoning effort.
Times are medians to the first streamed delta, including reasoning. Tool
reuse is the share of overlapping input tokens actually served from cache
across two tool loops. It excludes unrelated turns.

| Profile | 8 repeats | 4 shared prompts | Tool reuse | 8 oldest returns |
| --- | ---: | ---: | ---: | ---: |
| `prefix-control` | 210 ms | 241 ms | 29.4% | 401 ms |
| `prefix-192` | 212 ms | 241 ms | 29.4% | 49 ms |
| `prefix-shared` | 213 ms | 38 ms | 89.3% | 51 ms |
| `prefix-tail` | 31 ms | 46 ms | 98.9% | 54 ms |

Rendered input hashes matched on 116 of 117 prompts. One follow-up
included an earlier model response that was ten tokens shorter in the
tail trial. All receipt checks passed.

The repeats span 1,024 to 4,095 tokens. The returning sessions follow 64
independent 4,201-token prompts. Their first 4,096 tokens fit in a single
checkpoint. Real conversations can occupy several. Full-store evictions
fell from 25 to zero with 192 checkpoints on this workload.
Cold short prompts took 213 ms on the control and 217 ms on
`prefix-tail`. The latter hit on 7/8 repeats and 5/8 prompts with
a changed receipt near the end. These measurements do not predict the
hit rate of an application with a different prompt layout.

## Verification before timing

1. Run the host tests and the full `sdsa_device_test` in a dedicated GPU window.
   The abbreviated `--bs1` run skips the four-way merge oracle. Run both resolver
   tests as well. A skipped device test leaves parity unverified.
2. Check greedy text, JSON schema, forced tools, reasoning and repeated prefixes.
   Verify retrieval after crossing the GPU ring and verify that the seventeenth
   full reservation waits and later finishes without a client retry.
3. Use a fresh server and matching seeds for each variant. First test one change at
   a time. Repeat the control at the end. Warm graph replay before timing and check
   the first decode after a large prefill. Keep operation profiling off for rate
   measurements because it inserts synchronization.

| Comparison | Inputs and clients | Main checks |
| --- | --- | --- |
| BF16 prefill | 8k, 65k and 252k × 1, then 8k × 8 | Uncached TTFT, input rate, subsequent decode, spare VRAM |
| Quarter-key merge | 252k × 1, 2, 3 and 4 | Greedy output, graph replay, time per decode step, fall back at 4 |
| History and balanced rows | 252k × 8 and 16, plus uneven arrivals | Aggregate decode during common overlap, slowest stream, draft acceptance |
| Mixed target | A 65k arrival during decode, then repeat above the ring capacity | Longest client-visible gap, joining TTFT, target misses, progress of waiting requests |
| Draft depth and shortlist | 8k × 1, 8 and 48, then 252k × 1 and 8 | Fixed and sampled generation, accepted tokens by position, full-vocabulary quality checks |

Use `--radiance-metrics` with the benchmark client to capture per-burst
counter differences on an isolated server. Prompt and output hashes help locate
changes between greedy runs. Check a common server-side decode window for long
streams. Peak client overlap alone cannot establish simultaneous GPU decode.
