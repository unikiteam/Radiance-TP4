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
| m4vas | m4va with the suffix selector |
| m4va32, m4va64 | m4va with 32,768 and 65,536 shortlist rows |

`--experimental` adds six individual MTP2 trials and a combined profile.

| Trial | Switch |
| --- | --- |
| m2-bf16-prefill | `RADIANCE_NEMO_BF16_PREFILL=1` |
| m2-shared-ar | `RADIANCE_NEMO_BF16_PREFILL=2` |
| m2-shared-ar-keys | `RADIANCE_NEMO_BF16_PREFILL=2` and `RADIANCE_NEMO_STREAM_KEYS=1` |
| m2-mtp-rows | `RADIANCE_NEMO_MTP_ROWS=1` |
| m2-balanced-rows | `RADIANCE_NEMO_BALANCED_ROWS=1` |
| m2-mixed-200 | `RADIANCE_NEMO_MIXED_MS=200` |
| m2-stream-keys | `RADIANCE_NEMO_STREAM_KEYS=1` |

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
MXFP4 experts, exact TP4 and a pure text prefill of at least 2,048 rows in multiples of 16.
Mixed batches, internal checkpoint cuts, adapters, media, steering and drafts use the
existing path. Mode 1 falls back during calibration, weight prefetch and DFlash.
Mode 2 rejects incompatible configurations at initialization, including file-tier
experts and protected experts on any rank, because all ranks must agree on reduction order.

### Long-history scoring

The three sparse attention trials use the replicated index and shared FP8 mirror.
Their cutover is a **rounded table width** of 65,536 tokens. Measured speed will depend
on the cost of the new gathers, merges and copies.

| Trial | Eligible work | What changes |
| --- | --- | --- |
| m2-stream-keys | 1–3 sequences, up to 16 query rows, index width divisible by 64 | Each rank scores a contiguous quarter of the keys. Each sends up to 2,048 index and score pairs per row (16 KiB). The merge returns one-token host IDs for the usual KV resolver. |
| m2-mtp-rows | Pruned MTP history, at least eight proposal rows | Split proposals by sequence across TP4. Each rank uses the separate core and index table pitches. Gather selections before resolving the cache. |
| m2-balanced-rows | Exactly 8 or 24 sharded decode rows | Assign 2 or 6 rows per rank in place of padded groups of 4 or 8. Only the length vector needs padding. Compact it before KV lookup. |

The last two options depend on `RADIANCE_NEMO_DECODE_ROWS=1`. Combining them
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
