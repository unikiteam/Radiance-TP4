# Hy4.1 Flash on four R9700s

## Mixed workload on four 32 GiB R9700s

The [server settings](validated/serve.yaml) and [environment](validated/runtime.env)
are a matched pair for [Pearcenator's 4.66 bpw v1 checkpoint](https://huggingface.co/Pearcenator/HY4.1-Flash-IQR-4.66bpw-Radiance/tree/c56db2bc359c96a4520b0bbb215a8dc78570110b) on a 256 GiB RAM host.
The sample binds to loopback. Inside a container set the listening address to
`0.0.0.0` and publish only the intended interface and port. Mount the model
and chat template at the configured paths. The endpoint name and effort
mapping follow this deployment. The resolver, architecture and runtime must
come from the same build. Pass the environment file to Docker with
`--env-file`. If you run the binary directly, preserve the semicolon inside
`RADIANCE_TUNE` by reading each assignment as a single string.

```sh
profile=tools/tp4/hy41/validated
while IFS= read -r setting; do export "$setting"; done < "$profile/runtime.env"
build/bin/radiance --config "$profile/serve.yaml" --check
```

The profile uses 32 active slots, a 262,144-token context and a shared
4,456,448-token pool. The server allows 1,024 running and waiting choices
in total. A 4,194,304-token budget for long requests leaves 262,144 tokens
of headroom. Four slots are reserved for short traffic.
Long work is charged at the current prompt plus requested generation,
capped at the model limit. The threshold is 32,768 tokens. Short queries can
grow into the long class, and the headroom is shared, so this is not a hard
memory partition. The active mirror holds 32.67 GiB across all four GPUs,
each GPU has a private 393,216-token ring and the idle prefix cache has its
own 32 GiB host budget.

### Paired results

Both servers used the same checkpoint, template, exact TP transfers, INT8
sparse KV, FP8 index, 8,192-token chunks and a maximum of five DFly proposals.
The original used 16 slots and 854,976 KV tokens. These are medians of matching
synthetic prompts on the same host. We excluded pairs with accidental initial
cache hits. Input throughput includes startup of the request through the last
first token. Decode throughput counts tokens per second during engine decode
steps. Wall time includes prefill, queueing and decoding.

| Workload | Paired bursts | Original | Optimized |
| --- | ---: | ---: | ---: |
| 8,192 cold, input tok/s | 4 | 6,332 | 6,071 |
| 8,192 cold, single-client output tok/s | 4 | 136.5 | 138.2 |
| 8,192 edited, time to first token | 4 | 1.319 s | 0.129 s |
| 32,768 cold, input tok/s | 3 | 5,796 | 5,755 |
| 32,768 cold, single-client output tok/s | 3 | 134.6 | 118.4 |
| 32,768 edited, time to first token | 3 | 1.524 s | 0.183 s |
| 16 × 2,048, aggregate decode tok/s | 2 | 612 | 671 |
| 32 × 1,536, aggregate decode tok/s | 1 | 708 | 1,061 |
| 32 × 1,536 + 256 output each, wall time | 1 | 19.13 s | 15.60 s |

The 32-client burst peaked at 16 overlapping streams on the original and 32
with the selected profile. Throughput rose while median per-client decode
fell from 35 to 27 tok/s. Larger batches increased peak short-prompt rates
but displaced expert weights and slowed smaller batches. The 48-slot trial
with three proposals changed five of eight fixed responses relative to the
five-proposal setup. We kept five and left `RADIANCE_MLA_LAST_REDUCE` off
because it slowed single-sequence decode on these cards.

### At 252k per request

The original resident cache held 854,976 tokens. For the 16-client prefill
comparison we used two configurations that could both fit the whole batch.
Each ran the same uncached documents once with seed 1671 and 6,144 output
tokens per client. We divided total input by time until every client had
received its first token. The profiles also differ in KV ring size, expert
settings and kernel tuning, so the gain measures the combined changes.

| Streamed configuration | Time until all clients started decoding | Aggregate prefill |
| --- | ---: | ---: |
| 16 slots, shared KV and prefix archive | 1,022.31 s | 3,944 tok/s |
| 32 slots, rotating prefill and tuned kernels | 796.43 s | 5,063 tok/s |

With 16 independent prompts, 252,000 input tokens and 6,144 output tokens each,
the server processed 4,032,000 uncached tokens at 5,063 tok/s. All streams
advanced together for 92.3 seconds. On edited questions, 4,030,720 tokens were
reused and the last first token arrived in 9.27 seconds, down from 796.43
seconds cold. All 32 codes were correct across both turns. The model followed
the requested newline format in 23 of 32 responses. There were no preemptions,
restore cuts or restore failures.

A second cold burst with new documents reached **16 × 262,144**. Every
request used 252,000 inputs and 10,144 output tokens. All 16 codes were
correct and 12 followed the newline instruction. All 16 advanced together
for 196.7 seconds with no preemption. Total token usage was 4,194,304.
Peak sampled live computation reached 4,189,294 before the first request
finished. Cold prefill was 5,030 tok/s. The last stream started after
801.6 seconds and the full batch took 1,027.1 seconds.

In a separate run, 16 independent 640-token reports about the same documents
reached 443 aggregate tok/s in decode steps, 23.8 tok/s per client at the
median, and 251 aggregate tok/s over the full 40.86 seconds including reuse
and prompt processing. The reports were a speed test. Only the code retrieval
had known answers.

With 16 long requests active, an extra 176k prompt waited while four priority
queries received their first tokens in 189–204 ms. All 21 returned correct
answers, including the queued request. No request was rejected or preempted.
During cold prefill of four 65,536-token prompts, two priority queries took
1.52 and 2.90 seconds to first token. They can still wait for a running chunk.

### Numerical controls

We checked 48 greedy tokens and their log probabilities on eight fixed
prompts. The new settings changed the generated text on four prompts relative
to the original resident configuration. We ran two controls with the original
binary and the same weights.

* At 255, 513 and 1,211 input tokens, enabling the original streaming path
  reproduced the optimized text and log probabilities exactly. Below the
  dense attention limit a ring-bound sparse layer uses selection to resolve
  its pages. The resident path can use dense attention instead.
* At 4,099, 8,127, 8,193, 16,391 and 32,770 tokens, matching the checkpoint
  and nearest-resume settings on resident KV reproduced the optimized text
  and log probabilities exactly. The editable tail changes prefill boundaries.

These checks isolate the two sources of variation on the tested inputs. They
do not establish identical outputs on arbitrary prompts or measure model
quality. All 14 serving checks passed, including images, schema constraints,
automatic, named and required tools, replay, streaming and reasoning controls.

## Controlled experiments

The generator produces **experimental profiles** for the 4.66 bpw v1 checkpoint. They preserve
the 262,144-token context, INT8 sparse KV, FP8 index, exact TP transfers, vision
and Engram placement, 16 slots and a combined limit of 1,024 running and
waiting choices. The control uses five DFly2.1 proposals and an 8,192-token
prefill chunk.

## Generate a trial locally

From the repository root, choose an unused output directory.

```sh
python3 tools/tp4/hy41/profiles.py build-hy/trials
python3 -B -m unittest discover -s tools/tp4/hy41
python3 -B -m unittest discover -s tools/tp4
```

The generator writes a separate `serve.yaml` and `runtime.env` under each case.
It never starts a server or contacts one. Use the same mounted
`/models/hy41-flash-iqr-4.66bpw-v1.rad` and `/taibles.jinja` as the control.
The listener is **127.0.0.1:11437** inside the server's network namespace. A
private port alone does not isolate GPU memory. Run just one TP4 server at a time
and start a fresh process with only the selected case's flags. Use
`radiance --config /path/to/serve.yaml --check` to validate configuration syntax.

## Measure one change at a time

| Case | What it exercises |
| --- | --- |
| `control` | Resident KV and a 64 GiB idle prefix cache |
| `stock-8` | Bounded streaming with four independent mirrors |
| `shared-8` | One TP4 mirror, publication fences and earlier handoff of the next sparse layer |
| `warm-8` | Keep unaffected ring blocks during staged prefill |
| `archive-8` | Add a separate 32 GiB idle cache to the warm case |
| `shared-heads` | Resident KV with nearest checkpoint reuse before the reasoning setting or first user role |
| `short-draft` | Ask DFly to use its shorter proposal block at four decoding sequences |
| `index-shard` | Split FP8 scoring and top-k across ranks for multi-request prefill and long decode |
| `index-tile` | Score up to 256 query rows at once and skip causally unreachable prefill columns |
| `gate-i8` | Fuse eligible shared expert gate projections and activation quantization at up to 64 rows |
| `last-reduce` | Existing optional small-batch MLA reduction kernel |
| `combined-8`, `combined-12`, `combined-16` | Shared, warm and archived KV, shared heads, shorter draft under load, sharded and tiled scoring |
| `mixed-12` | The 16-context pool with long-request admission limited to 12 full contexts and four slots reserved for short work |

The generator isolates the gate and MLA experiments for parity checks. DFly's wider gate uses a different reduction order and stays on
the existing implementation. The queue retains its usual finite limit. Requests
that exceed the long token budget wait, and eligible short requests can pass them.
The mixed profile starts counting a request as long at 32,768 tokens. The short
slots are a scheduling reservation, not separate KV pools.

## Memory model

The generated streaming trials request a **524,288-token resident ring**. The host token
budget includes the resident portion. The 12 sparse layers use 656 bytes per
token per layer on each replica. The 30 local layers keep their sliding windows
on the GPU. Each rank keeps its own index, ring and maps.

| Scenario | Active token budget | Active mirror payload | Idle RAM | GPU index per rank |
| --- | ---: | ---: | ---: | ---: |
| Stock 8 | 2,097,152 | 61.50 GiB | 0 | 0.80 GiB |
| Combined 8 | 2,097,152 | 15.38 GiB | 32 GiB | 0.80 GiB |
| Combined 12 | 3,145,728 | 23.06 GiB | 32 GiB | 1.20 GiB |
| Combined 16 | 4,194,304 | 30.75 GiB | 32 GiB | 1.59 GiB |

These figures exclude weights, checkpoints, staging, allocator overhead and OS
memory. That ring occupies 3.84 GiB per GPU. Its storage is reused for the
single-layer prefill stage. With 8,192 rows and 65,537 possible columns, the
FP32 score plane alone shrinks from about 2 GiB to 64 MiB with a 256-row tile.
Other allocations can overlap it, so the change in usable VRAM requires measurement.

## Correctness and performance gates

1. Run the GPU self-tests for the streamed INT8 writer and rotated gate before
   enabling them. Verify each rank's startup report, exact wire mode, one shared
   mirror with owners `[0,0,0,0]`, four private rings and the expected token budget.
   The archived case also needs a host-tier report that includes mirror rows.
2. Compare fixed greedy requests with the control, including forced tool use,
   JSON Schema, images, mixed prompt lengths, incomplete four-token pages and
   rejected DFly proposals. Verify against known answers. Cold and nearest
   checkpoints can use different chunk boundaries, so investigate any divergence.
3. For an idle restore, send unique known-answer prompts, wait for writeback,
   force eviction with unrelated traffic and repeat with an appended turn.
   Check actual checkpoint reuse, restored text, window seed failures and
   preemptions. Also compare identical tool prefixes across high and no_think.
4. Measure cold 8k and 32k bursts at 1, 4, 8 and 16 clients. Then test two
   independent 252k prompts and increase to 4, 8, 12 and 16 within each pool's
   capacity. Start a long prefill beside active decoders and measure output
   stalls. For mixed traffic, check that excess long requests wait and eventually
   finish while short requests still make progress.
5. Record time to first token, output rates, draft acceptance, maximum stream gap,
   preemptions and the per-burst KV miss and byte counters. The byte counter
   measures the resolver. Use `RADIANCE_KV_STAGE_TRACE=1` for prefill traffic in a
   separate diagnostic run. A shared mirror reduces RAM and duplicate writes.
   Each rank still reads its misses, and CPU-offloaded experts also use PCIe.

This command prints a plan. Add `--run` only for an isolated test server.

```sh
python3 tools/tp4/bench.py --base-url http://127.0.0.1:11437/v1 \
  --model uniki-large --prompt-tokens 252000 --concurrency 2 \
  --max-tokens 1024 --radiance-metrics --followup
```

## How the optimized path works

* One rank writes the shared INT8 mirror. Each GPU keeps its own index and
  ring. `RADIANCE_HY4_RING_CLAIM=1` lets an unstaged write claim a free
  matching slot. The group leader reads the map atomically. Partial pages
  without their first row and occupied slots fall back to ordinary resolution.
* `RADIANCE_HY4_KV_HIT_TILES=1` skips miss handling for fully resident
  selection tiles. `RADIANCE_HY4_MLA_WAVE=1` changes the load order in the
  selected sparse attention kernel on eligible large batches. Run the
  differential in [mla_wave_check.cpp](mla_wave_check.cpp) on the target GPU.
  For the writer and resolver run `r4d_selftest` cases
  `kv_store_streamed_i8`, `kv_resolve_i32` and `gemm_i8a8_gated`.
* `RADIANCE_HY4_ISOLATE_PREFILL=1` rotates full chunks among equal-priority
  long text prompts. This avoids staging an entire history just to advance a
  fraction of a chunk. It preserves checkpoint boundaries, gives decoders
  their own turns and lets eligible short work bypass blocked long requests.
  If every waiter is independently blocked by the long budget, rotation can
  continue. Mixed priorities, media and KV pressure retain the regular path.
* `RADIANCE_HY4_SHARED_BESIDE=1` overlaps eligible shared expert work with
  routed expert work for small decode batches. `RADIANCE_HY4_ENGRAM_DEVICE=1`
  keeps eligible Engram processing on the device. Table placement is separate.
* A 64-token editable tail and geometric checkpoint spacing let a new question
  reuse most of a long document. `RADIANCE_HY4_TAIL_MIN` is an alternative
  for smaller edits. It can miss when a question changes before the saved
  boundary. It is inactive with `prefill-tail-64` enabled.

## Verify long contexts

[recall.py](recall.py) builds distinct synthetic registers with two known
codes at different depths. The second question changes the requested code.
It checks the response, actual usage and model identity, detects restarts and
mixed traffic, and measures simultaneous forward progress from `/stats`.
The default is a dry run. Use the private loopback port of an idle server.

```sh
python3 tools/tp4/hy41/recall.py --port 11437 -c 16 --tokens 252000 \
  --seed 1671 --hold 6144 --followup --require-overlap --run
python3 tools/tp4/hy41/recall.py --port 11437 -c 16 --tokens 252000 \
  --seed 9341 --hold 10144 --require-overlap --run
```

With `--hold`, the prompt asks for a six-digit answer followed by copied
records. The test records the newline separately from exact digit retrieval.
It rejects extra digits and incomplete streams. The copied records make
speculative decoding unusually effective. Use this workload to test memory
capacity and cache correctness. For ordinary throughput use the analysis
prompts in [bench.py](../bench.py). An edited follow-up tests cache reuse
only when the corresponding prompt is in the cache.

## Restore and rollback

`RADIANCE_HY4_STREAM_PREFIX=1` requires `RADIANCE_HY4_SHARED_KV=1` with the
validated TP4 layout. The leader copies completed pages from pinned RAM into idle
slots after the producing step finishes. On restore, all four ranks drain readers
and discard stale residency maps, then the leader fills the newly assigned host
ids. Each rank restores its own index from the common copy. This conservative
cold-restore path can briefly slow other requests. Normal active hits do not
require that reset. Disk persistence and disaggregated handoff are excluded.

The streaming and compute changes are opt-in. The control profile uses the
existing engine defaults without any experimental flags. Preserve the running
service configuration separately from these private trial files.
