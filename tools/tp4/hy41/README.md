# Hy4.1 Flash on four R9700s

These are **experimental profiles** for the 4.66 bpw v1 checkpoint. They preserve
the 262,144-token context, INT8 sparse KV, FP8 index, exact TP transfers, vision
and Engram placement, 16 slots and 1,024 queued requests. The control uses
five DFly2.1 proposals and an 8,192-token prefill chunk.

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
| `short-draft` | Switch from five to three proposals at four decoding sequences |
| `index-shard` | Split FP8 scoring and top-k across ranks for multi-request prefill and long decode |
| `index-tile` | Score up to 256 query rows at once and skip causally unreachable prefill columns |
| `gate-i8` | Fuse eligible shared expert gate projections and activation quantization at up to 64 rows |
| `last-reduce` | Existing optional small-batch MLA reduction kernel |
| `combined-8`, `combined-12`, `combined-16` | Shared, warm and archived KV, shared heads, shorter draft under load, sharded and tiled scoring |
| `mixed-12` | The 16-context pool with long-request admission limited to 12 full contexts and four slots reserved for short work |

The gate and MLA experiments are isolated until GPU parity and timing establish
their benefit. DFly's wider gate uses a different reduction order and stays on
the existing implementation. The queue retains its usual finite limit. Requests
that exceed the long token budget wait, and eligible short requests can pass them.
The mixed profile starts counting a request as long at 32,768 tokens. The short
slots are a scheduling reservation, not separate KV pools.

## Memory model

All streaming profiles set a **524,288-token resident ring**. The host token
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
memory. The ring occupies 3.84 GiB per GPU. Its storage is reused for the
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
