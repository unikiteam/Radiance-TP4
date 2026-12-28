# Running the TP4 concurrency profiles

These are **experimental 2.13 starting points**. The [historical comparisons](benchmarks.md) identify where the implementation, model files or precision changed. Validate the server with short requests and known answers before filling a large cache.

## Set up

Build this checkout [from source](../../README.md#try-it-locally). Run the examples from the repository root with `RADIANCE_HOME=$PWD/build/radiance_home` exported. Mount or edit the `/models/` paths in the YAMLs. Choose one server at a time. They all listen on `127.0.0.1:8000`. Set the environment variables on the **server** before model loading. Omit them for the control. Use freshly built matching plugins for both runs.

| YAML | API model | Cards | Slots | First experiment |
| --- | --- | --- | ---: | --- |
| [flash-next](../../configs/concurrency/flash-next.yaml) | `flash-next` | TP4 | 64 | Shared host mirror on vs off |
| [nemo-interactive](../../configs/concurrency/nemo-interactive.yaml) | `nemo-nano` | TP4 | 48 | Tuned BF16 prefill and distributed key scoring |
| [nemo-q8](../../configs/concurrency/nemo-q8.yaml) | `nemo-nano` | TP4 | 8 | Distributed scoring with a replicated index |
| [nemo-capacity](../../configs/concurrency/nemo-capacity.yaml) | `nemo-nano` | TP4 | 32 | Shared core and sharded index |
| [glimmer-tp4](../../configs/concurrency/glimmer-tp4.yaml) | `glimmer` | TP4 | 8 | DFlash2 with 15 drafts |
| [glimmer-pool](../../configs/concurrency/glimmer-pool.yaml) | `glimmer` | 2 × TP2 | 8 each | DFlash2 with 3 drafts |
| [deepseek-v1](../../configs/concurrency/deepseek-v1.yaml) | `deepseek-flash` | TP4 | 16 | Shared tool checkpoints and fast tail saves |

A slot admits a sequence. A KV budget counts tokens across active sequences. A checkpoint holds the state at a saved boundary. A host prefix cache helps returning requests. These four limits have different units, and increasing any one of them can leave less memory for the others.

## Flash-Next

```sh
RADIANCE_TP4_SHARED_KV=1 build/bin/radiance --config configs/concurrency/flash-next.yaml
```

This targets the two-KV-head Flash-Next geometry on four equal attention ranks with exact transfers, 256-wide heads and four-token INT8 pages. Ranks 0 and 2 write their respective head to host RAM. Ranks 1 and 3 consume those copies. A capability check prevents a stock writer from silently writing to the same memory. A valid startup should report shared mirror owners `[0,0,2,2]`. Check the placement summary and make sure the engine actually selected streaming before interpreting results.

- The example asks for 4,194,304 host tokens. With 13 streamed layers and 516 bytes per token per head, the two mirrors take **52.41 GiB**. Four private mirrors would take **104.81 GiB**. These are storage estimates. Add the prefix cache, pinned weights and other host allocations.
- The example uses 2.13's existing dense-group floor and BF16 block keys. At this size the block keys alone can occupy 3.25 GiB per GPU. GPU rings, maps, scratch, model weights and live state also need to fit. Lower `kv-host-tokens` and `max-num-seqs` together if needed. Start at 8 slots and 2,097,152 tokens for a smaller A/B.
- `state-cache-dtype: f16` halves the recurrent state payload versus FP32 and may affect draft acceptance and generated tokens. This is separate from the attention KV precision. Use `f32` when testing numerical drift.
- Our earlier 48 GiB test used window residency, INT8 index keys and FP8 attention KV. The streaming design here mirrors all addressable blocks, including the ones also in VRAM. A shared pair halves host payload relative to private mirrors at fixed geometry. It does not double GPU capacity.

## NemoChonk Nano

Choose the interactive profile for mixed traffic. The capacity and latency experiments below use different index layouts. Use exact TP4, four index heads and a 262,144-token maximum context. The renderer and GPU code use the same local-to-global token mapping.

**Interactive profile** with a replicated index and shared FP8 mirror

```sh
ROCR_VISIBLE_DEVICES=0,1,2,3 RAD_NEMO_INDEX_SHARD=0 RAD_NEMO_SHARED_MIRROR=1 RADIANCE_NEMO_WARM_KV=1 \
RADIANCE_DSA_ROW_SHARD=1 RADIANCE_NEMO_BS1=1 RADIANCE_KV_FREE_INDEX=1 \
RADIANCE_NEMO_DECODE_ROWS=1 RADIANCE_NEMO_BF16_PREFILL=2 RADIANCE_NEMO_STREAM_KEYS=1 \
RADIANCE_LONG_TOKEN_BUDGET=4194304 RADIANCE_LONG_THRESHOLD=32768 RADIANCE_SHORT_SLOTS=4 \
  build/bin/radiance --config configs/concurrency/nemo-interactive.yaml
```

The measured setup keeps the native BF16 trunk and MXFP4 experts with two speculative tokens. At 48 slots, the long-history budget admits sixteen full 262,144-token reservations. Smaller histories can run in the remaining slots. Four slots stay available to short traffic. Long requests wait when the budget is exhausted. The separate global queue limit still applies.

This command matches the [tuned 2.13 run](interactive-213.md#nano-production-comparison). To reproduce the earlier 2.13 control, omit `RADIANCE_NEMO_BF16_PREFILL` and `RADIANCE_NEMO_STREAM_KEYS` in a fresh shell. The [profile generator](../../tools/tp4/nemo/README.md) calls these configurations `m2-shared-ar-keys` and `m2`, respectively.

- `RADIANCE_NEMO_BF16_PREFILL=2` overlaps the shared expert reduction with routed expert computation during eligible text prefill. Use the native BF16 trunk with MXFP4 experts and exact TP4 transfers.
- `RADIANCE_NEMO_STREAM_KEYS=1` splits long-history scoring across the GPUs for one to three eligible sequences. Each GPU scores a quarter of the keys and contributes candidates to the final selection. The index stays replicated.
- `RADIANCE_DSA_ROW_SHARD=1` splits eligible prefill rows across four ranks while each retains the index.
- `RADIANCE_NEMO_DECODE_ROWS=1` reuses the TP4 gather for multi-sequence decode with at least eight rows and an index width of 65,536 tokens or more.
- `RADIANCE_NEMO_BS1=1` enables one-pass selection for eligible long, aligned TP4 prefill slices with one-token pages. The kernel checks page validity per token and returns physical IDs.
- `RADIANCE_KV_FREE_INDEX=1` scans a large ring in tiles and assigns free slots in clock-hand order before evicting any resident block. It uses existing scratch space for small selections with 528-byte blocks. Other shapes retain the existing resolver.
- On a GPU build, run `ctest --test-dir build -R '^(sdsa_device_test_bs1|kv_resolve_device_test_[01])$' --output-on-failure`. For the full-size ring add `--large` to the resolver test binary after the paths to libgeneric and libref. See the [measured comparison](interactive-213.md).

**Latency experiment** with a resident core and replicated index

```sh
RAD_NEMO_DISTRIBUTED=1 build/bin/radiance --config configs/concurrency/nemo-q8.yaml
```

Use a TP4-compatible IQ8R conversion with 128-column GDP output groups. [TP4 Lab’s recipe](../../data/recipes/nemochonk-nano-iq8r-head-tp4.recipe) supplies this layout. Its output head may differ from the local conversion used in the historical trial. Each 384-column shard ends on a group boundary. Verify the actual model file and drafter, as a different conversion can change both performance and output. Eligible long prefill slices split query rows across ranks. Eligible short decode batches divide the key range. Each rank sends logical IDs and scores, and the final selection resolves global winners. Other shapes use the local path. This mode requires at least 256 batched tokens and cannot be combined with index sharding, shared mirrors or streaming.

**Capacity experiment** with the native BF16 trunk and MXFP4 experts

```sh
RAD_NEMO_INDEX_SHARD=1 RAD_NEMO_SHARED_MIRROR=1 \
  build/bin/radiance --config configs/concurrency/nemo-capacity.yaml
```

Each rank stores the index keys for positions congruent to its rank modulo four. Local winners are merged using their original scores and global token IDs. Keeping 2,048 local candidates is sufficient for a global top 2,048 because any discarded key already has 2,048 predecessors within its shard. Ties must use the same token ordering in both stages.

The shared mirror requires a streamed FP8-DS core on every participating layer. Rank 0 writes the host copy. Check for owners `[0,0,0,0]`. For a lower-risk comparison, set 8 slots and 2,097,152 host tokens in **every** arm. Test the unmodified path, index sharding alone, then index sharding plus sharing. The 32-slot profile requests 8,388,608 tokens and should be treated as a capacity target. The earlier single-mirror allocation was 37.125 GiB, before other host memory. Watch memory pressure before trying four private copies.

## Glimmer

Use `glimmer-tp4.yaml` for the one-model control or `glimmer-pool.yaml` for a single endpoint backed by two models. The pool exposes `glimmer` for balancing and `muse-a` and `muse-b` for selecting a particular pair. For repeated turns, selecting the same member can preserve reuse. When measuring the effect of draft depth alone, change only `num-speculative-tokens` and leave topology, batch ceiling and prompt set fixed.

## DeepSeek and shared prefixes

The example uses [Pearcenator's **V1** Flash 1214 files](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD/tree/a6172de2f68768f8f8e53e359940e6ed6864fea9). Place the `deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad` checkpoint, `deepseek41-1214-minja.jinja` and `ds41-1214-live-expert-profile-43l.json` together under `/models/` with their original filenames. It targets a 256 GiB RAM machine with an 80 GiB host pool. The [TP4 Lab V2 preset](../../configs/tp4-ds41-256gib.yaml) references a different checkpoint. Keep the two separate when comparing runs.

```sh
RADIANCE_LONG_TOKEN_BUDGET=2097152 RADIANCE_LONG_THRESHOLD=32768 RADIANCE_SHORT_SLOTS=4 \
RADIANCE_DS41_PREFILL_PIPE=1 RADIANCE_DS41_BOUND_GATHER_AHEAD=0 RADIANCE_DS41_ENGRAM_ASYNC=0 \
RADIANCE_DS41_CHAIN=1 RADIANCE_DS41_ENGRAM_GATHER_AHEAD=1 \
RADIANCE_DS41_CED_SKIP=1 RADIANCE_DS41_CED_COMPACT=1 RADIANCE_DS41_CED_REPLAY=0 \
RADIANCE_DS41_INDEX_SHORT=1 RADIANCE_DS41_ISOLATE_PREFILL=1 \
RADIANCE_DS41_TAIL_MIN=2048 RADIANCE_SHARED_HEADS=1 RADIANCE_PREFIX_TRACE=1 \
  build/bin/radiance --config configs/concurrency/deepseek-v1.yaml
```

| Control | Effect |
| --- | --- |
| `RADIANCE_DS41_PREFILL_PIPE=1` | Overlap eligible prefill reductions with computation. The measured profile uses exact transfers. |
| `expert-fast-adapt: true` | Use recent routing history to update expert placement. The measured profile leaves early promotion off. |
| `RADIANCE_DS41_ISOLATE_PREFILL=1` | Reserve an eligible long chunk before making decoders wait. Give decoders a turn after it. The model still decides whether it can skip upper layers. |
| `RADIANCE_DS41_BOUND_GATHER_AHEAD=1` | Optional trial limiting hash work to the next eligible chunk when the independent longer lookahead is off. Leave unset for the example above. |
| `prefill-staging: "off"` | Use the native 2.13 switch to avoid reserving an expert staging ring. The older `RADIANCE_EXPERT_PREFILL_STAGE=off` remains supported. |
| `RADIANCE_DS41_TAIL_MIN=2048` | Allow a tail save at least 2,048 reusable tokens past the last interval or prompt start. Requires nearest resume and the compatible unspanned tail-snapshot path. |
| `RADIANCE_SHARED_HEADS=1` | Try early aligned snapshots for system/tool sections and observed forks. Retain recently reused snapshots preferentially. Pending hits take priority. Requires checkpoint support, prefix caching, nearest resume and an unspanned prefill. |
| `RADIANCE_DS41_SHARED_HEADS=1` | Older DeepSeek-only switch. An explicit `RADIANCE_SHARED_HEADS` setting takes precedence. |
| `RADIANCE_PREFIX_TRACE=1` | Measure overlap, attention hits, checkpoint hits and actual reuse between consecutive eligible prompts in the same client loop. |

For the matched cache test, start with shared heads off, 96 checkpoint slots and 8,192 MiB host prefix cache. Turn on shared heads first. Change the two pools separately before combining 192 slots and 16,384 MiB. Keep the 16 active slots and the 32,768-token interval fixed. Compare the same conversation sequence, including intervening requests that put pressure on the cache.

For tracing, supply a fresh random lowercase UUIDv4 per conversation loop in `X-Radiance-Prefix-Trace`. Reuse it for that loop's related single-choice text chat requests. To match an existing client, set `RADIANCE_PREFIX_TRACE_HEADER` to its dedicated header name. Do not send user IDs or secrets. The key never authorizes reuse. The scheduler compares fingerprints of 16-token spans for up to 32 recent loops within ten minutes. Read aggregate counters from `/metrics`, including `radiance:prefix_trace_common_tokens_total` and `radiance:prefix_trace_covered_tokens_total`. Protect telemetry like other server metrics.

## Prioritizing interactive requests

Send `"priority": 100` at the top level of each chat completion, including follow-ups after tool calls. Leave it out for background jobs. The default request priority is zero. Set `RADIANCE_INTERACTIVE_PRIORITY` on the server to change the threshold (default 100). A threshold of zero disables the extra scheduling policy and keeps the usual priority queue.

When a background prompt is already running, an interactive prompt can start at the next eligible chunk boundary. After three preferred prefill turns, a running background prompt gets a turn. While a chat streams, the scheduler gives decoders three steps between background chunks and normally limits each of those chunks to 512 tokens. Larger kernel alignment requirements, indivisible embeddings and bidirectional encoders can exceed that limit. This trades some background throughput for shorter pauses during a reply.

Priority does not interrupt an executing GPU batch or reserve slots. Requests still wait for a free slot, KV space and long-context credits. The HTTP queue limit still applies.

## Keeping short requests responsive

Set `RADIANCE_LONG_TOKEN_BUDGET` on the server process to limit how much **active long-request work** is admitted. The default is zero, which leaves this policy off. This setting does not allocate memory, resize the KV pool, shorten the model context or change the global sequence limit.

| Environment variable | Default | Effect when enabled |
| --- | ---: | --- |
| `RADIANCE_LONG_TOKEN_BUDGET` | 0 | Maximum sum of long-request reservations, in tokens. Count all ranks together, once per request. |
| `RADIANCE_LONG_THRESHOLD` | 32768 | A request becomes long when its input plus output so far reaches this length. |
| `RADIANCE_SHORT_SLOTS` | 4 | Leave this many active slots available to shorter work. Long requests can use at least one slot. Short requests can use all slots. |

For a long generation, reserve the entire input (including cached tokens) plus its output limit, capped by the model context. An unset or unbounded output limit reserves the context. Embeddings pay for their input only. Give a realistic output limit to avoid reserving an entire context for every long request. A 6,291,456-token budget fits 24 full 262,144-token reservations. A 2,097,152-token budget fits eight.

A long request that cannot fit waits ahead of subsequent long requests. Shorter requests may pass it. The scheduler makes time for short prompts and decoding during longer prefills. A single oversized long request may run alone among long requests. A short request that grows past the threshold counts on subsequent admissions. The scheduler does not evict running work to restore this soft limit. Existing KV, queue and slot limits still apply.

For NemoChonk with the streamed FP8 cache, `RADIANCE_NEMO_WARM_KV=1` also enables experimental selective invalidation across staged prefill. The stage and decode ring share storage. Before staging, the server invalidates physical rows about to be overwritten and any stale copies of incoming token IDs. Unaffected entries can survive the return to decode. This path requires the single-token 528-byte layout. The default is off. Check the log for `NemoChonk warm KV: selective eviction active` and watch for fallback warnings. Test correctness and latency before enabling it in production.

## Validating a build

1. Build the matching architecture and kernel plugins. Check each YAML with `--check`, then confirm the live placement, cache dtype, draft depth and mirror owners. Capture the build revision, model hash and startup allocation for both arms.
2. Run the [CPU regression suites](../../tools/tp4/check-host.sh). On a ROCm build use `ctest --test-dir build -R '^sdsa_device_test$' --output-on-failure` for selection and store checks. An explicit skip means the test still needs a compatible GPU. Run the two focused writer and four-rank collective checks below from the same HIP build.
3. With the new switches off and on, check known end-of-prompt markers, structured JSON, required and named tool calls, and reuse after a changed tool list. Check replica equality and repeated graph replay before interpreting speed. Start with short prompts and one long pair.
4. Use the [benchmark client](../../tools/tp4/README.md) to compare identical prompts, generation limits and cold/warm conditions. For a capacity result, look for a common decode interval on the server, no preemption, stable free host memory and completed requests. Client-side overlap alone cannot establish that the GPUs decoded them together.

On a machine with four idle, peer-connected R9700s, leave all four GPUs visible for the collective test.

```sh
export RADIANCE_HOME="$PWD/build/radiance_home"
build/bin/r4d_selftest "$RADIANCE_HOME/kernels/libr4d.so" --case kv_store_streamed_i8
build/bin/r4d_selftest "$RADIANCE_HOME/kernels/libr4d.so" --case dspark_walk_step_f32
```

The writer test checks which logical rank may modify the shared copy. The collective test checks four-card messaging. Neither tests complete multi-rank inference under graph replay. Run both a control and an enabled server for that comparison.
