# Four R9700s under concurrent load

**Historical GPU results.** These measurements come from the builds that motivated the Radiance 2.13 port. The [2.13 interactive comparison](interactive-213.md) covers the newer four-card runs. Each section identifies the original code and the control used for that particular experiment.

| Model | Question | Observed result |
| --- | --- | --- |
| [Qwen3.8 Flash-Next](#qwen38-flash-next) | Can 16 independent requests each use 262,000 tokens? | Sharing the 48 GiB host store let all 16 finish without preemption. The private control preempted after reaching 13 simultaneous decoders. |
| [NemoChonk Nano](#nemochonk-capacity-trials) | How many independent 252k inputs can the native BF16 trunk serve together? | All 48 streams advanced together for 151.6 seconds at 552.5 tok/s combined. |
| [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) | How should two long requests use four cards? | Two TP2 replicas with three draft tokens delivered 63.4 and 61.4 tok/s. The TP4 control with 15 drafts delivered 10.0 and 10.7. |
| [DeepSeek V4.1 Flash](#deepseek-v41-flash) | Can an agent resume a conversation after other sessions intervene? | Shared prefixes and larger caches cut the sum of first-token waits across 56 returning requests from 131.04 to 28.46 seconds. |

[Download the measurements as CSV](benchmarks.csv). Filter by `model`, `experiment` and `workload` before comparing `profile`. Each row records one metric and its unit. Missing observations are omitted. The CSV holds aggregate measurements only.

## Reading the numbers

All trials used four AMD Radeon AI PRO R9700 cards with 32 GB each, exact peer transfers and a per-request limit of 262,144 tokens. TP4 splits one model across all four GPUs. Two TP2 replicas each use two GPUs. The long prompts were synthetic engineering records, calibrated for the relevant tokenizer. Token counts and reasoning settings vary between models, so compare rows within a test.

- **TTFT** is the wait for the first streamed reasoning or content token. For concurrent arrivals, the tables report the longest wait unless stated otherwise.
- **Effective input rate** divides total input tokens by that longest wait. It includes admission delays, scheduling and any overlapping generation. The CSV calls server-only prompt throughput `engine_prefill`.
- **Decode per request** uses intervals when the whole group was generating with no prefill. The client rates explicitly labeled below use tokens after the first divided by time from the first token to stream completion. Both include reasoning tokens.
- **Capacity** has three distinct measurements. The allocator reports space for tokens. The scheduler reports how many requests are active. Simultaneous decode requires those requests to generate at the same time. A completed batch can have very little overlap.

Most cells are single passes. These are engineering measurements on synthetic traffic. Draft acceptance, arrival order and run-to-run variation matter. A successful throughput test establishes neither model quality nor numerical equivalence.

## Throughput table method

The table below gives the historical single-request and batch results behind the [README comparison](../../README.md#single-request-and-concurrent-throughput). Rates are in tokens/s. Last TTFT is the longest wait for a first token. The [22-run archive](throughput.csv) also includes three earlier Nano trials with a mixed checkpoint. Here we show only the native BF16 trunk with MXFP4 experts.

| Model | Input | 1× prefill | 1× decode | TTFT | Clients | Total prefill | Total decode | Last TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash-Next | 8k | 6,962 | 189.5 | 1.18 s | **64** | 5,146 | **1,401.9** | 101.89 s |
| Flash-Next | 252k | 6,452 | 163.1 | 39.06 s | **16** | 5,311 | **797.8** | 759.12 s |
| NemoChonk Nano | 1k | 4,860 | 105.5 | 0.21 s | **32** | 1,608 | **1,106.6** | 20.40 s |
| NemoChonk Nano | 8k | 5,701 | 102.6 | 1.44 s | **48** | 5,714 | **1,216.4** | 68.82 s |
| NemoChonk Nano | 252k | 3,020 | 52.5 | 83.43 s | **48** | 2,737 | **552.5** | 4,419.31 s |
| Glimmer 30B | 8k | 3,491 | 79.2 | 2.35 s | — | — | — | — |
| Glimmer 30B | 252k | 2,282 | 66.4 | 110.44 s | **2** | 4,674 | **124.8**† | 107.83 s |
| DeepSeek Flash | 768 | 1,926 | 144.2 | 0.40 s | **16** | 1,575 | **695.1** | 7.80 s |
| DeepSeek Flash | 8k | 4,879 | 100.4 | 1.68 s | **32** | 3,455 | **587.9** | 75.88 s |
| DeepSeek Flash | 252k | 5,031 | 70.2 | 50.09 s | **30** | 2,294 | **189.4** | 3,295.89 s |

A dash means no matching measurement. † Glimmer used two TP2 replicas. We summed their client rates because the sampler saw only one replica.

We show the largest completed batch with simultaneous decode at each input length, or the largest measured client batch for the Glimmer pool. The largest observed group is a lower bound on capacity. The [newer interactive tests](interactive-213.md) used different builds and client counts for Nano and DeepSeek.

- **Effective prefill** uses all input tokens divided by the last TTFT. This includes admission time and any overlapping generation. A larger batch can have lower effective prefill and higher total decode.
- **Single-client decode** uses output tokens after the first divided by elapsed time from the first streamed reasoning or content token to completion. The CSV calls this `client`. On Flash-Next this gives 163.1 tok/s at 252k. Sampling only the steady decode phase of that same request gave 165.2 tok/s.
- **Combined decode** uses samples in which all clients decoded together without prefill (`full_overlap`). The CSV includes the sampled duration. For Glimmer, the two client rates were 63.42 and 61.37 tok/s. Their sum (`sum_of_client_rates`) approximates combined throughput. We lack a joint device sample across both replicas.

| Profile | Single request | Concurrent run |
| --- | --- | --- |
| Flash-Next | 32 slots, 12 contexts reserved, 1,024 output tokens | 64 slots, 16 contexts reserved. 1,024 output tokens at 8k, 10,000 at 252k. Both profiles used a shared 48 GiB host store. |
| NemoChonk mixed | MTP2, distributed scoring, replicated index | Same configuration. Eight requests each generated 1,024 tokens. |
| NemoChonk BF16 trunk | Native trunk, 1,024 generated tokens at each input length | Sharded index, shared FP8 mirror. At 1k we used the original 32-slot profile. At 8k and 252k the concurrent results used 48 slots and MTP2. See the [capacity trials](#nemochonk-capacity-trials) for draft settings and output lengths. |
| Glimmer 30B | One TP2 replica, 8,192-token batch ceiling, 256 output tokens | Two TP2 replicas, 2,048-token ceiling, 1,024 output tokens each. Both tests used three drafts. |
| DeepSeek V4.1 Flash V1 | 1,536 output tokens for code, 1,024 at 8k and 512 at 252k | 1,024 output tokens per short request. The 768-token runs and single 252k result predate the larger prefix cache. The concurrent 8k and 252k cells use the [32-slot profile](#deepseek-capacity-trials) with 10,000 output tokens at 252k. |

The short tests range from 768 to 8,193 input tokens. Differences in input length, reasoning, output length and parallelism affect throughput. The figures describe individual serving configurations and should not be used to rank model quality.

## Qwen3.8 Flash-Next

We started from [Code000-211's RadianceMemory](https://github.com/Code000-211/RadianceMemory) on Radiance 1.17. The model was the FP8/IQ4R MoE build. Both experiments used MTP3, graph replay, FP8 attention KV, 32 sequence slots, 2,048 batched tokens and a separate 16 GiB prefix cache. Prompts had distinct leading identifiers. The cache was reset before each case. Temperature was zero, thinking was off and generation continued for a fixed number of tokens.

### Reserving space for index keys

A sparse attention layer can move history to RAM while its index still needs GPU space for every token. We reserved that space explicitly. The first experiment used FP32 recurrent state and BF16 block keys. Twelve clients each requested 252,000 input and 10,000 output tokens. The probe stopped at the first preemption. The observed peak depends on the arrival pattern and how far the probe ran.

| Allocation policy | Peak active tokens | Peak simultaneous decoders | Outcome |
| --- | ---: | ---: | --- |
| Original Radiance, matched settings | 1,671,921 | 5 | Preempted |
| Same test build, residency off | 1,663,308 | 6 | Preempted |
| Residency, 48 GiB, balanced allocation | 1,430,152 | 5 | Preempted |
| Residency, 48 GiB, keys reserved for 12 contexts | 3,117,196 | 12 | All 12 completed |

The last row completed in 669.1 s. The 12 requests decoded together for 71.0 s at 79.9 tok/s each. Radiance 2.13 has a [dense-read floor](../KV-STREAMING.md) for a sibling group when KV streaming is active. The old reservation experiment explains why that floor matters.

### Sharing the host copy

The next experiment changed the common precision to FP16 recurrent state and INT8 block keys. It compared sharing off and on in the **same binary**. Flash-Next's two KV heads each appear on two ranks at TP4. Giving each pair one host copy reduced storage per four-token block from 106,496 to 53,248 bytes. The verification runs compared 836 replica transfers byte for byte with zero mismatches.

| Requests × 252,000 in + 10,000 out | Host KV | Peak decoders | Peak active tokens | Last TTFT | Decode per request | Batch time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 12 | Private 48 GiB | 12 | 3,110,619 | 555.8 s | 75.5 tok/s | 673.0 s |
| 12 | Shared 48 GiB | 12 | 3,108,044 | 557.3 s | 67.2 tok/s | 684.2 s |
| 12 | Shared 24 GiB | 12 | 3,112,571 | 560.2 s | 80.9 tok/s | 668.7 s |
| 16 | Private 48 GiB | 13 | 3,399,122 | — | — | Preempted |
| 16 | Shared 48 GiB | 16 | 4,134,342 | 762.6 s | 49.9 tok/s | 915.8 s |

Each row reserved index keys for the requested number of contexts. **Sharing saved 24 GiB at 12 contexts or enabled 16 at the original 48 GiB.** The 16-way run sustained 798.5 tok/s in aggregate over 71.6 seconds of full overlap. A lone 252,000-token input with a 12-context reservation had essentially unchanged engine prefill at 6,463 versus 6,464 tok/s and TTFT of 39.08 versus 39.06 s with private versus shared 48 GiB.

Increasing scheduler slots from 32 to 64 preserved 16-way long decode at 49.86 tok/s each. All 64 short requests could now decode together. There was a tradeoff in a mixed batch of eight long and 56 short requests. The short requests' median completion time rose from 112.6 to 216.3 s even though median TTFT stayed near 41 s. Short requests used 8,192 input and 1,024 output tokens.

## NemoChonk Nano

The starting point was [hazyumps' Radiance 2.10.1 tree](https://codeberg.org/hazyumps/radiance/commit/bbf93b222d9ca589f8c5242030ef29cf65c3dfa1) and [1337Hero's native checkpoint](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance). We tested two distinct ways to distribute the work.

### Sharing key loads within a sequence

The original native BF16 trunk with MXFP4 experts spent much of prefill scoring the same keys for nearby queries. Our first patch grouped up to 32 rows from a single sequence, even when other sequences shared the batch. We also split histogram updates across eight stripes to reduce contention. Two 252,001-token marker prompts went from **2,075 to 4,166 input tok/s**. One of the patched replies hit its 192-token limit before returning the marker. This first experiment measured time to first token and exposed the need for a larger output budget. It provides no evidence of improved accuracy. The Q8 experiments below start after that optimization and use a different task.

### Distributing computation

Two simultaneous requests each read 252,001 tokens and generated 1,024 at temperature zero and low reasoning. Both used all their output tokens for reasoning. The benchmark measured generation speed. Separate marker checks tested visible replies. The server used eight slots, MTP2, FP8 core KV, 2,048 batched tokens and MXFP4 experts in VRAM.

| Checkpoint | Selection path | Effective input | Last TTFT | Decode per request |
| --- | --- | ---: | ---: | ---: |
| Q8 | Baseline | 4,144 tok/s | 121.62 s | 60.0 tok/s |
| Q8 | Optimized selector | 4,631 tok/s | 108.83 s | 68.1 tok/s |
| Q8 | Distributed scoring and selection | 5,791 tok/s | 87.03 s | 97.4 tok/s |
| Mixed | Baseline | 4,160 tok/s | 121.16 s | 64.0 tok/s |
| Mixed | Optimized selector | 4,644 tok/s | 108.53 s | 63.6 tok/s |
| Mixed | Distributed scoring and selection | 6,062 tok/s | 83.15 s | 115.7 tok/s |

The baseline already used the packed multi-request scorer. The optimized selector narrowed the search for the exact cutoff and parallelized histogram construction. The distributed path split eligible prefill rows and decode key ranges among the ranks, then merged local candidates with their original scores. It retained replicated KV and index storage.

Q8 used a local IQ8R conversion with 128-column groups for 32 output projections so that each 384-column shard ended on a group boundary. Mixed kept those projections in BF16. The distributed runs had 9.10 s and 7.58 s of full decode overlap respectively. A later mixed MTP2 run reached 91.8 tok/s per request on two long prompts. Four simultaneous arrivals yielded only two concurrent decoders as the first requests finished during prefill. With eight arrivals, all eight overlapped for 8.6 s at 41.0 tok/s each. Treat the faster mixed pair as a single observation.

### Distributing storage

A separate experiment used the native BF16 trunk with MXFP4 experts. We sharded the index by logical token and shared a single FP8 host mirror. Four private mirrors matched byte for byte in the eight-slot checks. At 32 slots the shared setup allocated a 37.125 GiB mirror and a 2.32 GiB index per GPU.

| Configuration | Allocated KV tokens | Later first token on two 252,001-token lookups | Correct end markers |
| --- | ---: | ---: | ---: |
| 8 slots, private mirrors, replicated index | 2,097,152 | 105.1 s | 2/2 |
| 8 slots, private mirrors, sharded index | 2,097,152 | 165.9 s | 2/2 |
| 32 slots, shared mirror, sharded index | 8,388,608 | 153.5 s | 2/2 |

In this earlier trial, the larger setup traded latency for capacity. All 32 requests with 1,025 input and 1,024 output tokens decoded together for 13.69 s at 33.0 tok/s each. With 32,769 input tokens each, all 32 finished in 530 s and at most six decoded together. See the [later long-context trials](#nemochonk-capacity-trials) for measured occupancy.

## Muse Glimmer 1.5 30B

We used [Danielkgr's IQ8R checkpoint](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-Radiance) on Radiance 2.10.1 with INT8 KV. The original TP4 experiment split 78 feed-forward quantization groups into two sets of 19 and two of 20 so that no scale group was cut. Radiance 2.13 already supports uneven splits. The serving experiment then compared one model against two replicas.

| Topology | Checkpoint interval | DFlash2 draft tokens | Effective input | Last TTFT | Client decode, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| TP4 | 2,048 | 15 | 3,383 tok/s | 148.97 s | 10.0 / 10.7 |
| TP4 | 8,192 | 15 | 3,637 tok/s | 138.56 s | 10.0 / 10.6 |
| Independent TP2 servers | 2,048 | 15 | 4,707 tok/s | 107.06 s | 10.9 / 11.0 |
| Balanced pool of two TP2 replicas | 2,048 | 3 | 4,674 tok/s | 107.83 s | 63.4 / 61.4 |

Each pair used two distinct prompts totaling 504,003 tokens with 1,024 generated tokens each, temperature zero and low reasoning. The independent servers' combined rate uses the longer of their two waits. The client rates capture both replicas even when a server-side sampler could see only one. TP4 used an 8,192-token batch ceiling. The final pool used a 2,048-token ceiling and eight slots per replica. Cache reuse was local to a replica.

**The topology and speculation settings changed together.** A separate TP2 test on the same 252,001-token prompt with 256 generated tokens measured 12.4 tok/s with 15 drafts and 66.4 with three. Generated text differed. A TP4 run with three drafts is still needed to isolate topology at that depth.

## DeepSeek V4.1 Flash

These runs used [Pearcenator's TP4 Lab at Radiance 2.11](https://github.com/Pearcenator/RadianceTP4-Lab/tree/871d5a108c57b4567c498235166fddc50e244142) and the original **1214 V1 YOCO/RCO IQR-V4** weights. The 2.13 upstream presets target a different V2 checkpoint.

### From the first working system to the combined profile

The first disk-backed trial processed about 4,096 prompt tokens in 100 seconds before we stopped it. Keeping the 103 GiB Engram table in RAM made the 192 GiB host usable. The comparison below starts with that first completed RAM run. On the 256 GiB machine we could move more experts to the host, leaving more VRAM for active KV. The software, scheduling and checkpoint settings also changed.

| Measurement | First working profile | Combined profile |
| --- | ---: | ---: |
| Host RAM / expert pool | 192 / 44 GiB | 256 / 80 GiB |
| Active slots / saved checkpoints | 8 / 64 | 16 / 192 |
| Active KV allocation | 286,246 tokens | 4,194,362 tokens |
| Host prefix cache | 0.5 GiB | 16 GiB |
| Cold 16,000-token input | 2,741 tok/s | 4,986 tok/s |
| Warm repeat, TTFT | 137.2 ms | 143.9 ms |
| Cold 252,001-token retrieval | 2,831 tok/s | 5,295 tok/s |
| Retrieval TTFT | 89.018 s | 47.591 s |

The two warm requests both reused 15,984 tokens. The single-stream decode samples had different output lengths, so we omit a speedup for those runs. Retrieval and sustained generation are distinct workloads. The following controlled comparisons used 256 GiB RAM, 16 active slots, FP8 KV, 4,096-token chunks, an 80 GiB host pool, Engram in RAM and fixed three-token verification.

### Reducing pauses during prefill

We separated periodic saves from a smaller threshold for saving the reusable end of a conversation. With fewer periodic saves, more 4,096-token prefill chunks could skip upper layers. Edits deep in a long prompt can require more work from the previous checkpoint.

| Periodic interval | 252,001-token input | TTFT | Client decode | 16 reasoning streams, total | 16 code streams, total |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192, original policy | 3,421 tok/s | 73.67 s | 68.6 tok/s | 403.1 tok/s | 699.1 tok/s |
| 16,384, 2,048 tail threshold | 4,260 tok/s | 59.16 s | 70.0 tok/s | 401.8 tok/s | 705.8 tok/s |
| 32,768, 2,048 tail threshold | 5,031 tok/s | 50.09 s | 70.2 tok/s | 406.3 tok/s | 695.1 tok/s |

The long test used **one** request with 512 generated tokens. The 16-stream tests used short inputs. Reasoning rates average two passes of 512 generated tokens per stream. Code used 768 input and 1,024 output tokens per stream. The allocator reported 4,194,362 active KV tokens. These tests did not exercise 16 full contexts.

### Keeping conversations resumable

We varied the policy for saving shared system and tool prefixes, the number of saved checkpoints and the host attention cache on the same image. All profiles used the 32,768 interval and 2,048 tail threshold. Saved checkpoints persist across turns and do not increase the active slot count.

| Shared prefixes | Saved checkpoints | Host cache | Common tokens reused across 30 tool follow-ups | Old sessions hit | Four long replays | 56 returns | All 179 probes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 96 | 8 GiB | 58.23% | 0/12 | 84.97 s | 131.04 s | 469.82 s |
| On | 96 | 8 GiB | 87.05% | 0/12 | 85.63 s | 119.67 s | 463.20 s |
| On | 192 | 8 GiB | 87.05% | 12/12 | 60.57 s | 86.98 s | 423.10 s |
| On | 96 | 16 GiB | 87.05% | 0/12 | 2.13 s | 35.69 s | 371.25 s |
| On | 192 | 16 GiB | 87.05% | 12/12 | 2.18 s | 28.46 s | 363.46 s |

The last three columns sum individual first-token waits. The CSV names the five profiles Control, Shared, More snapshots, More host KV and Both in row order. The 56 returns comprised 30 tool follow-ups, 22 short returns after filling 108 sessions and four replays after filling one 252,001-token and five 224,000-token sessions. The full 179 include initial requests, fills and four intermediate touches. Each profile started fresh with no cache reset between phases.

Saving shared prefixes alone raised reuse from 112,192 to 167,728 of 192,672 common tool tokens. Extra checkpoints preserved older short sessions. More host cache kept the long attention histories available. Together they reduced first-token wait by **78.3% on returning requests** and **22.6% across the whole sequence**. These percentages describe one pass of a deliberately cache-sensitive workload.

## How many short requests should run together?

**The best limit depends on the work that arrives.** For an interactive service, look at first-token wait and time to completion. For a batch queue, measure completed output over the entire run. The rate during simultaneous decode can tell a different story.

The original short-prompt sweeps used simultaneous bursts with distinct synthetic inputs, temperature zero, 1,024 forced output tokens per request and no reused prompt tokens. One pass per cell. We checked the number of submitted and completed requests against the server counters and excluded a 24-client trial with two unrelated arrivals. Its replacement ran after we isolated the endpoint. Neither server restarted during those sweeps. We used separate processes for the later capacity tests. The [run data](concurrency.csv) includes exact token counts, sampled overlap, preemptions and elapsed time.

- **Clients** counts simultaneous arrivals. **Peak decoding** counts the most requests we observed generating together. Earlier requests can finish before later prompts reach their first token.
- **Per client** is the median output rate after first token. **Combined decode** counts only intervals with every client generating and no intervening prefill. We require at least one sampled second of full overlap.
- **End to end** is all output tokens divided by time from the first request starting to the final stream completing. All rates are in tokens/s. This measure includes queueing and prompt processing.
- These tests varied demand on fixed servers. Changing the configured slot limit can also change memory allocation and kernel behavior. An admission target can be applied before the server. Proving which value of `max-num-seqs` works best requires replaying identical arrivals at different settings.

### NemoChonk Nano, BF16 trunk with sharded index

Four R9700s, Radiance 2.10.1, 32 slots, MTP2, MXFP4 experts, streamed FP8 KV, one host mirror, low reasoning. The benchmark counts generated reasoning tokens. We used the original synthetic records and verified their hashes. The earlier mixed-weight profile distributes compute with a replicated index and has separate measurements.

#### 1,025 input tokens per request

| Clients | Median TTFT | Last TTFT | Median completion | Per client | Peak decoding | Full overlap | Combined decode | End to end |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.21 s | 0.21 s | 9.9 s | 105.5 | 1 | — | — | 103.4 |
| 4 | 0.83 s | 1.11 s | 13.9 s | 77.9 | 4 | 12.1 s | 308.1 | 285.7 |
| 8 | 2.39 s | 3.12 s | 18.1 s | 64.8 | 8 | 12.6 s | 509.8 | 418.5 |
| 16 | 3.53 s | 5.78 s | 24.8 s | 49.5 | 16 | 14.1 s | 796.7 | 627.2 |
| 24 | 7.57 s | 11.79 s | 34.5 s | 38.5 | 24 | 13.1 s | 986.3 | 684.7 |
| 32 | 11.10 s | 20.40 s | 44.7 s | 31.9 | 32 | 9.6 s | 1,106.6 | 689.6 |

At 16 clients the batch produced 627 tokens/s end to end. Moving from 24 to 32 clients bought only 0.7% more throughput while median completion rose from 34.5 to 44.7 seconds. For this workload 16 clients favor responsiveness and 24 capture almost all observed throughput.

#### About 8,192 input tokens per request

| Clients | Median TTFT | Last TTFT | Median completion | Per client | Peak decoding | Full overlap | Combined decode | End to end |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.44 s | 1.44 s | 11.4 s | 102.6 | 1 | — | — | 89.7 |
| 4 | 11.22 s | 15.42 s | 26.6 s | 66.5 | 4 | 7.1 s | 263.9 | 138.7 |
| 8 | 17.46 s | 18.78 s | 34.4 s | 59.4 | 8 | 11.1 s | 467.0 | 228.9 |
| 16 | 30.37 s | 41.51 s | 54.9 s | 41.9 | 15 | — | — | 268.5 |
| 32 | 77.60 s | 129.60 s | 109.0 s | 35.8 | 11 | — | — | 223.1 |

Of the tested batches, 16 arrivals gave the highest end-to-end rate. Only 15 were decoding together at the peak. With 32 arrivals that peak fell to 11, and median TTFT rose from 30.4 to 77.6 seconds. Eight clients kept median TTFT under 18 seconds and delivered 85% of the best observed end-to-end rate.

Two separate long requests each read 252,001 tokens and generated 1,024. Full overlap lasted 19.14 seconds at 88.9 tok/s combined with a last TTFT of 185.28 seconds. These were fixed-length tests, distinct from the earlier marker lookups.

### NemoChonk capacity trials

We compared independent cold prompts with the same BF16 trunk, MXFP4 experts, streamed FP8 KV, sharded index, shared host mirror and a 2,048-token prefill budget. We required all clients to advance during a common window without prefill. We also checked final usage counts, stream completion, cached input, preemptions and swap. These forced-length tests measure capacity and speed. They do not measure answer accuracy. The server sampled active tokens roughly twice per second.

**252k inputs.** On the 2.10.1 service the original pair generated only 1,024 tokens each. With eight 10,000-token replies, all eight started decoding, then the scheduler built a 262,145-column table near position 258,048. The selection kernel accepts at most 262,144. We backported the [2.12 block-table bound](https://github.com/unikiteam/Radiance-TP4/commit/45bdf760b6269c60f172a84ff5cad84107717569) to the test binary. This fix is also in the 2.13 source. A single 261,953-token prompt plus 128 generated tokens passed. The same eight-request workload then completed with ordinary scheduling and MTP2.

| Slots | Clients | Output each | Last TTFT | Input tok/s | Full overlap | Joint tok/s | End to end tok/s | Peak active tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 8 | 10,000 | 1140.29 s | 1,768 | 231.39 s | 276.0 | 55.7 | 2,082,962 |
| 48 | 48 | 4,096 | 4419.31 s | 2,737 | 151.60 s | 552.5 | 41.7 | 12,216,948 |

The eight streams generated between 30.4 and 41.8 tokens/s each during joint decode. The shortest active history at peak was 259,034 tokens. With 32 slots the service allocated 8,388,608 logical KV tokens. The measured peak excludes inactive cached prefixes.

**48 concurrent prompts.** We reserved 12,582,912 logical tokens and 48 checkpoints. The test binary used a scheduler change on top of 2.10.1 to separate prefill and decode. The trial used `RAD_NEMO_PREFILL_STEPS=8` with `prefill-interleave: 0` and `busy-prefill-chunk: "off"`, giving running prompts up to eight prefill chunks between decode turns. The environment variable belongs to the 2.10.1 experiment. The 2.13 scheduler handles streamed prefill separately and has yet to be benchmarked with this workload. We used 4,096 generated tokens per client and varied the opening and body of each prompt. The benchmark counted zero cached prompt tokens. The scheduler admitted exactly 48 requests. A separate arrival was cancelled in the queue without entering compute.

Every client advanced during the same 151.6 seconds. Their individual rates during joint generation ranged from 9.7 to 15.7 tokens/s. At the observed peak the smallest history held 253,577 tokens. Across the entire interval from first token to completion, the median client saw 1.6 tokens/s, including time waiting for the other prompts. The longest observed gap was 8.9 seconds. This is a batch capacity measurement. The test did not take all 48 histories to 262,144 tokens.

**8k inputs.** The 48-slot trial used the same scheduler settings as the 48-way long test. Each request generated 1,024 tokens.

| Slots | Clients | Output each | Last TTFT | Input tok/s | Full overlap | Joint tok/s | End to end tok/s | Peak active tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 8 | 1,024 | 11.24 s | 5,833 | 14.62 s | 478.3 | 282.8 | 72,775 |
| 48 | 48 | 1,024 | 68.82 s | 5,714 | 35.36 s | 1,216.4 | 452.4 | 438,172 |

At eight clients the 48-slot profile reached 478 tokens/s during overlap, compared with 467 on the original MTP2 service. At 48 arrivals it delivered 452 tokens/s end to end. The previous sweep on the original 32-slot server peaked at 268 tokens/s with 16 arrivals. These profiles differ in both scheduler settings and slot count.

**Excluded 64-slot trial.** A separate trial with speculation off completed the short burst and failed during the long one. A GPU memory test subsequently found errors. We excluded this configuration from the comparison. The failed run does not establish a 48-request ceiling.

### DeepSeek V4.1 Flash V1, 8k input tokens per request

Four R9700s, Radiance 2.11, 16 slots and 16 draft lanes, 32,768-token checkpoint interval, 192 snapshots, 16 GiB prefix cache. Thinking was disabled for the engineering prompts. The code and reasoning results in the earlier tests use different workloads.

| Clients | Median TTFT | Last TTFT | Median completion | Per client | Peak decoding | Full overlap | Combined decode | End to end |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.68 s | 1.68 s | 11.9 s | 100.4 | 1 | — | — | 86.3 |
| 2 | 4.25 s | 4.29 s | 18.0 s | 74.3 | 2 | 13.1 s | 149.5 | 111.3 |
| 4 | 9.88 s | 13.52 s | 27.5 s | 58.1 | 4 | 10.6 s | 234.1 | 140.2 |
| 8 | 27.23 s | 27.75 s | 48.4 s | 45.1 | 8 | 2.0 s | 332.7 | 162.6 |
| 12 | 21.47 s | 33.74 s | 60.8 s | 28.4 | 12 | 20.7 s | 373.6 | 190.7 |
| 16 | 26.43 s | 50.15 s | 73.0 s | 24.1 | 16 | 13.1 s | 469.4 | 204.2 |

Sixteen clients delivered the highest end-to-end rate we measured. Twelve clients achieved 93% of that rate, with the slowest client’s TTFT falling from 50.15 to 33.74 seconds and median completion from 73.0 to 60.8 seconds. Keep 16 server slots and 16 draft lanes for a throughput-oriented service. For lower latency, try admitting 8–12 active clients and measure queue time too. A single burst per setting cannot distinguish small differences from run variation.

### DeepSeek V4.1 Flash V1, 252k input tokens per request

We sent independent prompts to the same 16-slot server. Each request generated 8,192 tokens so that early requests could keep decoding while other prompts were processed. The [single-request reference](#throughput-table-method) used 512 output tokens, the same checkpoint interval and a smaller prefix cache. These are separate workloads.

| Arrivals | First TTFT | Last TTFT | Effective prefill | Peak decoders | Full overlap | Combined decode | End to end |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 65.85 s | 157.03 s | 3,210 | 2 | 38.3 s | 179.5 | 70.5 |
| 16 | 209.66 s | 2422.58 s | 1,664 | 4 | — | — | 50.9 |

The 252k pair overlapped for 38.3 seconds. The first client began receiving output after 65.85 seconds. When the second client reached its first token at 157.03 seconds, the first client had already generated about 4,800 tokens. A short generation limit can hide overlap even when both requests fit in memory.

**All 16 requests finished, with a peak of four simultaneous decoders.** The server admitted the full batch, processed 4,032,003 input tokens and generated 131,072 output tokens in 42 min 56 s. First-token waits ranged from 3 min 30 s to 40 min 23 s, with a median of 24 min 46 s. None of the requests reused cached input, and we saw no preemption or swap activity.

Both the client timestamps and the half-second scheduler samples showed the same peak. After the last prompt finished, the final four requests generated 5,785 tokens in 36.28 seconds of shared decode, or **159.4 tok/s combined**. This was an interval within the 16-request burst. The whole batch delivered **50.9 tok/s** end to end. The pair delivered **70.5 tok/s** end to end with the same per-request output budget.

Peak active computed tokens reached 1,248,702, about 30% of the 4,194,362-token allocation. Early requests finished while later prompts were still processing. The test did not fill the cache with 16 complete histories or establish a four-request memory limit. The 32-slot experiment below tested whether a different memory budget and scheduler could keep a larger batch decoding together.

### DeepSeek capacity trials

We used the same DeepSeek 4.1 Flash 1214 checkpoint and Radiance 2.11 image on four R9700s with 256 GB of host RAM. We increased sequence slots and draft lanes from 16 to 32, raised the expert host pool from 80 to 100 GiB, cut checkpoints from 192 to 32 and disabled the separate 16 GiB host prefix cache. Draft depth stayed at three. We set `prefill-interleave: 0` and retained 4,096-token chunks and the isolated prefill path. The scheduler still gave decoders turns between chunks. We disabled thinking and forced the output length.

The server allocated **8,118,674 KV tokens**. This covers 30 complete 262,144-token contexts and falls 7,790 tokens short of 31. Each of the 30 cold prompts in the long test used about 252,000 tokens, leaving room for 10,000 generated tokens per client. The scheduler counted no cache hits or preemptions. No additional swap use was observed during the measured bursts.

**8k inputs**

| Slots | Clients | Output each | Last TTFT | Input tok/s | Full overlap | Joint tok/s | End to end tok/s | Peak active tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 16 | 1,024 | 41.90 s | 3,129 | 35.81 s | 413.5 | 200.5 | 146,301 |
| 32 | 32 | 1,024 | 75.88 s | 3,455 | 44.54 s | 587.9 | 252.2 | 290,215 |

At the same 16 clients the last TTFT fell from 50.15 to 41.90 s, while end-to-end throughput went from 204 to 200 output tokens/s. At 32 clients the batch delivered 252 output tokens/s. This trades more waiting per client for greater throughput across a larger group.

**252k inputs**

| Slots | Clients | Output each | Last TTFT | Input tok/s | Full overlap | Joint tok/s | End to end tok/s | Peak active tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 30 | 10,000 | 3295.89 s | 2,294 | 586.94 s | 189.4 | 65.0 | 7,734,008 |

The burst processed 7,560,006 prompt tokens and 300,000 output tokens in 76.9 minutes. Every stream advanced during joint decode, at 4.1 to 7.8 tokens/s per stream. The smallest active history at peak held 254,890 tokens. Median TTFT was 29.3 minutes. From first token to completion, including the time spent waiting for other prompts, the median client saw 3.7 tokens/s.

The earlier 16-slot trial used 8,192 output tokens. Both the server settings and the output budget changed. These runs show what the complete configurations sustained. For repeated tool calls, consider the [separate prefix-reuse measurements](#keeping-conversations-resumable) before taking memory away from saved conversations.

### Flash-Next and Glimmer

- **Flash-Next** has a matched server-setting comparison. At 64 simultaneous 8,192-token inputs with 1,024 output tokens each, 32 → 64 slots improved end-to-end output from 451.4 to 475.2 tok/s. Median TTFT fell from 57.5 to 48.0 s, but median client decode fell from 16.2 to 12.3 tok/s. In the [mixed workload](#sharing-the-host-copy), short requests took much longer at 64 slots. Use 32 for mixed interactive traffic and consider 64 for dedicated short batches.
- **Glimmer** used eight slots per TP2 replica. Only two long clients were measured through the pool. The existing evidence supports the topology for that pair. The best slot count for shorter prompts remains open.

## Admitting short requests during long batches

We tested the long-request budget on four R9700s using patched versions of the deployed engines. The [mixed-traffic CSV](mixed-traffic.csv) lists each client count, timing window and the short probes sent at that load. The 2.13 port has separate host regression tests.

Each long client supplied about 252,000 tokens and requested 10,000 output tokens with EOS ignored. We kept earlier streams active while adding new clients. Each row measures simultaneous progress during the first 30 seconds of joint decode, excluding prefill and short probes. Short requests asked for a marker from the start of about 8k tokens. Each latency is a single time to first streamed token, including reasoning. We closed long streams deliberately after measuring overlap. The completed bursts appear in the capacity tables above.

### NemoChonk with a 48-slot pool

The 2.10.1 BF16/MXFP4 server kept 12,582,912 tokens of physical capacity, two draft tokens, 2,048-token prefill chunks and eight prefill steps between decode turns during bulk loading. We enabled experimental selective KV eviction. The 6,291,456-token admission budget allowed 24 full reservations. The threshold was 32,768 tokens with four slots reserved for shorter work.

| Long clients | Joint tok/s | Mean tok/s per client | Short TTFT during prefill | Short TTFT during decode |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 211.4 | 26.4 | 2.20 s | 3.05 s |
| 16 | 283.7 | 17.7 | 2.79 s | 5.25 s |
| 24 | 283.5 | 11.8 | 3.92 s | 6.59 s |
| 32 | 343.8 | 10.7 | 3.42 s | 8.66 s |
| 48 | 459.5 | 9.6 | — | — |

At 24 active and 24 queued, the short request bypassed the entire long queue. We then canceled 16 waiters and one active stream. The oldest remaining waiter started computing. For the last two rows the test harness released the long budget and slot reserve while retaining short-request scheduling. At 48 every slot was occupied. After we released one, a probe alongside the remaining 47 streams took 18.87 seconds to its first token. All nine probes returned their markers. There were no preemptions or additional swap usage.

The 48-client run peaked at 12,231,251 active tokens. It averaged 599.6 tok/s over 95 seconds and 667.4 tok/s after the first minute. The earlier 48-client burst averaged about 485 tok/s over its first 95 seconds and 651 tok/s in seconds 60–95. The ramp was faster in this trial. Different arrival patterns and intervening probes prevent attributing the difference solely to selective eviction.

### DeepSeek Flash with a 16-slot pool

The 2.11.0 server kept 4,194,362 tokens of physical capacity, 192 checkpoint slots and a 16 GiB prefix cache. We used isolated 4,096-token prefills with `prefill-interleave: 0`, draft depth three and thinking off. The admission budget was 2,097,152 tokens with the same threshold and short-slot reserve as NemoChonk.

| Long clients | Joint tok/s | Mean tok/s per client | Short TTFT during prefill | Short TTFT during decode |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 133.8 | 33.4 | 5.87 s | 2.72 s |
| 8 | 167.1 | 20.9 | 3.12 s | 2.86 s |

All four short probes returned their markers. With eight clients decoding and eight waiting, a short request passed the long queue. We canceled seven waiters, released an active stream and verified the remaining waiter started computing. All eight streams advanced in the 95-second overlap window, averaging 193.4 tok/s combined and 24.2 tok/s per client. After the first minute, joint decode reached 212.6 tok/s. There were no preemptions or additional swap usage.

For interactive traffic, start at 16 full reservations on NemoChonk (4,194,304 tokens) and eight on DeepSeek (2,097,152 tokens). NemoChonk's 16-client row was measured below a 24-reservation ceiling. It matched 24 for early total throughput and gave each client more tokens per second. A larger budget can make sense for offline work. The best budget depends on the traffic mix.

### Do excess requests wait?

We checked the deployed limits separately with 34k–37k input tokens and an output limit of 220,000 tokens per long request. This filled the reservation budget while physical KV and sequence slots were still available. We kept each waiting HTTP connection open, let an active request finish normally and checked that the waiting client received the correct answer.

| Model | Slots | Budget in tokens | First waiting request | Time queued | TTFT from submission | Short TTFT while queued |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NemoChonk Nano | 48 | 4,194,304 | 17th | 18.54 s | 28.35 s | 0.66 s |
| DeepSeek Flash | 16 | 2,097,152 | 9th | 79.48 s | 86.59 s | 2.30 s |

Both waiting clients received HTTP 200 on their original connections, with no scheduler preemption. The short arithmetic prompts were 28 tokens for NemoChonk and 18 for DeepSeek. Each timing is a single observation. We closed the remaining synthetic load streams after checking the answers.

Both services treat histories of at least 32,768 tokens as long and leave four slots available for shorter requests. The long budget controls which requests start. The separate server limit of 1,024 running and waiting choices still applies, as do client and proxy timeouts.

## Repeating the comparisons on 2.13

Use one 2.13 build for each matched control and candidate, keep the same weight file, and record precision, memory limits, slot count and draft depth. Start each independent case cold except for the explicit return tests. Verify input and output lengths, compare retrieved markers and check for cache hits, preemptions and swap. Record how long all decoders overlapped before quoting a simultaneous rate. Retain the failed probes and run multiple repetitions before choosing a default.
