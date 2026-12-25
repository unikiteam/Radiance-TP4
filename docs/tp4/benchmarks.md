# Four R9700s under concurrent load

**Historical GPU results.** These measurements come from the builds that motivated the Radiance 2.13 port. GPU validation of the port is a separate step. Each section identifies the original code and the control used for that particular experiment.

| Model | Question | Observed result |
| --- | --- | --- |
| [Qwen3.8 Flash-Next](#qwen38-flash-next) | Can 16 independent requests each use 262,000 tokens? | Sharing the 48 GiB host store let all 16 finish without preemption. The private control preempted after reaching 13 simultaneous decoders. |
| [NemoChonk Nano](#nemochonk-nano) | Can four ranks split sparse selection? | On the Q8 long pair, distributing the work raised decode from 68.1 to 97.4 tok/s per request. |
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

The [README comparison](../../README.md#single-request-and-concurrent-throughput) draws on [14 historical runs](throughput.csv). Each CSV row is a single burst. It records the total input count across all prompts, the output length per client and the longest first-token wait. For each profile and prompt size we chose the largest group with observed simultaneous decode, or the largest measured client batch for the Glimmer pool. A dash in the README means we did not record that combination. The largest observed group is a lower bound on capacity.

- **Effective prefill** uses all input tokens divided by the last TTFT. This includes admission time and any overlapping generation. A larger batch can have lower effective prefill and higher total decode.
- **Single-client decode** uses output tokens after the first divided by elapsed time from the first streamed reasoning or content token to completion. The CSV calls this `client`. On Flash-Next this gives 163.1 tok/s at 252k. Sampling only the steady decode phase of that same request gave 165.2 tok/s.
- **Combined decode** uses samples in which all clients decoded together without prefill (`full_overlap`). The CSV includes the sampled duration. For Glimmer, the two client rates were 63.42 and 61.37 tok/s. Their sum (`sum_of_client_rates`) approximates combined throughput. We lack a joint device sample across both replicas.

| Profile | Single request | Concurrent run |
| --- | --- | --- |
| Flash-Next | 32 slots, 12 contexts reserved, 1,024 output tokens | 64 slots, 16 contexts reserved. 1,024 output tokens at 8k, 10,000 at 252k. Both profiles used a shared 48 GiB host store. |
| NemoChonk mixed | MTP2, distributed scoring, replicated index | Same configuration. Eight requests each generated 1,024 tokens. |
| NemoChonk BF16 trunk | — | Sharded index, shared FP8 mirror. All 32 generated together for 13.69 s with 1,025 input tokens each. |
| Glimmer 30B | One TP2 replica, 8,192-token batch ceiling, 256 output tokens | Two TP2 replicas, 2,048-token ceiling, 1,024 output tokens each. Both tests used three drafts. |
| DeepSeek V4.1 Flash V1 | 1,536 output tokens for code and 512 at 252k | 16 code requests with 1,024 output tokens each. Both tests used the 32,768 checkpoint interval with a 2,048-token tail threshold, before the larger prefix-cache experiment. |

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

The larger setup traded latency for capacity. All 32 requests with 1,025 input and 1,024 output tokens decoded together for 13.69 s at 33.0 tok/s each. With 32,769 input tokens each, all 32 finished in 530 s and at most six decoded together. **The 8.39M-token allocation was never filled with 32 long prompts.**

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

## Repeating the comparisons on 2.13

Use one 2.13 build for each matched control and candidate, keep the same weight file, and record precision, memory limits, slot count and draft depth. Start each independent case cold except for the explicit return tests. Verify input and output lengths, compare retrieved markers and check for cache hits, preemptions and swap. Record how long all decoders overlapped before quoting a simultaneous rate. Retain the failed probes and run multiple repetitions before choosing a default.
