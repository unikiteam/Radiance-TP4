# Interactive TP4 profiles on Radiance 2.13

Two four-card hosts ran the same synthetic workloads before and after the upgrade. Each has four Radeon AI PRO R9700s at 210 W per GPU with PCIe 5.0 ×16 links. Both profiles use exact TP4 transfers, FP8 attention KV, 262,144 tokens per request, four reserved short-request slots and a 1,024-choice queue limit. The earlier capacity sweeps used different settings.

Rates are tokens per second. Each request generated 512 tokens. Single-request decode excludes time to first token. For concurrent requests, prefill is total input divided by time to the last first token. Decode is the combined rate while every stream was decoding at once. The last column includes all prefill and decode time. Prompt targets are 8,192, 65,536 and 252,000 tokens, with up to one token of template rounding. Both paired tables use uncached prompts. Neither server preempted a request.

Each row represents one paired trial. The seeds match within each pair. The previous engines had been running for over a day. The 2.13 measurements started on freshly loaded engines, with functional checks before the timed runs. Changes include both software and configuration. Draft acceptance varies with the generated text.

## NemoChonk Nano, native BF16 trunk with MXFP4 experts

Each column shows 2.10.1 → 2.13.0.

| Clients × input | Prefill | First token, last client | Decode | Output over whole run |
| --- | ---: | ---: | ---: | ---: |
| 1 × 8,192 | 5,865 → 10,756 | 1.40 → 0.76 s | 96.6 → 139.3 | 76.6 → 115.6 |
| 1 × 65,536 | 5,196 → 10,911 | 12.61 → 6.01 s | 76.1 → 136.4 | 26.5 → 52.5 |
| 8 × 8,192 | 4,857 → 10,007 | 13.50 → 6.55 s | 453.1 → 646.7 | 185.7 → 323.6 |
| 16 × 8,192 | 4,535 → 9,742 | 28.90 → 13.46 s | 695.5 → 855.6 | 211.3 → 372.1 |
| 1 × 252,000 | 3,420 → 10,385 | 73.68 → 24.27 s | 57.4 → 99.6 | 6.2 → 17.4 |

With 128 GiB of RAM, the [interactive profile](../../configs/concurrency/nemo-interactive.yaml) keeps 48 scheduler slots and limits long histories to 4,194,304 tokens. A 5,767,168-token host mirror replaces the original 12,582,912-token capacity setting. This leaves 1,572,864 tokens above the long-history budget. All ranks share one backing copy but each has a private 1,572,864-token GPU ring.

For this workload, replicating the index and splitting prefill rows across the four GPUs was faster than sharding index keys. The tuned 2.13 server with the existing kernels reached 9,353 tokens/s and 26.94 s to first token at 252k. One-pass selection on one-token pages improves the longest prompts. A tiled search for free KV slots removes a separate bottleneck when the working set spills beyond the device ring. Both kernel switches are opt-in.

## DeepSeek V4.1 Flash 1214 V1, YOCO U2Fast

Each column shows 2.11.0 → 2.13.0.

| Clients × input | Prefill | First token, last client | Decode | Output over whole run |
| --- | ---: | ---: | ---: | ---: |
| 1 × 8,192 | 4,947 → 4,510 | 1.66 → 1.82 s | 92.4 → 88.3 | 71.3 → 67.3 |
| 1 × 65,536 | 5,794 → 6,388 | 11.31 → 10.26 s | 101.2 → 88.9 | 31.3 → 32.0 |
| 8 × 8,192 | 3,491 → 3,838 | 18.78 → 17.08 s | 280.3 → 301.9 | 121.8 → 132.5 |
| 16 × 8,192 | 3,469 → 3,859 | 37.78 → 33.97 s | 396.6 → 427.8 | 139.5 → 154.8 |
| 1 × 252,000 | 5,051 → 5,374 | 49.89 → 46.89 s | 75.5 → 77.3 | 9.0 → 9.6 |

With 256 GiB of RAM, the [V1 profile](../../configs/concurrency/deepseek-v1.yaml) has 16 slots and a 2,097,152-token long-history budget. We used adaptive expert placement, overlapped prefill reductions and retained 192 checkpoint slots and a 16 GiB prefix cache. Promoting experts earlier added single-request latency.

There is a single-client tradeoff. A warm rerun with fresh prompts reached 5,321 prefill and 92.8 decode at 8k, 6,414 and 92.0 at 65k, and 5,383 and 74.4 at 252k. The 65k decode rate still trailed the previous engine.

## Concurrent long histories

Each synthetic input had about 252,000 tokens. We started half of the long streams together, measured their joint decode, then added the rest while the first half kept generating. Time to joint decode starts when each new group arrives and ends when every client is decoding. The joint windows lasted 32 and 35 seconds. Every stream advanced. We then closed the synthetic streams. The short verification requests ran to completion.

| Profile | Long clients | Added | Seconds to joint decode | Aggregate decode | Slowest client | Short probe TTFT during decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano, tuned 2.13 before new kernels | 8 | 8 | 386.5 | 90.8 | 9.5 | 2.71 s |
| Nano, tuned 2.13 before new kernels | 16 | 8 | 516.2 | 535.6 | 30.6 | 2.66 s |
| Nano, selector and KV lookup | 8 | 8 | 248.0 | 434.2 | 47.2 | 1.07 s |
| Nano, selector and KV lookup | 16 | 8 | 261.1 | 607.6 | 34.0 | 1.13 s |
| Nano, plus decode row sharding | 8 | 8 | 247.4 | 467.5 | 52.6 | 1.04 s |
| Nano, plus decode row sharding | 16 | 8 | 258.6 | 729.2 | 39.8 | 1.11 s |
| DeepSeek, adaptive placement and prefill overlap | 4 | 4 | 231.7 | 145.1 | 33.7 | 2.66 s |
| DeepSeek, adaptive placement and prefill overlap | 8 | 4 | 261.0 | 171.3 | 19.6 | 2.84 s |

In the eight-client Nano profile before the new kernels, KV slot lookup and placement accounted for 77% of measured operation time. The profiler inserts barriers, so the table uses separate runs with profiling disabled. The long-history tests used a common record corpus with run-specific identifiers. The final two Nano variants shared the same identifiers. Decode row sharding reduced the 16-client step time from 55.65 to 47.07 ms. Output rate also depends on how many speculative tokens the model accepts.

## Cache reuse and queueing

In a separate A → B → A prefix test, both servers reused 32,768 of 32,801 input tokens on the final request. Each reproduced its own first answer token for token. Time to first token on replay was 40 ms on Nano and 137 ms on DeepSeek. When a 65k prefill joined a running Nano decoder, its longest observed pause fell from 3.39 s to 0.39 s.

We also checked retrieval after spilling beyond the 1,572,864-token GPU ring. Seven independent Nano streams were decoding with 1,767,294 tokens already computed. Two additional uncached prompts, sent one at a time, had 209,065 and 210,072 tokens. Both returned the correct verification code from the start of the prompt.

The admission test was separate. We reserved most of each context with a large output limit on roughly 35k-token prompts, then submitted one extra long request. It had to remain queued at zero computed tokens, start after another request completed normally, and return a verified answer on the original connection. Short requests could bypass the waiting long request.

| Server | Long requests running | Extra request waited | Short probe TTFT | Extra request result |
| --- | ---: | ---: | ---: | --- |
| Nano | 16 | 13.05 s | 0.76 s | HTTP 200, verified answer |
| DeepSeek | 8 | 74.43 s | 4.15 s | HTTP 200, verified answer |

These waits depend on how much work was already running when the extra request arrived. They demonstrate queue behavior under the reservation limit. The limit on total running and waiting choices remains separate.
