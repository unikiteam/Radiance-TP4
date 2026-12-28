# Radiance-TP4

**Long-context inference for concurrent users on four AMD Radeon AI PRO R9700s.**

With 252,000 input tokens per request, we measured **48 simultaneous NemoChonk decoders** and **30 simultaneous DeepSeek decoders** in separate capacity tests. For interactive traffic we [reserve space for shorter requests](#how-many-long-requests-should-run-together) and queue excess long requests.

[Benchmarks](docs/tp4/benchmarks.md) · [Measurements (CSV)](docs/tp4/benchmarks.csv) · [Profiles and switches](docs/tp4/profiles.md) · [Benchmark client](tools/tp4/README.md) · [Upstream README](README-TP4-LAB.md)

> **Development build.** This is an independent fork of [Pearcenator's RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab/tree/b4ce93488b69ee12ebeb63b8953541ff4298d0b9), based on Radiance 2.13.0, plugin ABI 53. Our work is on `develop`. We tested the [2.13 interactive profiles](docs/tp4/interactive-213.md) on two four-card hosts running NemoChonk Nano and DeepSeek V4.1 Flash. The maximum-capacity results below come from earlier builds. Build the engine and its plugins together.

## Interactive serving on 2.13

With 252,000 input tokens, the NemoChonk profile reached about **10,400 prefill tokens/s**, up from 3,420. DeepSeek Flash reached **5,374**, up from 5,051. See the [paired comparison](docs/tp4/interactive-213.md) for time to first token, decode rates, concurrency and the DeepSeek single-client tradeoff.

## Single request and concurrent throughput

The following results come from earlier builds. Each row compares a single request with the largest completed batch in which all clients decoded together at that input length (except †). All NemoChonk Nano results use the **native BF16 trunk with MXFP4 experts**. Rates are in **tokens/s**. TTFT is time to first token. **Last TTFT** is the longest wait in the batch.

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

**Total prefill** divides all input tokens by the last TTFT, including queueing. **Total decode** is the combined rate while every client was generating. Single and batch runs can differ in slot count, scheduling and output length. A dash means no matching measurement. † Glimmer used two TP2 replicas. We summed their client rates because the sampler saw only one replica.

The capacity tests traded latency for throughput. With **48 NemoChonk** requests, the last client waited **73.7 minutes** for its first token. With **30 DeepSeek** requests, it waited **54.9 minutes**. That DeepSeek run used 32 slots and moved memory from prefix reuse to active requests. [Run details](docs/tp4/benchmarks.md#throughput-table-method) · [Burst measurements](docs/tp4/throughput.csv)

## How many long requests should run together?

We budget long requests separately so short requests can still use the full slot count. Each full reservation covers 262,144 tokens including output. When the budget fills, excess long requests wait and short requests can pass them. The separate limit of 1,024 running and waiting choices still applies.

| Interactive setup | Slots | Budget (tokens) | Full reservations | Joint decode | Per client | Short TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NemoChonk Nano | 48 | 4,194,304 | **16** | 283.7 tok/s | 17.7 tok/s | 5.25 s |
| DeepSeek Flash | 16 | 2,097,152 | **8** | 167.1 tok/s | 20.9 tok/s | 2.86 s |

The table pairs each deployed budget with a benchmark at that client count. We measured the first 30 seconds of joint decode on independent 252k prompts, then sent one 8k prompt to measure **short TTFT**. We tested NemoChonk with a ceiling of 24 long requests. Going from 16 to 24 barely changed throughput (283.7 to 283.5 tok/s) and increased short TTFT from 5.25 to 6.59 seconds.

**Longer decode windows.** With the budget lifted for 48 clients, NemoChonk averaged **599.6 tok/s** over 95 seconds and **667.4 tok/s** after the first minute. At eight clients DeepSeek averaged **193.4** and **212.6 tok/s** over the same windows. We closed the streams after measurement. The first table reports completed batches.

In a separate queue test, the 17th NemoChonk request waited **18.54 s** and the ninth DeepSeek request waited **79.48 s**. Each started when an active request finished and returned the correct answer on the original connection. [Mixed workloads and queue checks](docs/tp4/benchmarks.md#admitting-short-requests-during-long-batches) · [Timing data](docs/tp4/mixed-traffic.csv)

## Before and after

All measurements used four 32 GB R9700 cards. Each comparison holds the workload fixed **within that row**. “Last TTFT” means time to the first streamed reasoning or content token on the slower request. The input rates include waiting and any overlapping generation.

| Model and workload | Before | After | What changed |
| --- | --- | --- | --- |
| [Qwen3.8 Flash-Next](docs/tp4/benchmarks.md#qwen38-flash-next) · 12 × 262k tokens | Original Radiance reached 5 simultaneous decoders before preemption | **12/12 finished** at 79.9 tok/s each during overlap | Window residency with a 48 GiB host store and GPU space reserved for the index |
| Flash-Next · 16 × 262k tokens | Private 48 GiB store reached 13 simultaneous decoders before preemption | **16/16 finished**, 4.13M active tokens, **49.9 tok/s each** during overlap | One host copy per pair of ranks, same 48 GiB budget and 32 slots |
| [NemoChonk Nano](docs/tp4/benchmarks.md#distributing-storage) · 2 × 252k lookups | 8 slots · 2.10M KV tokens · 105.1 s last TTFT | 32 slots · **8.39M KV tokens** · 153.5 s last TTFT | Sharded the index and shared one FP8 host copy. Both configurations retrieved both markers. |
| [Muse Glimmer 1.5 30B](docs/tp4/benchmarks.md#muse-glimmer-15-30b) · 2 × 252k inputs | 3,383 input tok/s · 148.97 s last TTFT · 10.0 / 10.7 client tok/s | **4,674 input tok/s** · **107.83 s** · **63.4 / 61.4 client tok/s** | One TP4 model with 15 drafts → two balanced TP2 replicas with 3 drafts and a smaller batch ceiling |
| [DeepSeek V4.1 Flash V1](docs/tp4/benchmarks.md#deepseek-v41-flash) · 1 × 252k input | 3,421 input tok/s · 73.67 s TTFT · 68.6 tok/s | **5,031 input tok/s** · **50.09 s** · **70.2 tok/s** | Periodic saves every 8,192 → 32,768 tokens, plus a separate 2,048-token tail threshold |
| DeepSeek · 56 returns, including 30 tool follow-ups | 131.04 s summed TTFT · 58.23% of common tokens reused on tool follow-ups | **28.46 s** summed TTFT · **87.05%** reused on tool follow-ups | Shared-prefix checkpoints, 96 → 192 snapshots, 8 → 16 GiB host prefix cache |

These are synthetic trials, mostly single passes. The models, tokenizers, runtimes and precision settings differ. The [full report](docs/tp4/benchmarks.md) separates individual changes, identifies the original checkpoints and records tradeoffs. For example, increasing Flash-Next from 32 to 64 slots let more short requests decode together, but nearly doubled median short-request completion time in one mixed workload.

## What we changed

### Flash-Next · spend host RAM once per KV head

At TP4, two ranks carry each of the model's two KV heads. In the original RadianceMemory experiment we reserved space for the index keys independently and stored one copy of each replicated head. Twelve long requests then fit with a 24 GiB host store, down from 48 GiB.

Radiance 2.13 already budgets for index groups that must stay on the GPU. We adapted our replica-sharing idea to its [streaming implementation](docs/KV-STREAMING.md). Each pair shares a host mirror. Each GPU keeps its own ring and lookup tables. The writer waits for the readers and publishes its writes before peers proceed. We also brought over optional FP16 recurrent state. **The new profile uses INT8 KV with scales and BF16 block keys.** The original 48 GiB figure used FP8 KV, INT8 block keys and a different offload policy.

### NemoChonk Nano · share the cache across four GPUs

We use two draft tokens and streamed FP8 KV for the 48-slot runs. Each GPU stores index keys for one quarter of the token positions. The four GPUs merge their local candidates by score and share one copy of the KV history in host RAM.

The [48-client burst](docs/tp4/benchmarks.md#nemochonk-capacity-trials) held **12.22 million active tokens**. In the [later trial](docs/tp4/benchmarks.md#nemochonk-with-a-48-slot-pool), we kept unaffected KV entries on the GPU when new prompts arrived. Over the first 95 seconds of joint decode, throughput rose from 485 to 599.6 tok/s. The arrival pattern also changed, so the trial cannot isolate the effect of KV reuse.

### Glimmer · choose the right parallelism

Our first TP4 patch kept quantization groups intact when the feed-forward width split unevenly. Upstream now handles this generically. We ship both the TP4 control and a balanced pair of TP2 replicas. Reducing the draft depth on a single TP2 replica also mattered. In an isolated test it moved decode from 12.4 to 66.4 tok/s. The pool gives each replica its own prefix cache.

### DeepSeek · save useful conversation boundaries

We kept the 103 GiB Engram lookup table in host RAM to avoid repeated disk reads. Moving from the first working 192 GiB system to the tuned 256 GiB system raised active KV capacity from **286,246 to 4,194,362 tokens**. A cold 252k retrieval went from **89.02 to 47.59 seconds** to first token. [That comparison](docs/tp4/benchmarks.md#from-the-first-working-system-to-the-combined-profile) includes hardware and software changes. We tested 16 simultaneous short streams and a single long retrieval separately.

We isolate eligible long prefill chunks and give active decoders a turn between chunks. We save the reusable end of a conversation independently of the periodic checkpoint interval. We also recognize shared system and tool prefixes, favor checkpoints needed by queued requests, and measure how many tokens returning requests actually reuse.

The shared-prefix option now works across compatible architectures. It recognizes DeepSeek, ChatML and instruction markers and can learn a fork from observed tokens. A hint can request a snapshot. Only the normal cache lookup can authorize reuse. [Configuration and metrics](docs/tp4/profiles.md#deepseek-and-shared-prefixes) explain the controls.

## Try it locally

Build on Linux with ROCm, CMake, Ninja and a C++20 compiler. The [upstream instructions](README-TP4-LAB.md#build-from-source) cover prerequisites. Use this checkout for the build.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=ON
cmake --build build -j4
export RADIANCE_HOME="$PWD/build/radiance_home"
for profile in configs/concurrency/*.yaml; do
  build/bin/radiance --config "$profile" --check || exit 1
done
```

Choose a [profile](docs/tp4/profiles.md), supply the matching weights and edit the model paths. All examples bind to loopback. The configuration check validates the YAML and options. Loading the model, checking the GPU results and measuring performance are separate steps.

```sh
# Example using two independent Glimmer replicas
build/bin/radiance --config configs/concurrency/glimmer-pool.yaml
```

From another terminal, preview a two-client test. Add `--run` to send requests.

```sh
python3 tools/tp4/bench.py --model glimmer --seed 23 \
  --concurrency 2 --prompt-tokens 8192 --max-tokens 256
```

For CPU regression tests on Linux, run `tools/tp4/check-host.sh`. The [GPU verification steps](docs/tp4/profiles.md#validating-a-build) cover writer ownership, cross-card communication and checks on generated output.

## Thanks and credit

- **Deadcode and the [Radiance contributors](https://codeberg.org/StillDeadcode/radiance)** built the engine, native model format, ROCm kernels, scheduler and checkpoint machinery. **C_Tamas** contributed the original [KV streaming](docs/KV-STREAMING.md) work. **jintakhan** contributed BF16 and FP8-DS streaming for Mistral's sparse attention.
- **[Pearcenator](https://github.com/Pearcenator/RadianceTP4-Lab)** provided the four-R9700 integration base, model presets, quantization work and performance experiments that made this comparison possible. [TP4 Lab's results](TP4-LAB.md) belong to that project. Their [DeepSeek V1 conversion](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD/tree/a6172de2f68768f8f8e53e359940e6ed6864fea9) was the basis for our DeepSeek trials.
- **[Code000-211](https://github.com/Code000-211/RadianceMemory)** developed the window-residency approach behind our original Flash-Next tests. We adapted [orca's FP16 state change](https://github.com/Code000-211/RadianceMemory/commit/ff099558b239647f4a69b45f7ff4246e0996832f). The older experiments also used RadianceMemory's INT8 block keys.
- **[hazyumps](https://codeberg.org/hazyumps/radiance)** supplied the starting tree for our Nano and Glimmer experiments. The inherited Nano code also draws on **[Gostar](https://github.com/constantix/radiance-nemochonk)** and **[NemoArch](https://github.com/Code000-211/NemoArch)**. Thanks to **[1337Hero](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance)** and **[Danielkgr](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-Radiance)** for the model conversions used in those trials.

See [NOTICE](NOTICE) for contributor and third-party credits and [LICENSE](LICENSE) for Apache 2.0 terms. Model weights are distributed separately under their own licenses.
