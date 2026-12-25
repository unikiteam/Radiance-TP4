# Radiance-TP4

**Long-context inference for concurrent users on four AMD Radeon AI PRO R9700s.**

How many people can work with a quarter-million tokens each before the server starts evicting their conversations? How long does an agent wait when it comes back with a tool result? Those are the questions behind this fork.

On our earlier Flash-Next build, **16 independent requests each read 252,000 tokens and generated 10,000 more**. All 16 decoded together for 71.6 seconds at 798.5 tokens/s combined. The key change was storing each replicated KV head once in host RAM.

[Benchmarks](docs/tp4/benchmarks.md) · [Measurements (CSV)](docs/tp4/benchmarks.csv) · [Profiles and switches](docs/tp4/profiles.md) · [Benchmark client](tools/tp4/README.md) · [Upstream README](README-TP4-LAB.md)

> **Development build.** This is an independent fork of [Pearcenator's RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab/tree/9b379fcdd5d91b0933b4d4bcacc3db29873b0919), based on Radiance 2.13.0, plugin ABI 53. Our work is on `develop`. The GPU numbers below come from the earlier builds that motivated these ports. The combined 2.13 code still needs a four-card validation run. Build the engine and its plugins together.

## Single request and concurrent throughput

Four R9700s, earlier builds. **1×** is one request. **Clients** is the largest tested batch for which we measured everyone decoding together at that input length, with one exception marked †. Prefill and decode are in **tokens/s**. TTFT is time to first token. The last column shows how long the slowest client waited.

| Model | Input | 1× prefill | 1× decode | TTFT | Clients | Total prefill | Total decode | Last TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash-Next | 8k | 6,962 | 189.5 | 1.18 s | **64** | 5,146 | **1,401.9** | 101.89 s |
| Flash-Next | 252k | 6,452 | 163.1 | 39.06 s | **16** | 5,311 | **797.8** | 759.12 s |
| NemoChonk mixed | 8k | 7,238 | 126.0 | 1.13 s | **8** | 5,830 | **549.4** | 11.24 s |
| NemoChonk mixed | 252k | — | — | — | **8** | 5,486 | **327.8** | 367.50 s |
| NemoChonk BF16 | 1k | 4,860 | 105.5 | 0.21 s | **32** | 1,608 | **1,106.6** | 20.40 s |
| NemoChonk BF16 | 8k | 5,701 | 102.6 | 1.44 s | **48** | 5,714 | **1,216.4** | 68.82 s |
| NemoChonk BF16 | 252k | 3,020 | 52.5 | 83.43 s | **48** | 2,737 | **552.5** | 4419.31 s |
| Glimmer 30B | 8k | 3,491 | 79.2 | 2.35 s | — | — | — | — |
| Glimmer 30B | 252k | 2,282 | 66.4 | 110.44 s | **2** | 4,674 | **124.8**† | 107.83 s |
| DeepSeek Flash | 768 | 1,926 | 144.2 | 0.40 s | **16** | 1,575 | **695.1** | 7.80 s |
| DeepSeek Flash | 8k | 4,879 | 100.4 | 1.68 s | **32** | 3,455 | **587.9** | 75.88 s |
| DeepSeek Flash | 252k | 5,031 | 70.2 | 50.09 s | **30** | 2,294 | **189.4** | 3295.89 s |

Single and concurrent columns can use different slot counts, scheduling and output budgets. Input is rounded per request. A dash means we have no matching run. **Total prefill** divides all input tokens by the last TTFT, including queueing. **Total decode** counts output while all clients were generating together. † Glimmer used two TP2 replicas. Its 124.8 tok/s sums the two client rates because the sampler saw only one replica.

**NemoChonk BF16.** The 8k and 252k batches used 48 slots, two draft tokens and a fix for a crash near 258k. The 252k batch held **12,216,948 active tokens**. At that load the last request waited 73.7 minutes for its first token. [Capacity trials and tradeoffs](docs/tp4/benchmarks.md#nemochonk-capacity-trials)

**DeepSeek at 252k.** The original 16-slot profile peaked at four simultaneous decoders. In the 32-slot trial, **all 30 long clients decoded together** for 586.9 seconds. The last request waited 54.9 minutes for its first token. This profile moved memory from prefix reuse to active requests. [Results and cache tradeoff](docs/tp4/benchmarks.md#deepseek-capacity-trials)

Flash-Next used 32 slots for single requests and 64 for batches. NemoChonk split computation in the mixed runs and split index storage in the BF16 runs. DeepSeek used code prompts at 768 tokens and synthetic engineering records at 8k and 252k. [Run details](docs/tp4/benchmarks.md#throughput-table-method) · [Exact measurements](docs/tp4/throughput.csv)

## Before and after

All measurements used four 32 GB R9700 cards. Each comparison holds the workload fixed **within that row**. “Last TTFT” means time to the first streamed reasoning or content token on the slower request. The input rates include waiting and any overlapping generation.

| Model and workload | Before | After | What changed |
| --- | --- | --- | --- |
| [Qwen3.8 Flash-Next](docs/tp4/benchmarks.md#qwen38-flash-next) · 12 × 262k tokens | Original Radiance reached 5 simultaneous decoders before preemption | **12/12 finished** at 79.9 tok/s each during overlap | Window residency with a 48 GiB host store and GPU space reserved for the index |
| Flash-Next · 16 × 262k tokens | Private 48 GiB store reached 13 simultaneous decoders before preemption | **16/16 finished**, 4.13M active tokens, **49.9 tok/s each** during overlap | One host copy per pair of ranks, same 48 GiB budget and 32 slots |
| [NemoChonk Nano Q8](docs/tp4/benchmarks.md#nemochonk-nano) · 2 × 252k inputs | 4,144 input tok/s · 121.62 s last TTFT · 60.0 tok/s each | **5,791 input tok/s** · **87.03 s** · **97.4 tok/s each** | Optimized exact top-k, then distributed scoring and selection across TP4 |
| [Muse Glimmer 1.5 30B](docs/tp4/benchmarks.md#muse-glimmer-15-30b) · 2 × 252k inputs | 3,383 input tok/s · 148.97 s last TTFT · 10.0 / 10.7 client tok/s | **4,674 input tok/s** · **107.83 s** · **63.4 / 61.4 client tok/s** | One TP4 model with 15 drafts → two balanced TP2 replicas with 3 drafts and a smaller batch ceiling |
| [DeepSeek V4.1 Flash V1](docs/tp4/benchmarks.md#deepseek-v41-flash) · 1 × 252k input | 3,421 input tok/s · 73.67 s TTFT · 68.6 tok/s | **5,031 input tok/s** · **50.09 s** · **70.2 tok/s** | Periodic saves every 8,192 → 32,768 tokens, plus a separate 2,048-token tail threshold |
| DeepSeek · 56 returns, including 30 tool follow-ups | 131.04 s summed TTFT · 58.23% of common tokens reused on tool follow-ups | **28.46 s** summed TTFT · **87.05%** reused on tool follow-ups | Shared-prefix checkpoints, 96 → 192 snapshots, 8 → 16 GiB host prefix cache |

These are synthetic trials, mostly single passes. The models, tokenizers, runtimes and precision settings differ. The [full report](docs/tp4/benchmarks.md) separates individual changes, identifies the original checkpoints and records tradeoffs. For example, increasing Flash-Next from 32 to 64 slots let more short requests decode together, but nearly doubled median short-request completion time in one mixed workload.

## What we changed

### Flash-Next · spend host RAM once per KV head

At TP4, two ranks carry each of the model's two KV heads. In the original RadianceMemory experiment we reserved space for the index keys independently and stored one copy of each replicated head. Twelve long requests then fit with a 24 GiB host store, down from 48 GiB.

Radiance 2.13 already budgets for index groups that must stay on the GPU. We adapted our replica-sharing idea to its [streaming implementation](docs/KV-STREAMING.md). Each pair shares a host mirror. Each GPU keeps its own ring and lookup tables. The writer waits for the readers and publishes its writes before peers proceed. We also brought over optional FP16 recurrent state. **The new profile uses INT8 KV with scales and BF16 block keys.** The original 48 GiB figure used FP8 KV, INT8 block keys and a different offload policy.

### NemoChonk Nano · split the sparse attention work

Profiling the original long-prompt pair showed sparse scoring and selection consuming most of the GPU operator time near 252k. Grouping query rows by sequence let them share key loads and took the original BF16 retrieval pair from 2,075 to 4,166 input tok/s. We then reduced the work needed for exact top-k and divided scoring and candidate selection across GPUs. The Q8 pair reached 68.1 tok/s per request after the selector change and 97.4 after distribution.

The port reuses 2.13's optimized scoring and exact selection kernels. With `RAD_NEMO_DISTRIBUTED=1`, eligible long prefills split query rows across ranks while decode splits the range of keys. Each rank keeps its own index. The capacity path distributes index keys by token position and lets four ranks share one FP8 host mirror. The earlier BF16-trunk run allocated **8.39M KV tokens** and verified 32 simultaneous short decoders plus two 252k lookups. A separate pair of 252k prompts with 1,024 forced output tokens each reached 88.9 combined decode tokens/s. We did not fill 32 full contexts. In that run the extra capacity increased long-prompt latency.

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
- **[Pearcenator](https://github.com/Pearcenator/RadianceTP4-Lab)** provided the four-R9700 integration base, model presets, quantization work and performance experiments that made this comparison possible. [TP4 Lab's results](TP4-LAB.md) belong to that project. Its [TP4 Nano recipe](data/recipes/nemochonk-nano-iq8r-head-tp4.recipe) and [DeepSeek V1 conversion](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD/tree/a6172de2f68768f8f8e53e359940e6ed6864fea9) are useful starting points.
- **[Code000-211](https://github.com/Code000-211/RadianceMemory)** developed the window-residency approach behind our original Flash-Next tests. We adapted [orca's FP16 state change](https://github.com/Code000-211/RadianceMemory/commit/ff099558b239647f4a69b45f7ff4246e0996832f). The older experiments also used RadianceMemory's INT8 block keys.
- **[hazyumps](https://codeberg.org/hazyumps/radiance)** supplied the starting tree for our Nano and Glimmer experiments. The inherited Nano code also draws on **[Gostar](https://github.com/constantix/radiance-nemochonk)** and **[NemoArch](https://github.com/Code000-211/NemoArch)**. Thanks to **[1337Hero](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance)** and **[Danielkgr](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-Radiance)** for the model conversions used in those trials.

See [NOTICE](NOTICE) for contributor and third-party credits and [LICENSE](LICENSE) for Apache 2.0 terms. Model weights are distributed separately under their own licenses.
