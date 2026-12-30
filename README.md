# Radiance-TP4

Long-context inference on **four AMD Radeon AI PRO R9700s** with 32 GB each.

## Before and after

Each comparison uses **252k input tokens per request**. Prefill measures how fast the model reads the prompt. Decode measures how fast it generates tokens.

| Model | What we measured | Before | After | Gain |
| --- | --- | ---: | ---: | ---: |
| [NemoChonk Nano](docs/tp4/interactive-213.md#nano-production-comparison) | Prefill, one request | 3,420 tok/s | **10,942 tok/s** | **3.20×** |
| NemoChonk Nano | Decode, one request | 57.4 tok/s | **146.9 tok/s** | **2.56×** |
| [Qwen3.8 Flash-Next](docs/tp4/benchmarks.md#reserving-space-for-index-keys) | Concurrent decoders (12 requests) | 5 | **12** | **2.40×** |
| [Muse Glimmer 1.5 30B](docs/tp4/benchmarks.md#muse-glimmer-15-30b) | Decode, two clients combined | 20.7 tok/s | **124.8 tok/s** | **6.03×** |
| [DeepSeek V4.1 Flash](docs/tp4/benchmarks.md#reducing-pauses-during-prefill) | Prefill, one request | 3,421 tok/s | **5,031 tok/s** | **1.47×** |
| [Hy4.1 Flash](tools/tp4/hy41/README.md#at-252k-per-request) | Cold prefill, 16 requests combined | 3,944 tok/s | **5,063 tok/s** | **1.28×** |

Hy4.1 Flash finished **16 full 262,144-token contexts** on four R9700s with 256 GiB of host RAM. The prefill comparison above uses the same 16 uncached documents on two streamed KV configurations. When we changed the questions and kept the documents, all 16 streams started within **9.27 seconds**, down from 796 seconds cold.

Nano’s first token arrived in **23.0 seconds**, down from 73.7. We used the same uncached prompt and generated 512 tokens on both 2.10.1 and the tuned 2.13 build. On a [shorter 65k prompt](docs/tp4/interactive-213.md#nano-production-comparison), the tuned build reached **11,556 prefill** and **151.0 decode tokens/s**.

Nano’s [optional prefix caching improvements](tools/tp4/nemo/README.md#reusing-nano-prompts) cut median time to first token from **210 ms to 31 ms** across eight repeated short prompts. In two synthetic tool loops, Nano reused **98.9%** of matching input tokens, up from 29.4%. We measured the first streamed token, which can be part of the model’s reasoning before the answer appears.

With **16 simultaneous 8k prompts**, Nano’s [optional mixed-batch profile](tools/tp4/nemo/README.md#serving-short-bursts) raised aggregate prefill from 9,797 to **10,994 tok/s** and aggregate decode from 879 to **997 tok/s**. Each client generated 512 tokens. The burst finished in **19.91 s**, down from 21.88 s.

## Single request and concurrent throughput

**252k input tokens per request.** Prefill, time to first token and decode are for one client. The last two columns come from separate concurrent runs. Rates are in tokens/s.

| Model | Prefill | First token | Decode | Clients | Combined decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| NemoChonk Nano | 10,942 | 23.0 s | 146.9 | **16** | **[764](tools/tp4/nemo/README.md#serving-short-bursts)** |
| Qwen3.8 Flash-Next | 6,452 | 39.1 s | 163.1 | **16** | **797.8** |
| Muse Glimmer 1.5 30B | 2,282 | 110.4 s | 66.4 | **2** | **124.8** |
| DeepSeek V4.1 Flash | 5,374 | 46.9 s | 77.3 | **8** | **171.3** |

Nano’s single-client numbers use the [interactive profile](docs/tp4/profiles.md#nemochonk-nano). The 16-client result uses `m2-busy-turn` in a two-wave test. That profile reached 10,910 prefill and 144.3 decode tok/s with one client. The [earlier 16-client run](docs/tp4/interactive-213.md#concurrent-long-histories) reached 729 tok/s.

See the [DeepSeek launch settings](docs/tp4/profiles.md#deepseek-and-shared-prefixes). Flash-Next and Glimmer used earlier builds. Glimmer ran one two-GPU replica per client, so we summed the two client rates.

[8k and 65k tests](docs/tp4/interactive-213.md) · [Full capacity benchmarks](docs/tp4/benchmarks.md#throughput-table-method) · [Capacity data (CSV)](docs/tp4/throughput.csv) · [Benchmark client](tools/tp4/README.md)

### Hy4.1 Flash on Radiance 2.13

The [Hy4.1 profile and tests](tools/tp4/hy41/README.md) compare the original 16-slot server with our 32-slot setup on the same host. We measured single requests at shorter lengths and tested 252k with 16 clients.

| Workload | Original | Optimized |
| --- | ---: | ---: |
| 8k cold, single-request prefill | 6,332 tok/s | 6,071 tok/s |
| 8k cold, single-request decode | 136.5 tok/s | 138.2 tok/s |
| 8k edited, time to first token | 1.32 s | **0.13 s** |
| 32k cold, single-request decode | 134.6 tok/s | 118.4 tok/s |
| 32k edited, time to first token | 1.52 s | **0.18 s** |
| 32 × 1,536 input tokens, aggregate decode | 708 tok/s | **1,061 tok/s** |

For **16 independent reports** on cached 252k documents, Hy4.1 generated **443 tok/s** across clients during decode and **251 tok/s** including prompt processing. The median client saw **23.8 tok/s**. The full-context test used copying to keep all streams active for over three minutes. The report task gives a better estimate for original writing.

## How many long requests should run together?

Earlier capacity tests reached **48 simultaneous Nano decoders** and **30 DeepSeek decoders**. The last Nano client waited **74 minutes** for its first token. The last DeepSeek client waited **55 minutes**. For interactive use we budget **16 full contexts each on Nano and Hy4.1** and **8 on DeepSeek**, leaving room for shorter requests.

When that budget fills, [extra long requests wait](docs/tp4/interactive-213.md#cache-reuse-and-queueing) on the same connection. Short requests can pass them. The server allows 1,024 running and queued choices in total.

## What we changed

- **NemoChonk Nano** shares one FP8 KV cache in host RAM across four GPUs. We overlapped GPU communication with prefill and split the search for relevant tokens across the GPUs during long-context decode. All Nano tests here use the native BF16 trunk with MXFP4 experts.
- **Flash-Next** reached 12 concurrent requests by reserving GPU memory for index keys. In a separate 16-client test, [sharing each KV head](docs/tp4/benchmarks.md#sharing-the-host-copy) between two GPUs let **all 16 finish** with a 48 GiB host cache. Private copies reached 13 before preemption.
- **Glimmer** moved from one model on four GPUs to two replicas on two GPUs each. We also reduced the draft from 15 tokens to three and lowered the batch limit.
- **DeepSeek** saves fewer checkpoints during long prompts and keeps the ones at conversation boundaries. With shared prefixes and larger caches, [56 returning requests](docs/tp4/benchmarks.md#keeping-conversations-resumable) spent **28 seconds** waiting for first tokens in total, down from 131.
- **Hy4.1 Flash** shares one INT8 KV copy in host RAM across all four GPUs and rotates long prefill chunks to reduce repeated transfers. The active cache grew from **855k to 4.46M tokens**. With 16 long requests active, four priority queries got their first tokens in **189–204 ms** while a 17th long request waited and then completed.

## Try it locally

This independent fork of [Pearcenator's RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab/tree/b4ce93488b69ee12ebeb63b8953541ff4298d0b9) tracks Radiance 2.13.0 on `develop`. Build the engine and plugins together (ABI 53). See the [upstream build instructions](README-TP4-LAB.md#build-from-source) for Linux, ROCm, CMake, Ninja and C++20 prerequisites.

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
