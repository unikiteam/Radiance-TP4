# TP4 streaming benchmark

[Hy4.1 trial profiles](hy41/README.md) cover bounded active KV, prefix reuse, index scoring and decode.
With `--radiance-metrics` the report includes the available KV miss, input byte, checkpoint,
preemption and rejection counters. The stream byte counter measures the resolver's reads.
Use stage tracing to measure prefill transfers separately.

Measure one burst of independent chat requests with Python 3.9+ and the standard library. The client starts no servers and changes no server settings. **Without `--run` it sends nothing**, including tokenizer calls. The default plan uses one client, eight synthetic records and at most 64 generated tokens.

```sh
python3 tools/tp4/bench.py --model MODEL
python3 -B -m unittest discover -s tools/tp4
```

The tests use simulated server-sent events (SSE) and require no network, weights or GPU.

## Compare two configurations

Use the same model, tokenizer, template, reasoning settings and client flags for both runs. Set `TP4_BENCH_API_KEY` in the environment only if the target requires a bearer token. A small explicit smoke test uses the local OpenAI-compatible chat endpoint.

```sh
python3 tools/tp4/bench.py --model MODEL --run
```

For a long-context test, first check memory and context limits. The following **dry run** plans two simultaneous 252,000-token prompts and 1,024 output tokens each. Supply `--run` to execute. The base URL defaults to `http://127.0.0.1:8000/v1`.

```sh
python3 tools/tp4/bench.py --model MODEL --base-url http://127.0.0.1:8000/v1 \
    --seed 23 --concurrency 2 --prompt-tokens 252000 --max-tokens 1024 --ignore-eos
```

- Execute once per configuration, redirecting stdout to separate JSON files. For a cold comparison, start each run with an equivalent empty prefix cache. Use a new seed for each paired repetition. Check that corresponding `prompt_sha256` hashes, input counts and output counts match across the two runs. Earlier clients keep their inputs when concurrency increases.
- `--prompt-tokens` calibrates each request using Radiance's `/tokenize` with chat messages before starting the timer. The output usage must confirm the count. The optional Radiance extension `--ignore-eos` requests and checks a fixed output length. On another OpenAI-compatible server use `--records N` for deterministic records and omit `--ignore-eos`. The server must support `stream_options.include_usage`.
- `--followup` sends a second burst after the first completes. It appends the same question to each original user message, allowing prefix reuse without feeding nondeterministic answers back into the input. Leave room for the suffix. This tests an extended prompt with a single user message.
- Start at one client and increase concurrency one run at a time. `--timeout` sets the socket timeout in seconds. Failures such as HTTP 429, partial streams or missing usage fail the run without retries. The client does not cancel other requests already in progress.

## Read the JSON

| Field | Meaning |
| --- | --- |
| `ttft_s`, `median_ttft_s` | Seconds from each request's start to its first nonempty reasoning or content delta, plus the median across clients. |
| `last_first_s` | Time from the earliest request start until every stream has produced a token. |
| `effective_input_tps` | Sum of reported prompt tokens divided by `last_first_s`. Includes cached work, network time, queueing and overlapping generation. Use a cold run to approximate aggregate prefill. |
| `client_decode_tps` | Completion tokens after the first, divided by seconds from the first text delta until `[DONE]`. Stream buffering can affect this estimate. The median excludes undefined rates. |
| `end_to_end_output_tps` | Total completion tokens divided by elapsed time for the entire burst. |
| `peak_overlapping_streams` | Largest number of response streams between their first text delta and `[DONE]`. Buffered responses and paused requests can overlap. **Only server-side measurements can establish simultaneous GPU decode.** |
| `cached_tokens`, `reasoning_tokens` | Usage details reported by the server, or `null` if unavailable. The aggregate cache count is unknown if any client lacks a count. |

The JSON contains measurements and hashes of the synthetic prompts, content and reasoning text. It omits generated text, chain of thought, credentials and the server URL. The [historical comparisons](../../docs/tp4/benchmarks.md) used different prompt generators and additional server instrumentation. Compare new runs against a new baseline using the same client.

## Comparing speculative decoding

Choose a positive `--temperature` to sample with a deterministic seed per prompt.
Use the default analysis task alongside `--task copy` for repeated suffixes.
The longest gap between nonempty text events is `max_stream_gap_s`. An event
can include more than one token. A single event has no measurable gap.

On an isolated Radiance server, `--radiance-metrics` reads `/metrics` immediately
before and after each timed burst and reports differences in `summary.engine`.
Match the served model name exactly. Counter differences include other users
of the same model if any are present. A zero denominator omits that acceptance
ratio. Compare the [NemoChonk trials](nemo/README.md) using the same inputs.
