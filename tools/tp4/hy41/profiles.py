#!/usr/bin/env python3
"""Generate isolated TP4 Hy4.1 test inputs. Never connects, builds or restarts anything."""
import argparse
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
CTX, RING, SLOTS = 262144, 524288, 16


@dataclass(frozen=True)
class Case:
    contexts: int = 0
    shared: bool = False
    warm: bool = False
    archive: bool = False
    heads: bool = False
    short: bool = False
    shard: bool = False
    tile: int = 0
    reduce: bool = False
    gate: bool = False
    reserve: int = 0


CASES = {
    "control": Case(),
    "short-draft": Case(short=True),
    "last-reduce": Case(reduce=True),
    "gate-i8": Case(gate=True),
    "index-shard": Case(shard=True),
    "index-tile": Case(tile=256),
    "shared-heads": Case(heads=True),
    "stock-8": Case(8),
    "shared-8": Case(8, shared=True),
    "warm-8": Case(8, shared=True, warm=True),
    "archive-8": Case(8, shared=True, warm=True, archive=True),
}
for count in (8, 12, 16):
    CASES[f"combined-{count}"] = Case(count, shared=True, warm=True, archive=True,
                                      heads=True, short=True, shard=True, tile=256)
# Keep four slots and four contexts of space for short traffic in this mixed trial.
CASES["mixed-12"] = Case(16, shared=True, warm=True, archive=True, heads=True,
                         short=True, shard=True, tile=256, reserve=4)


def render(case):
    if not (0 <= case.contexts <= SLOTS and 0 <= case.reserve <= case.contexts):
        raise ValueError("invalid active KV or short-slot allowance")
    if (case.archive and not case.shared) or (case.shared and not case.contexts):
        raise ValueError("an archive requires a shared active mirror")
    if case.contexts and (case.contexts * CTX <= RING or case.reserve == case.contexts):
        raise ValueError("the ring would cover the pool or the long budget would be zero")
    mirror = 7872 * CTX * case.contexts * (1 if case.shared else 4)
    idle_mib = 32768 if case.archive else 0 if case.contexts else 65536
    if mirror + (idle_mib << 20) > (64 << 30):
        raise ValueError("KV payload exceeds the 64 GiB trial envelope")
    env = {"ROCR_VISIBLE_DEVICES": "0,1,2,3", "RADIANCE_HY4_INDEXER": "fp8"}
    options = {"prefix-cache-mib": idle_mib}
    if case.contexts:
        options.update({"kv-streaming": RING, "kv-host-tokens": CTX * case.contexts})
        env.update(RADIANCE_LONG_TOKEN_BUDGET=CTX * (case.contexts - case.reserve),
                   RADIANCE_LONG_THRESHOLD=32768, RADIANCE_SHORT_SLOTS=case.reserve)
    if case.heads:
        options.update({"prefix-resume": "nearest", "prefill-span": 1})
        env.update(RADIANCE_SHARED_HEADS=1, RADIANCE_PREFIX_TRACE=1,
                   RADIANCE_PREFIX_TRACE_HEADER="X-Taibles-Prefix-Trace")
    if case.short:
        options["draft-short-from"] = 4
    for name, enabled in (("RADIANCE_HY4_SHARED_KV", case.shared),
                          ("RADIANCE_HY4_WARM_KV", case.warm),
                          ("RADIANCE_HY4_STREAM_PREFIX", case.archive),
                          ("RADIANCE_HY4_GATED_I8", case.gate),
                          ("RADIANCE_HY4_BATCH_SHARD", case.shard),
                          ("RADIANCE_MLA_LAST_REDUCE", case.reduce)):
        if enabled:
            env[name] = 1
    if case.tile:
        env["RADIANCE_HY4_SCORE_TILE"] = case.tile
    yml = (HERE / "control.yaml").read_text()
    anchor = "    prefix-cache-mib: 65536\n"
    if yml.count(anchor) != 1 or f"    max-model-len: {CTX}\n" not in yml or \
            f"    max-num-seqs: {SLOTS}\n" not in yml or "    tp-wire: exact\n" not in yml:
        raise ValueError("review the model and memory assumptions in control.yaml")
    yml = yml.replace(anchor, "".join(f"    {k}: {v}\n" for k, v in options.items()))
    return yml, "".join(f"{k}={v}\n" for k, v in env.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory, never overwritten")
    args = parser.parse_args()
    rendered = {name: render(case) for name, case in CASES.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, (yml, env) in rendered.items():
        dest = args.out / name
        dest.mkdir()
        (dest / "serve.yaml").write_text(yml)
        (dest / "runtime.env").write_text(env)


if __name__ == "__main__":
    main()
