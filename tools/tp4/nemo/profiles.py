#!/usr/bin/env python3
"""Generate Nano decode or prefix trials against an immutable MTP2/48-slot baseline."""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2] / "configs/concurrency/nemo-interactive.yaml"
ENV = HERE / "nemo-interactive.env"
SHARED_KEYS = ("RADIANCE_NEMO_BF16_PREFILL=2", "RADIANCE_NEMO_STREAM_KEYS=1")
MIXED = SHARED_KEYS + ("RADIANCE_NEMO_MIXED_OVERLAP=1",)
BUSY = MIXED + ("RADIANCE_NEMO_MTP1_FROM=8",)
EXPERIMENTS = {
    "m2-stream-keys": ("RADIANCE_NEMO_STREAM_KEYS=1",),
    "m2-bf16-prefill": ("RADIANCE_NEMO_BF16_PREFILL=1",),
    "m2-shared-ar": ("RADIANCE_NEMO_BF16_PREFILL=2",),
    "m2-mtp-rows": ("RADIANCE_NEMO_MTP_ROWS=1",),
    "m2-balanced-rows": ("RADIANCE_NEMO_BALANCED_ROWS=1",),
    "m2-mixed-200": ("RADIANCE_NEMO_MIXED_MS=200",),
    "m2-shared-ar-keys": SHARED_KEYS,
    "m2-mixed": MIXED,
    "m2-busy": BUSY,
    "m2-busy-turn": BUSY + ("RADIANCE_NEMO_MIXED_TURN=1",),
    "m2-keys-32k": SHARED_KEYS + ("RADIANCE_NEMO_STREAM_KEYS_32K=1",),
    "m2-keys-wide": SHARED_KEYS + ("RADIANCE_NEMO_STREAM_KEYS_WIDE=1",),
}
# Trace is also enabled on the control. It only measures matching tokens and
# never authorizes reuse. All four keep the production compute path unchanged.
TRACE = SHARED_KEYS + ("RADIANCE_PREFIX_TRACE=1", "RADIANCE_PREFIX_TRACE_HEADER=X-Taibles-Prefix-Trace")
PREFIX_PROFILES = {
    # name           snapshots   resume    switches
    "prefix-control": (48, "exact", TRACE),
    "prefix-192": (192, "exact", TRACE),
    "prefix-shared": (192, "nearest", TRACE + ("RADIANCE_SHARED_HEADS=1",)),
    "prefix-tail": (192, "nearest", TRACE + ("RADIANCE_SHARED_HEADS=1", "RADIANCE_NEMO_TAIL_MIN=1024")),
}
DEPTH = "    num-speculative-tokens: 2\n"

# The adaptive serial window and adaptive coupled depth are mutually exclusive.
VARIANTS = {
    # name       MTP depth   shortlist rows  adaptive  suffix selector
    "m1":            (1,          0,          False,    False),
    "m2":            (2,          0,          False,    False),
    "m3":            (3,          0,          False,    False),
    "m4":            (4,          0,          False,    False),
    "m4a":           (4,          0,          True,     False),
    "m2s":           (2,          0,          False,    True),
    "m2v":           (2,      49152,          False,    False),
    "m2vs":         (2,      49152,          False,    True),
    "m4v":           (4,      49152,          False,    False),
    "m4va":          (4,      49152,          True,     False),
    "m4vas":         (4,      49152,          True,     True),
    "m4va32":        (4,      32768,          True,     False),
    "m4va64":        (4,      65536,          True,     False),
}


def settings(depth, rows, adaptive, suffix):
    fields = [f"num-speculative-tokens: {depth}"]
    if rows:
        fields.extend(['draft-window: fixed', 'draft-coupling: "on"', 'draft-verify: traversal'])
        if adaptive:
            fields.extend(['draft-depth: adaptive', f'draft-depth-max: {depth}',
                           'draft-depth-min: 1', 'draft-depth-stop: 0.85',
                           'draft-depth-load: "on"', 'draft-depth-load-from: 2',
                           'draft-depth-load-min: 2'])
    elif adaptive:
        assert not suffix
        fields.append("draft-window: adaptive")
    if suffix:
        fields.extend(['draft-suffix: "on"', 'draft-suffix-max: 4'])
    if rows:
        fields.extend(['plugin-options:', '  mistrallarge5:',
                       '    draft-vocab: /draft-vocab.txt', f'    draft-vocab-rows: {rows}'])
    return ''.join(f'    {field}\n' for field in fields)


def validate_vocab(path):
    ids = list(map(int, path.read_text().splitlines()))
    if len(ids) != 262144 or sorted(ids) != list(range(262144)):
        raise ValueError(f"{path} must contain each of 262144 token IDs exactly once")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--env", type=Path, default=ENV)
    parser.add_argument("--out", type=Path, required=True, help="directory for generated trials")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prefix", action="store_true", help="generate only the four Nano prefix-cache profiles")
    modes.add_argument("--experimental", action="store_true", help="add isolated MTP2 engine trials")
    parser.add_argument("--check", action="store_true", help="compare generated files without writing")
    parser.add_argument("--vocab", type=Path, help="optionally check the .rad-derived ranking")
    args = parser.parse_args(argv)
    if args.vocab:
        validate_vocab(args.vocab)
    yaml = args.base.read_text()
    env = args.env.read_bytes()
    experimental_keys = {item.split("=")[0].encode() for flags in EXPERIMENTS.values() for item in flags}
    experimental_keys.update(item.split("=")[0].encode() for _, _, flags in PREFIX_PROFILES.values() for item in flags)
    if any(line.split(b"=", 1)[0].strip() in experimental_keys for line in env.splitlines()):
        raise ValueError("base environment must not include experimental flags")
    if (yaml.count(DEPTH) != 1 or "    draft-" in yaml or "    plugin-options:" in yaml
        or any("    " + item not in yaml.splitlines() for item in
               ["tp: 4", "max-num-seqs: 48", "max-model-len: 262144", "max-queued-requests: 1024",
                "max-num-batched-tokens: 4096", "kv-streaming: 1572864", "kv-host-tokens: 5767168"])
        or any(item not in env.splitlines() for item in
               [b"RADIANCE_LONG_TOKEN_BUDGET=4194304", b"RADIANCE_SHORT_SLOTS=4",
                b"RADIANCE_LONG_THRESHOLD=32768"])):
        raise ValueError("unexpected baseline; compare to release-rowsbs before proceeding")
    names = list(PREFIX_PROFILES if args.prefix else VARIANTS)
    if args.prefix:
        forbidden = ("prefix-resume:", "checkpoint-inside:", "prefill-tail-snapshot:", "prefill-span:",
                     "prefill-tail-64:", "no-prefix-cache:", "prefix-cache:")
        if (yaml.count("    checkpoint-slots: 48\n") != 1
                or "    checkpoint-interval: 4096" not in yaml.splitlines()
                or any(line.lstrip().startswith(forbidden) for line in yaml.splitlines())):
            raise ValueError("unexpected prefix baseline")
    if args.experimental:
        names.extend(EXPERIMENTS)
    for name in names:
        spec = VARIANTS.get(name, VARIANTS["m2"])
        runtime = env
        flags = EXPERIMENTS.get(name, ())
        text = yaml.replace(DEPTH, settings(*spec))
        if args.prefix:
            slots, resume, flags = PREFIX_PROFILES[name]
            text = text.replace("    checkpoint-slots: 48\n",
                                f"    checkpoint-slots: {slots}\n"
                                f"    prefix-resume: {resume}\n"
                                '    checkpoint-inside: "off"\n')
        if flags:
            runtime = env.rstrip(b"\n") + b"\n" + "\n".join(flags).encode() + b"\n"
        dest = args.out / name
        config = text.encode()
        for filename, payload in (("runtime.env", runtime), ("serve.yaml", config)):
            path = dest / filename
            if args.check:
                if path.read_bytes() != payload:
                    raise ValueError(f"{path} differs")
            else:
                dest.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
    print(f"{'Checked' if args.check else 'Generated'} {len(names)} Nano trials")


if __name__ == "__main__":
    main()
