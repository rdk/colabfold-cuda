r"""Pair separate sparse CUDA benchmark builds and retain their raw event samples.

Example with two compatible fixture binaries on one GPU.
  python3 dev/tools/af3/sparse_ab.py --baseline ./stock --candidate ./trial \
    --case wide80,601,9,ranked --exact-output > comparison.json

Each executable receives MODE N PARAM FIXTURE REPS. It should exit nonzero
if its kernel or correctness checks fail. On success it prints one JSON
object to stdout with schema=1, mode, n, param, fixture, device (the GPU UUID
as 32 lowercase hex digits), cc (e.g. 80), driver, runtime (CUDA version
integers), selection and output (16 lowercase hex digits each), max_abs,
rel_rms, and ms (REPS warm CUDA event durations in milliseconds). Send other
messages to stderr.

The fixture checks numerical error and fingerprints verified output and
selection. The driver requires matching GPU metadata and selection across
runs of the same case, including repeated --case arguments, plus repeatable
output fingerprints per build. --exact-output also matches the two builds'
output fingerprints. For each pair the speedup is median(baseline
milliseconds) / median(candidate milliseconds).

Keep each executable and its runtime dependencies unchanged for the run.
The driver checks executable file metadata at launch boundaries to catch
rebuilds and replacements.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys


CASE_FIELDS = ("mode", "n", "param", "fixture")
DEVICE_FIELDS = ("device", "cc", "driver", "runtime")


def nonnegative_number(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def parse_result(stdout, case, reps):
    result = json.loads(stdout)
    if not isinstance(result, dict) or type(result.get("schema")) is not int or result["schema"] != 1:
        raise ValueError("unsupported CUDA result schema")
    if (tuple(result.get(field) for field in CASE_FIELDS) != case
            or type(result["n"]) is not int or type(result["param"]) is not int):
        raise ValueError("CUDA result describes the wrong case")
    for field, width in (("device", 32), ("selection", 16), ("output", 16)):
        fingerprint = result.get(field)
        if not isinstance(fingerprint, str) or not re.fullmatch(f"[0-9a-f]{{{width}}}", fingerprint):
            raise ValueError(f"invalid {field} fingerprint")
    for field in ("cc", "driver", "runtime"):
        if type(result.get(field)) is not int or result[field] <= 0:
            raise ValueError(f"invalid {field}")
    for field in ("max_abs", "rel_rms"):
        if not nonnegative_number(result.get(field)):
            raise ValueError(f"invalid {field}")
    samples = result.get("ms")
    if (not isinstance(samples, list) or len(samples) != reps
            or not all(nonnegative_number(sample) and sample > 0 for sample in samples)):
        raise ValueError("CUDA event sample count or value is invalid")
    return result


def execute(binary, case, reps, timeout):
    command = [str(binary), *map(str, case), str(reps)]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if completed.returncode:
        raise ValueError(f"{binary} {case} exited {completed.returncode}\n"
                         f"{completed.stdout}{completed.stderr}".rstrip())
    return parse_result(completed.stdout, case, reps)


def compare_case(baseline, candidate, case, pairs, reps, timeout, exact_output=False, *, stamps=None):
    if pairs < 2 or pairs % 2:
        raise ValueError("pairs must be even and at least two")
    binaries = {"baseline": baseline, "candidate": candidate}
    if stamps is None:
        stamps = {label: binary_stamp(binary.stat()) for label, binary in binaries.items()}
    reference = {}
    device = None
    selection = None
    paired = []
    for pair in range(pairs):
        order = ("baseline", "candidate") if pair % 2 == 0 else ("candidate", "baseline")
        runs = {}
        for label in order:
            binary = binaries[label]
            require_unchanged(binary, stamps[label])
            current = execute(binary, case, reps, timeout)
            require_unchanged(binary, stamps[label])
            runs[label] = current
            identity = tuple(current[field] for field in DEVICE_FIELDS)
            if device is None:
                device = identity
                selection = current["selection"]
            if device != identity:
                raise ValueError(f"{case}: GPU or CUDA version changed across runs")
            if selection != current["selection"]:
                raise ValueError(f"{case}: selected keys or masks changed across runs")
            first = reference.setdefault(label, current["output"])
            if current["output"] != first:
                raise ValueError(f"{case}: {label} output changed across its launches")
        if exact_output and runs["baseline"]["output"] != runs["candidate"]["output"]:
            raise ValueError(f"{case}: output differs bitwise between builds")
        old_ms = statistics.median(runs["baseline"]["ms"])
        new_ms = statistics.median(runs["candidate"]["ms"])
        paired.append({"order": order, **runs, "speedup": old_ms / new_ms})

    return {
        "case": dict(zip(CASE_FIELDS, case)),
        "pairs": paired,
        "median_speedup": statistics.median(row["speedup"] for row in paired),
        "first_baseline_median_speedup": statistics.median(row["speedup"] for row in paired[::2]),
        "first_candidate_median_speedup": statistics.median(row["speedup"] for row in paired[1::2]),
        "cross_build_bitwise_output": reference["baseline"] == reference["candidate"],
    }


def parse_case(spec):
    try:
        mode, n, param, fixture = spec.split(",")
        n, param = int(n), int(param)
        if not mode or not fixture or n < 1 or param < 0:
            raise ValueError
        return mode, n, param, fixture
    except ValueError:
        raise argparse.ArgumentTypeError("expected MODE,N,PARAM,FIXTURE") from None


def binary_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def require_unchanged(path, stamp):
    if binary_stamp(path.stat()) != stamp:
        raise ValueError(f"{path}: benchmark executable changed during comparison")


def binary_identity(path):
    with path.open("rb") as handle:
        stamp = binary_stamp(os.fstat(handle.fileno()))
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        require_unchanged(path, stamp)
    return {"path": str(path), "sha256": digest.hexdigest()}, stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--case", action="append", type=parse_case, required=True,
                        metavar="MODE,N,PARAM,FIXTURE", help="fixture case (can be repeated)")
    parser.add_argument("--pairs", type=int, default=4, help="even number of A/B process pairs")
    parser.add_argument("--reps", type=int, default=15, help="CUDA event samples per process")
    parser.add_argument("--timeout", type=int, default=180, help="per-process timeout in seconds")
    parser.add_argument("--exact-output", action="store_true")
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2 or not 1 <= args.reps <= 1000 or args.timeout < 1:
        parser.error("use an even pair count >= 2, reps in 1..1000 and a positive timeout")
    baseline, candidate = args.baseline.resolve(), args.candidate.resolve()
    device = None
    case_fingerprints = {}
    try:
        baseline_identity, baseline_stamp = binary_identity(baseline)
        candidate_identity, candidate_stamp = binary_identity(candidate)
        stamps = {"baseline": baseline_stamp, "candidate": candidate_stamp}
        artifact = {
            "schema": 1,
            "baseline": baseline_identity,
            "candidate": candidate_identity,
            "exact_output": args.exact_output,
            "cases": [],
        }
        for case in args.case:
            print(f"Measuring {case}", file=sys.stderr, flush=True)
            result = compare_case(baseline, candidate, case, args.pairs, args.reps, args.timeout,
                                  args.exact_output, stamps=stamps)
            first_pair = result["pairs"][0]
            current_device = tuple(first_pair["baseline"][field] for field in DEVICE_FIELDS)
            if device is not None and device != current_device:
                raise ValueError(f"{case}: GPU or CUDA version changed across cases")
            device = current_device
            fingerprints = (first_pair["baseline"]["selection"],
                            first_pair["baseline"]["output"], first_pair["candidate"]["output"])
            if case_fingerprints.setdefault(case, fingerprints) != fingerprints:
                raise ValueError(f"{case}: selection or output fingerprints changed across repeated cases")
            artifact["cases"].append(result)
        require_unchanged(baseline, baseline_stamp)
        require_unchanged(candidate, candidate_stamp)
        output = json.dumps(artifact, indent=2, allow_nan=False)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"{exc}\n")
    print(output)


if __name__ == "__main__":
    main()
