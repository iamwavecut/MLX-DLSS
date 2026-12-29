#!/usr/bin/env python3
"""Compare two native mlxdlss builds on identical clips and local weights."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile


def workloads(root):
    small = ["--model", root / "NeuralRendering-Small.dlssmodel"]
    ht = ["--model", root / "NeuralRendering.dlssmodel"]
    fg = ["--framegen-weights", root / "framegen.safetensors"]
    sr = ["--sr-model", root / "dlss-sr.srmodel"]
    zero = ["--motion", "zero"]
    return {
        "sr": sr,
        "sr-zero": sr + zero,
        "vsr": ["--vsr-weights", root / "vsr.safetensors"],
        "small": small + zero,
        "ht": ht + zero,
        "auto": small,
        "fg": fg,
        "fg4": fg + ["--factor", "4"],
        "nr-fg": small + zero + fg,
        "fg-nr": small + zero + fg + ["--order", "fg-nr"],
    }


def measure(binary, source, flags, frames):
    with tempfile.TemporaryDirectory() as work:
        output = Path(work) / "output.mov"
        command = [
            binary.resolve(), "process-video", source.resolve(), "--output", output,
            "--codec", "prores", "--audio", "off", "--frames", str(frames), *flags,
        ]
        data = json.loads(subprocess.check_output(command))
        del data["output"]
        data["decodedSHA256"] = subprocess.check_output([
            "ffmpeg", "-v", "error", "-xerror", "-i", output, "-map", "0:v:0",
            "-fps_mode", "passthrough", "-f", "hash", "-hash", "sha256", "-",
        ], text=True).strip().split("=")[1]
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path(".build/release/mlxdlss"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--cases", choices=list(workloads(Path())), nargs="+", required=True)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 1 or args.frames < 2:
        parser.error("Use at least one round and two frames")
    cases = workloads(args.weights)
    passed = True
    for case in args.cases:
        samples = {"baseline": [], "candidate": []}
        signatures = set()
        for index in range(args.rounds):
            for name in list(samples)[::(-1 if index % 2 else 1)]:
                run = measure(getattr(args, name), args.input, cases[case], args.frames)
                signatures.add(tuple(run[k] for k in (
                    "inputFrames", "outputFrames", "sceneResets", "motionBackend", "decodedSHA256",
                )))
                samples[name].append(run)
                print(case, index + 1, name, round(run["millisecondsPerInputFrame"], 2),
                      run["decodedSHA256"][:12], file=sys.stderr, flush=True)
        medians = {k: statistics.median(r["millisecondsPerInputFrame"] for r in runs)
                   for k, runs in samples.items()}
        match = len(signatures) == 1 and samples["baseline"][0]["inputFrames"] == args.frames
        passed &= match
        print(json.dumps(dict(case=case, match=match, medianMS=medians,
                              speedup=medians["baseline"] / medians["candidate"], samples=samples)),
              flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
