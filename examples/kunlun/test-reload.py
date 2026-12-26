"""Compare isolated and sequential KUNLUN0 greedy logits, with one runtime per pair."""
import argparse
import hashlib
import os
import re
from pathlib import Path
import subprocess
import sys


def verify(out):
    single = {}
    for profile in ("w8", "v7"):
        reference = (out / (profile + ".bin")).read_bytes()
        if len(reference) != 64 * 32000 * 4:
            raise ValueError("incomplete Llama 2 7B logits for " + profile)
        single[profile] = reference
        for pair in ("w8-v7", "v7-w8"):
            actual = (out / (pair + ".bin." + profile)).read_bytes()
            if actual != reference:
                raise ValueError(f"{pair} {profile} differs from isolated run")
            print(pair, profile, hashlib.sha256(actual).hexdigest(), "bitwise PASS")
    if single["w8"] == single["v7"]:
        raise ValueError("test did not distinguish W8 and V7")


def verify_w8_decode(out):
    """With fused prefill, only M=1 projections reach the ordinary Q4 path."""
    log = (out / "w8.log").read_text()
    batches = re.findall(r"KUNLUN common M PD0: m=(\d+) calls=(\d+)", log)
    if ("KUNLUN PP W8 targets PD0=224 PD1=0" not in log or not batches
            or any(int(m) != 1 or int(n) <= 0 for m, n in batches)):
        raise ValueError("expected full W8 on PD0 with fused prefill and M=1 decode")
    counts = re.findall(r"KUNLUN activation PD0: prepares=(\d+) reuse=(\d+) fallback=(\d+)", log)
    if not counts or any(int(n) for group in counts for n in group):
        raise ValueError(f"unexpected shared activation work for W8 decode: {counts}")
    print("W8 M=1 shared activation prepares/reuse/fallback = 0/0/0 PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--guard", type=Path, default=Path(__file__).resolve().parents[2] /
                        "vendor/KunlunK200/tools/thermal-guard.py")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--check-w8-decode", action="store_true",
                        help="also verify the W8 dispatch counters with the Step 0 prompt")
    args = parser.parse_args()
    if not args.verify_only:
        if not (args.model and args.prompt and args.smoke):
            parser.error("supply --smoke, --model and --prompt")
        args.output.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("GGML_KUNLUN_", "KUNLUN_", "K200_", "TP_"))
               or k in ("KUNLUN_KERNEL_DIR", "K200_TEST_LOG_DIR")}
        env.setdefault("K200_TEST_LOG_DIR", str(args.output / "thermal"))
        env.update(GGML_KUNLUN_TRACE="1", K200_TEST_FLASH="1",
                   K200_TEST_CTX="512", K200_TEST_BATCH="512", K200_TEST_UBATCH="512", K200_TEST_PROMPT_FILE=str(args.prompt))
        for profile in ("w8", "v7", "w8-v7", "v7-w8"):
            env["GGML_KUNLUN_WEIGHT_PROFILE"] = "w8" if profile == "w8" else "v7"
            mode = profile if "-" in profile else "none"
            cmd = [sys.executable, args.guard, "--name", "reload-" + profile, "--seconds", "300",
                   "--", args.smoke, args.model, mode, "64", args.output / (profile + ".bin")]
            with (args.output / (profile + ".log")).open("w") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    verify(args.output)
    if args.check_w8_decode:
        verify_w8_decode(args.output)


if __name__ == "__main__":
    main()
