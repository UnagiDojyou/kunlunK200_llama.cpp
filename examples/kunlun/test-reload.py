"""Compare isolated and sequential KUNLUN0 greedy logits, with one runtime per pair."""
import argparse
import hashlib
import os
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--guard", type=Path, default=Path(__file__).resolve().parents[2] /
                        "vendor/KunlunK200/tools/thermal-guard.py")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        if not (args.model and args.prompt and args.smoke):
            parser.error("supply --smoke, --model and --prompt")
        args.output.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("GGML_KUNLUN_", "KUNLUN_", "K200_", "TP_"))
               or k in ("KUNLUN_KERNEL_DIR", "KUNLUN_LOG_DIR")}
        env.setdefault("KUNLUN_LOG_DIR", str(args.output / "thermal"))
        env.update(GGML_KUNLUN_COMMON_Q4="1", KUNLUN_PP_W4="0", K200_FLASH="1",
                   K200_CTX="512", K200_BATCH="512", K200_UBATCH="512", K200_PROMPT_FILE=str(args.prompt))
        for profile in ("w8", "v7", "w8-v7", "v7-w8"):
            env["KUNLUN_PP_W8"] = "1" if profile == "w8" else "0"
            mode = profile if "-" in profile else "none"
            cmd = [sys.executable, args.guard, "--name", "reload-" + profile, "--seconds", "300",
                   "--", args.smoke, args.model, mode, "64", args.output / (profile + ".bin")]
            with (args.output / (profile + ".log")).open("w") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    verify(args.output)


if __name__ == "__main__":
    main()
