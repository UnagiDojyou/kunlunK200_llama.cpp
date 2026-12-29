"""Run preflight and transfer failure cases against a Llama 2 7B Q4_0 GGUF."""
import argparse
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


def fixture(source, dest, case):
    # Keep the validated header and offset table. No weight from the original
    # model is needed for these negative cases.
    with source.open("rb") as f:
        header = bytearray(f.read(2_000_000))
    gate_name = b"blk.2.ffn_gate.weight"
    gate = header.index(gate_name)
    count = header.index(b"llama.block_count") + len(b"llama.block_count") + 4
    shape = gate + len(gate_name) + 4
    if (header[:4] != b"GGUF" or struct.unpack_from("<I", header, count)[0] != 32
            or struct.unpack_from("<QQI", header, shape) != (4096, 11008, 2)):
        raise ValueError("expected a 32-layer Llama 2 7B Q4_0 model")
    if case == "layer-count":
        struct.pack_into("<I", header, count, 31)
    elif case == "missing-name":
        header[gate:gate + 3] = b"bad"
    elif case == "wrong-shape":
        struct.pack_into("<QQ", header, shape, 11008, 4096)
    with dest.open("xb") as out:
        out.write(header)
        out.truncate(source.stat().st_size)
        if case == "nmse":
            # Find the end of the tensor descriptors, aligned to GGUF's 32 B.
            cursor = header.index(b"token_embd.weight") - 8
            for _ in range(struct.unpack_from("<Q", header, 8)[0]):
                size = struct.unpack_from("<Q", header, cursor)[0]
                cursor += 8 + size
                nd = struct.unpack_from("<I", header, cursor)[0]
                cursor += 4 + 8 * nd + 4 + 8
            start = (cursor + 31) & ~31
            offset = struct.unpack_from("<Q", header, shape + 20)[0]
            out.seek(start + offset)
            # A large outlier block and 127 small blocks per row.
            row = (b"\x00\x3c" + b"\xf0"*16) + (b"\x00\x2c" + b"\xf0"*16)*127
            for _ in range(11008):
                out.write(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    guard = Path(__file__).resolve().parents[2] / "vendor/KunlunK200/tools/thermal-guard.py"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GGML_KUNLUN_")}
    env.setdefault("K200_TEST_LOG_DIR", str(args.output / "thermal"))

    def reject(profile, split, reason, case="", model=args.model, trace="1"):
        name = "neg-" + profile + "-" + (case or split)
        devices = "KUNLUN0" if split == "none" else "KUNLUN0/KUNLUN1"
        cmd = [sys.executable, guard, "--name", name, "--seconds", "300", "--",
               args.bench, "-m", model, "-ngl", "99", "-dev", devices, "-sm", split,
               "-fa", "1", "-p", "512", "-n", "128", "-r", "1", "-o", "json"]
        if split != "none":
            cmd.extend(["-ts", "1/2" if profile in ("gu", "gud") else "1/1"])
        path = args.output / (name + ".log")
        with path.open("w") as out:
            rc = subprocess.call(cmd, env=dict(env, GGML_KUNLUN_TRACE=trace,
                                 GGML_KUNLUN_WEIGHT_PROFILE=profile), stdout=out, stderr=out)
        log = path.read_text(errors="replace")
        if (rc != 1 or reason not in log or "samples_ts" in log
                or re.search(r"abort|segmentation fault|terminate called", log, re.I)
                or ("KUNLUN Q4 plan" in log) != (case == "nmse")
                or (case != "nmse" and re.search(r"SDNN upload| uploads=[1-9]", log))):
            raise RuntimeError(f"{name} status {rc}, expected {reason}, inspect {path}")
        print(name, "PASS", reason, flush=True)

    reject("invalid", "none", "invalid weight profile")
    reject("v7", "none", "invalid trace level", "invalid-trace", trace="10")
    reject("ref", "tensor", "reference Q4 does not support Tensor")
    for mode in ("row", "tensor"):
        reject("w8", mode, "no supported weights after Row/Tensor split")
    for profile in ("gu", "gud"):
        for mode in ("layer", "row", "tensor"):
            reject(profile, mode, "even two-PD split")
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        for case in ("layer-count", "missing-name", "wrong-shape", "nmse"):
            model = Path(tmp) / (case + ".gguf")
            fixture(args.model, model, case)
            for profile in ("gu", "gud"):
                reason = "exceeds limit 0.02, W8 fallback disabled" if case == "nmse" else "Kunlun Tensor Split or PP W4"
                reject(profile, "none", reason, case, model)


if __name__ == "__main__":
    main()
