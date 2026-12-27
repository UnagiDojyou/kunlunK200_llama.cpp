"""Check the core boundary and compare guarded Tensor Split executions."""
import argparse
import collections
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
GGML = ROOT / "ggml/src"
CASES = {
    "reverse": ("v7", "use -dev KUNLUN0/KUNLUN1"),
    "one": ("v7", "use -dev KUNLUN0/KUNLUN1"),
    "uneven": ("v7", "requires an even two-PD split"),
    "w8": ("w8", "no supported weights after Row/Tensor split"),
    "ref": ("ref", "reference Q4 does not support Tensor split"),
    "gu": ("gu", "requires single PD, split none"),
    "context": ("v7", "requires one sequence, F16 KV on device"),
    "ok": ("v7", ""),
}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_core():
    check(not (GGML / "k200-diag.h").exists(), "orphan diagnostic header")
    check((GGML / "ggml-kunlun/k200-diag.h").is_file(), "backend diagnostics missing")
    files = [p for p in (ROOT / "src").rglob("*") if p.suffix in {".h", ".hpp", ".cpp", ".c", ".inc"}]
    files += [p for p in GGML.glob("ggml-backend*") if p.is_file()]
    files += [GGML / "ggml-cpu/ggml-cpu.c"]
    registration = {
        "#ifdef GGML_USE_KUNLUN", '#include "ggml-kunlun.h"',
        "register_backend(ggml_backend_kunlun_reg());",
        'ggml_backend_load_best("kunlun", silent, dir_path);',
    }
    forbidden = re.compile(r"kunlun|k200|Llama 2 7B|LLM_TYPE_7B\b", re.I)
    shape = re.compile(r"(?:==|!=)\s*(?:4096|32000|11008)\b|\bLLM_TYPE_7B\b|[\x22]7B[\x22]")
    for path in files:
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if path.name == "ggml-backend-reg.cpp" and line.strip() in registration:
                continue
            # Existing architecture classification and size labels are model metadata.
            if "LLM_TYPE_7B" in line and (
                (path.name == "llama-model.cpp" and 'case LLM_TYPE_7B:' in line)
                or path.name == "llama-model.h" or path.parent.name == "models"
            ):
                line = line.replace("LLM_TYPE_7B", "")
            if path.name in {"llama-model.cpp", "llama-context.cpp", "llama-graph.cpp", "llama-backend-policy.cpp"}:
                if not (path.name == "llama-model.cpp" and 'return "7B";' in line and "case" in line):
                    check(not shape.search(line), f"fixed model check {path}:{i}: {line.strip()}")
            check(not forbidden.search(line), f"{path}:{i}: {line.strip()}")
    print(f"PASS core boundary ({len(files)} files, registry plumbing only)")


def measure(args, phase, build):
    kernel = build / "kunlunk200/lib/kunlunk200/kernels"
    guard = ROOT / "vendor/KunlunK200/tools/thermal-guard.py"
    for case, (profile, _) in CASES.items():
        name = f"{phase}-{case}"
        devices = {"reverse": "KUNLUN1/KUNLUN0", "one": "KUNLUN0"}.get(case, "KUNLUN0/KUNLUN1")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("GGML_KUNLUN_") and k != "LLAMA_GRAPH_REUSE_DISABLE"}
        env.setdefault("K200_TEST_LOG_DIR", str(args.logs.resolve() / "thermal"))
        env.update(GGML_KUNLUN_WEIGHT_PROFILE=profile, GGML_KUNLUN_TRACE="2",
                   KUNLUN_KERNEL_DIR=str(kernel),
                   LD_LIBRARY_PATH=f"{build}/bin:{build}/kunlunk200/lib:" + env.get("LD_LIBRARY_PATH", ""))
        cmd = [sys.executable, guard, "--name", name, "--seconds", "720", "--",
               build / "bin/llama-bench", "-m", args.model, "-ngl", "99", "-p", "128", "-n", "8",
               "-r", "1", "-b", "2048", "-ub", "64" if case == "context" else "128",
               "-ctk", "f16", "-ctv", "f16", "-fa", "1", "-o", "json", "-dev", devices, "-sm", "tensor"]
        if case == "uneven":
            cmd += ["-ts", "1/2"]
        if case == "ok":
            cmd.append("-v")
        with (args.logs / (name + ".log")).open("x") as out:
            rc = subprocess.call(cmd, env=env, stdout=out, stderr=out)
        check(rc == int(case != "ok"), f"{name} exited with {rc}")


def events(log):
    lines = []
    for line in log.splitlines():
        if line.startswith("META_"):
            lines.append(re.sub(r" (?:us|build_us|split_us|bind_us)=\d+", "", line))
        elif "CPU ops=" in line:
            lines.append(line[line.index("M="):])
    return lines


def compare(logs):
    reference = None
    for phase in ("before", "after"):
        for case, (_, reason) in CASES.items():
            name = f"{phase}-{case}"
            data = (logs / (name + ".log")).read_text()
            check(f"GUARD END {name} rc={int(bool(reason))} " in data, name)
            if reason:
                check(reason in data and "samples_ts" not in data, name)
                if case != "context":
                    check("KUNLUN Q4 plan" not in data and not re.search(r"uploads=[1-9]", data), name)
                print("PASS", name, reason)
                continue
            trace = events(data)
            check("samples_ts" in data and not re.search(r"CPU ops=[1-9]|CPU-readback=[1-9]|shape_fallback=[1-9]", data), name)
            for m in (1, 128):
                for reuse in (0, 1):
                    check(any(line.startswith(f"META_GRAPH reused={reuse} M={m} ") for line in trace), name)
                check(any(line.startswith(f"M={m} ") and "CPU ops=0" in line for line in trace), name)
            check(any(line.startswith("META_PROBE reuse=1 ") for line in trace), name)
            check(any(line.startswith("META_CHILD_GRAPH ") for line in trace), name)
            if reference is not None:
                check(trace == reference, f"graph event order/count changed: {trace} != {reference}")
            reference = trace
            print("PASS", name, dict(collections.Counter(trace)))
    print("PASS identical rejection reasons and ordered graph/probe events")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("logs", "model", "before", "after"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    check_core()
    if args.before or args.after:
        if not (args.logs and args.model and args.before and args.after):
            parser.error("use --logs DIR --model GGUF --before OLD_BUILD --after NEW_BUILD")
        args.logs.mkdir(parents=True, exist_ok=True)
        for phase in ("before", "after"):
            measure(args, phase, getattr(args, phase).resolve())
    if args.logs:
        compare(args.logs)
