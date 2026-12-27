"""Check the two production trees and the Step 1b migration ledger."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIB = ROOT / "vendor/KunlunK200"
SUFFIXES = {".cpp", ".cc", ".c", ".h", ".hh", ".hpp", ".inc", ".cl", ".cu", ".cxx"}


def short(path):
    if path.is_relative_to(LIB):
        return "L/" + path.relative_to(LIB).as_posix()
    return path.relative_to(ROOT).as_posix()


def is_test(path):
    name = short(path)
    return (name.startswith(("L/bench/", "L/examples/", "L/tools/", "examples/kunlun/",
                             "tools/kunlun-", "tests/kunlun/", "L/tests/"))
            or name == "tools/llama-bench/kunlun_guarded_runner.py")


def sources():
    for root in [ROOT / "src", ROOT / "include", ROOT / "ggml/src", ROOT / "ggml/include",
                 ROOT / "common", LIB / "src", LIB / "include", LIB / "kernels",
                 LIB / "bench", LIB / "tests", ROOT / "examples/kunlun", LIB / "examples", LIB / "tools", ROOT / "tools", HERE]:
        for path in root.rglob("*"):
            if path.suffix not in SUFFIXES | {".py", ".sh"} or not path.is_file():
                continue
            if path == Path(__file__).resolve():
                continue
            yield path


def main():
    with (ROOT / "examples/kunlun/env-vars.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len({r["env_var"] for r in rows}):
        raise ValueError("duplicate ledger keys")
    v4 = [r for r in rows if r["起点"] == "v4"]
    assert Counter(r["scope"] for r in v4) == {"runtime":205, "test":52, "build":3}
    c = [r for r in v4 if r["scope"] == "runtime" and r["importance"] == "C"]
    assert Counter(r["action"] for r in c) == {
        "削除候補":79, "統合（将来削除）":24, "所有権移管":15, "所有権統一":4}
    assert all(r["新名称"].startswith("K200_TEST_") for r in rows if r["現行区分"] == "test")
    runtime = {r["新名称"]:r["唯一の読取元"].split(" / ")[0]
               for r in rows if r["現行区分"] == "runtime"}
    assert len(runtime) == 7
    retired = {r["env_var"] for r in rows if r["現行区分"] in ("retired","test","cpp-test")}
    keys = re.compile(r"\b(?:K200_TEST_\w+|GGML_KUNLUN_\w+|KUNLUN_\w+|" +
                      "|".join(map(re.escape, sorted(retired))) + r")\b")
    # The original runtime row owns its scoped comparison. A test alias
    # cannot replace that row or bring back a retired environment switch.
    def option(row):
        return re.sub(r"^(GGML_KUNLUN_|KUNLUN_|K200_)", "", row["env_var"]).lower()

    scoped = {option(r): r for r in rows if r["現行区分"] == "cpp-test"}
    phase = next(r for r in v4 if r["env_var"] == "K200_PROFILE_PHASE")
    assert phase["新名称"] == "K200_TEST_PROFILE_PHASE" and "profile_phase" in phase["判断"]
    for key, row in scoped.items():
        assert row in v4 and row["importance"] == "B" and row["scope"] == "runtime"
        assert row["新名称"] == "kunlun::ExecutionOption::" + key and "C++" in row["判断"]
        assert row["唯一の読取元"] == row["C++参照先"]
    expected = dict(scoped, profile_phase=phase)
    enum = (LIB / "include/kunlun/execution-options.h").read_text()
    body = re.search(r"enum\s+class\s+ExecutionOption\s*\{([^}]+)\}", enum)[1]
    declared = set(re.findall(r"\b\w+\b", body))
    assert declared == expected.keys(), declared ^ expected.keys()
    aliases = {"K200_TEST_" + option(r).upper() for r in v4
               if r["scope"] == "runtime" and r is not phase and r["現行区分"] != "runtime"}
    tests = {r["新名称"]: r for r in rows if r["現行区分"] == "test"}
    uses, comparisons, inputs = defaultdict(set), defaultdict(set), defaultdict(set)
    reads = defaultdict(list)
    errors = []
    total = 0
    for path in sources():
        total += 1
        name = path.relative_to(ROOT).as_posix()
        data = path.read_text(errors="replace")
        refs = set(re.findall(r"\bExecutionOption\s*::\s*(\w+)", data))
        if is_test(path):
            if name.startswith("tools/") and not name.startswith("tools/kunlun-validation/") and ("OptionScope" in data or refs):
                errors.append((name, "tool injection"))
            for key in re.findall(r"\bK200_TEST_\w+", data):
                inputs[key].add(short(path))
            for key in refs:
                comparisons[key].add(short(path))
            continue
        if "OptionScope" in data and short(path) not in (
                "L/include/kunlun/execution-options.h", "L/src/k200.cpp"):
            errors.append((name, "production scope injection"))
        for key in refs:
            uses[key].add(short(path))
        for key in keys.findall(data):
            if key in retired or key.startswith("K200_TEST_"):
                errors.append((name, "retired or test key", key))
            elif key in runtime:
                reads[key].append(name)
            elif key.startswith("GGML_KUNLUN_"):
                errors.append((name, "unknown option", key))
        if path.is_relative_to(LIB) and "GGML_KUNLUN_" in data:
            errors.append((name, "library dependency on GGML settings"))
        if path.is_relative_to(LIB) or "/ggml-kunlun/" in name:
            count = len(re.findall(r"\b(?:getenv|secure_getenv|environ)\b", data))
            if count != int(name in set(runtime.values())):
                errors.append((name, "unexpected environment access count", count))
    for key, owner in runtime.items():
        if reads[key] != [owner]:
            errors.append((key, "expected exactly one reference", owner, reads[key]))
    def check_paths(actual, entries, column):
        if actual.keys() != entries.keys():
            errors.append((column, "key mismatch", actual.keys() ^ entries.keys()))
        for key, row in entries.items():
            paths = " | ".join(sorted(actual[key]))
            if not paths or paths != row[column]:
                errors.append((column, key, paths, row[column]))

    check_paths(uses, expected, "C++参照先")
    check_paths(comparisons, scoped, "C++試験箇所")
    check_paths(inputs, tests, "唯一の読取元")
    # Pin isolated measurement inputs with matching legacy suffixes.
    probes = {
        "TP_TRANSPORT_CHECK": {"tests/kunlun/test-ffn.cpp"},
        "TP_ACCURACY_TRACE": {"tests/kunlun/test-layer.cpp"},
        "Q4_ACT_PROFILE": {"tools/kunlun-mac-dma/audit-stage.cpp", "tools/kunlun-profiling/audit.cpp"},
    }
    for suffix, paths in probes.items():
        key = "K200_TEST_" + suffix
        if inputs[key] == paths:
            aliases.discard(key)
    if aliases.intersection(inputs):
        errors.append(("test aliases", aliases.intersection(inputs)))
    for key in scoped:
        if len({path.startswith("L/") for path in uses[key]}) != 1:
            errors.append((key, "multiple policy owners"))
    if errors:
        raise RuntimeError(errors)
    print(f"PASS ENV {total} source files including tools, {len(reads)} unique owners by key, "
          "0 obsolete/test keys, 0 GGML keys in library")
    print(f"PASS {len(scoped)} scoped numerical options + phase, {len(inputs)} test keys, "
          "0 duplicate policy owners, 0 runtime aliases")
    print("v4", Counter(r["scope"] for r in v4))
    print("Step 1b", Counter(r["現行区分"] for r in rows))


if __name__ == "__main__":
    main()
