"""Check the two production trees and the Step 1b migration ledger."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIB = ROOT / "vendor/KunlunK200"
SUFFIXES = {".cpp", ".cc", ".c", ".h", ".hh", ".hpp", ".inc", ".cl", ".cu", ".cxx"}


def sources():
    for root in [ROOT / "src", ROOT / "include", ROOT / "ggml/src", ROOT / "ggml/include",
                 ROOT / "common", LIB / "src", LIB / "include", LIB / "kernels"]:
        for path in root.rglob("*"):
            if path.suffix not in SUFFIXES or not path.is_file():
                continue
            if path.parent.name == "ggml-kunlun" and path.name.startswith("test-"):
                continue
            yield path


def main():
    with (HERE / "env-vars.csv").open(encoding="utf-8") as f:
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
    retired = {r["env_var"] for r in rows if r["現行区分"] in ("retired","test")}
    keys = re.compile(r"\b(?:K200_TEST_\w+|GGML_KUNLUN_\w+|KUNLUN_\w+|" +
                      "|".join(map(re.escape, sorted(retired))) + r")\b")
    reads = defaultdict(list)
    errors = []
    total = 0
    for path in sources():
        total += 1
        name = path.relative_to(ROOT).as_posix()
        data = path.read_text(errors="replace")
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
    if errors:
        raise RuntimeError(errors)
    print(f"PASS ENV {total} production files, {len(reads)} unique owners by key, "
          "0 obsolete/test keys, 0 GGML keys in library")
    print("v4", Counter(r["scope"] for r in v4))
    print("Step 1b", Counter(r["現行区分"] for r in rows))


if __name__ == "__main__":
    main()
