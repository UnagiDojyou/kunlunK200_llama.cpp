"""Fail closed for hardware CI, even if CTest would succeed with no tests."""
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

build = Path(sys.argv[1]).resolve()
expected = {"kunlun-tp", "kunlun-tp-generic", "kunlun-capacity", "kunlun-config-device", "kunlun-kv-restore", "kunlun-tp-prefill"}
for kind in ("ffn-single", "ffn", "layer"):
    expected.update(f"kunlun-{kind}-m{m}" for m in (1, 128))
ctest = ["ctest", "--test-dir", str(build), "-L", "^K200_REQUIRED$"]
tests = json.loads(subprocess.check_output(ctest + ["--show-only=json-v1"]))["tests"]
if {t["name"] for t in tests} != expected:
    sys.exit(f"K200 registration mismatch, expected {sorted(expected)}")
for test in tests:
    name = test["name"]
    props = {p["name"]: p["value"] for p in test["properties"]}
    single = "ffn-single" in name or name in ("kunlun-capacity", "kunlun-kv-restore")
    labels = {"K200必須", "1PD" if single else "2PD"}
    locks = {"k200_pd0"} if single else {"k200_pd0", "k200_pd1"}
    if not labels.issubset(props.get("LABELS", [])) or set(props.get("RESOURCE_LOCK", [])) != locks:
        sys.exit(f"Invalid K200 label or resource lock for {name}")
    if not test.get("command") or props.get("DISABLED"):
        sys.exit(f"Missing executable or disabled test: {name}")
    command = test["command"]
    if len(command) < 7 or command[3] != ("1" if single else "2") or command[5] != name:
        sys.exit(f"Invalid K200 wrapper for {name}")
    if "layer" in name or "ffn" in name or name in ("kunlun-capacity", "kunlun-kv-restore", "kunlun-tp-prefill"):
        args = command[7:]
        if name == "kunlun-capacity":
            args = args[1:]
        if not args or not Path(args[0]).is_file():
            sys.exit(f"Missing K200 model for {name}")
        if "-m" in name and (len(args) < 2 or args[1] != name.rsplit("-m", 1)[1]):
            sys.exit(f"Wrong row count for {name}")
report = build / "k200-required.xml"
subprocess.run(ctest + ["--no-tests=error", "--output-on-failure", "-j", "4",
                        "--output-junit", str(report)], check=True)
cases = ET.parse(report).findall(".//testcase")
if {t.get("name") for t in cases} != expected or any(t.get("status") != "run" or
        t.find("skipped") is not None or t.find("failure") is not None for t in cases):
    sys.exit("K200 required tests were skipped, failed or missing")
print(f"K200 required PASS {len(cases)}/{len(expected)}")
