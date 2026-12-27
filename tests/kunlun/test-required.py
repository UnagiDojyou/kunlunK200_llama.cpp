"""Test required.py against isolated CTest inventories, without using a device."""
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    here = Path(__file__).resolve().parent
    build = Path(sys.argv[1]).resolve()
    source = (build / "tests/kunlun/CTestTestfile.cmake").read_text()
    with tempfile.TemporaryDirectory(dir=build) as work:
        dest = Path(work)
        mode = dest / "no-device.py"
        mode.write_text("import sys\nsys.exit(77)\n")
        # Only use the generated device registrations, with a dummy executable.
        lines = [line for line in source.splitlines() if line.startswith(("add_test(", "set_tests_properties("))
                 and "kunlun-config-host" not in line]
        tests = "\n".join(lines).replace(str(here / "device.py"), str(mode))
        if str(here / "device.py") in tests or str(mode) not in tests:
            sys.exit("Cannot isolate the device wrapper")
        model = next(s.split("=", 1)[1] for s in (build / "CMakeCache.txt").read_text().splitlines()
                     if s.startswith("K200_MODEL:"))
        if not model or not Path(model).is_file():
            sys.exit("Gate test needs a configured model")
        cases = [
            ("unregistered", "", "registration mismatch"),
            ("missing model", tests.replace(model, str(dest / "missing.gguf")), "Missing K200 model"),
            ("all skipped", tests, "skipped, failed or missing"),
        ]
        for name, inventory, reason in cases:
            (dest / "CTestTestfile.cmake").write_text(inventory + "\n")
            run = subprocess.run([sys.executable, here / "required.py", dest],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if not run.returncode or reason not in run.stdout:
                sys.exit(f"Unexpected {name} result {run.returncode}\n{run.stdout}")
            print(f"PASS {name} rejected (exit {run.returncode}): {reason}")


if __name__ == "__main__":
    main()
