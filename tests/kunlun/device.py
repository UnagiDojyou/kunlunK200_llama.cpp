"""Run one CTest under the temperature guard, reserving boards via RESOURCE_LOCK."""
import os
from pathlib import Path
import sys

required, count, guard, name, exe, *args = sys.argv[1:]
strict = required.upper() in ("1", "YES", "ON", "TRUE")
if name.startswith(("kunlun-ffn-", "kunlun-layer-", "kunlun-capacity", "kunlun-kv-restore", "kunlun-tp-prefill", "kunlun-pp4-")):
    model_index = 1 if name == "kunlun-capacity" or name.startswith("kunlun-pp4-") else 0
    if len(args) <= model_index or not Path(args[model_index]).is_file():
        print("Missing K200 model, configure -DK200_MODEL=<GGUF>", file=sys.stderr)
        sys.exit(1 if strict else 77)
for index in range(int(count)):
    device = Path(f"/dev/xpu{index}")
    if not device.exists():
        print(f"Missing {device}", file=sys.stderr)
        sys.exit(1 if strict else 77)
os.execv(sys.executable, [sys.executable, guard, "--name", name, "--seconds", "390", "--", exe, *args])
