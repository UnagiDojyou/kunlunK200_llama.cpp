"""Verify the actual library and every traced kernel after a guarded system test run."""
import argparse
from pathlib import Path
import re


def verify(build, prefix, log, override):
    cache = (build / "CMakeCache.txt").read_text()
    if "KUNLUN_USE_SYSTEM_LIBRARY:BOOL=ON" not in cache:
        raise ValueError("Expected a system-library build")
    package = re.search(r"(?m)^KunlunK200_DIR:PATH=(.+)$", cache)
    if not package:
        raise ValueError("No KunlunK200 package directory")
    config = (Path(package[1]) / "KunlunK200Config.cmake").resolve(strict=True)
    if prefix not in config.parents:
        raise ValueError(f"Wrong package: {config}")
    libdir = config.parents[2]
    library = (libdir / "libkunlunk200.so").resolve(strict=True)
    if prefix not in library.parents:
        raise ValueError(f"Library outside prefix: {library}")
    installed = (libdir / "kunlunk200/kernels").resolve(strict=True)
    kernels = override.resolve(strict=True) if override else installed
    if override and kernels == installed:
        raise ValueError("The override must use a different directory")
    text = log.read_text()
    matches = re.findall(r"K200_LOAD pd=([01]) library=(.+?) image=(.+?) entry=(.+)$", text, re.M)
    if {d for d, *_ in matches} != {"0", "1"}:
        raise ValueError("Expected kernel traces for both PDs (GGML_KUNLUN_TRACE=2)")
    images = set()
    for _, so, image, symbol in matches:
        binary, entry = Path(image), Path(symbol)
        if Path(so) != library or binary.parent != kernels or binary.suffix != ".bin":
            raise ValueError(f"Unexpected load: {so} {binary}")
        if entry != binary.with_suffix(".entry") or not entry.is_file() or not binary.is_file():
            raise ValueError(f"Invalid kernel pair: {binary} {entry}")
        images.add(binary.name)
    print(f"PASS package={config}\nlibrary={library}\nkernels={kernels}")
    print(f"loads={len(matches)} distinct={len(images)} PD=0,1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "prefix", "log"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--override", type=Path)
    args = parser.parse_args()
    verify(args.build, args.prefix.resolve(strict=True), args.log, args.override)
