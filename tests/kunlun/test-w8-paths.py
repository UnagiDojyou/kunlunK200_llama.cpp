"""Verify PP and M=1 dispatch in Step 0 style llama-bench logs (trace level 1)."""
import argparse
from pathlib import Path
import re


def verify(directory):
    for split, expected in (("single", (224, 0)), ("layer", (119, 105))):
        text = (directory / f"perf-w8-{split}.log").read_text()
        plans = re.findall(r"KUNLUN Q4 plan W4=0 W8=(\d+)/(\d+) other=(\d+)/(\d+)", text)
        if not plans or any(tuple(map(int, p)) != (*expected, 1, 0) for p in plans):
            raise ValueError(f"unexpected W8 or ordinary placement for {split}: {plans}")

        # llama-bench creates separate contexts for PP512 and TG128. The
        # prefill context can also dispatch final-token projections at M=1.
        counters = re.findall(r"KUNLUN W8 dispatch PD(\d) pp=(\d+) m1=(\d+) fused_pp=(\d+)", text)
        for pd, weights in enumerate(expected):
            if not weights:
                continue
            calls = [tuple(map(int, row[1:])) for row in counters if int(row[0]) == pd]
            if len(calls) != 2:
                raise ValueError(f"expected separate PP and TG contexts, saw {calls}")
            (pp, last, fused), (extra_pp, m1, extra_fused) = calls
            if extra_pp or extra_fused or not m1 or m1 % weights:
                raise ValueError(f"incomplete W8 decode on PD{pd}: {calls}")
            if split == "single":
                if pp or not fused:
                    raise ValueError(f"expected fused prefill: {calls}")
            elif fused or not pp or (pp + last) % weights:
                raise ValueError(f"expected per-layer W8 prefill: {calls}")
            print(f"PASS W8 {split} PD{pd} targets={weights} PP={pp} final={last} fused={fused} TG={m1}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
