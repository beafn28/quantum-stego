#!/usr/bin/env python3
import json, math, os, sys

REL = 0.02
ABS = 0.015

def walk(a, b, path, bad, stats):
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            bad.append(f"{path}: different keys")
            return
        for k in a:
            walk(a[k], b[k], f"{path}/{k}", bad, stats)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            bad.append(f"{path}: different length")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", bad, stats)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        d = abs(a - b)
        stats["max_abs"] = max(stats["max_abs"], d)
        if not math.isclose(a, b, rel_tol=REL, abs_tol=ABS):
            bad.append(f"{path}: {a} vs {b}")
    elif a != b:
        bad.append(f"{path}: {a!r} vs {b!r}")

def main(new, ref, names):
    status = 0
    for name in names:
        a = json.load(open(os.path.join(new, name))); b = json.load(open(os.path.join(ref, name)))
        bad = []; stats = {"max_abs": 0.0}
        walk(a, b, "", bad, stats)
        if bad:
            status = 1
            print(f"DIFFERENT: {name} ({len(bad)} values outside tolerance, first: {bad[0]})")
        else:
            print(f"agrees:    {name} (max absolute deviation {stats['max_abs']:.3g}; tolerance {REL:.0%} relative or {ABS} absolute)")
    return status

if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
