#!/usr/bin/env python3
import json, os, sys, numpy as np
from scipy.stats import binomtest
from analyze import neqr_metrics

RUNS = [("kingston 11-10", "hardware_ibm_kingston/ibm_results.json"),
        ("kingston 11-11", "hardware_ibm_kingston/batch2_11nov/ibm_results_batch2.json"),
        ("fez 11-11", "hardware_ibm_fez/ibm_results_fez.json"),
        ("marrakesh 11-11", "hardware_ibm_marrakesh/ibm_results_marrakesh.json")]
B = 2000

def clean(c):
    return {s.replace(" ", ""): v for s, v in c.items()}

def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]

def boot_recovery(p, shots, rng):
    p = np.asarray(p); n = len(p); out = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        out[b] = np.mean(rng.binomial(shots, p[idx]) / shots)
    return float(np.mean(p)), ci(out)

def resample_counts(c, shots, rng):
    keys = list(c); w = np.array([c[k] for k in keys], float)
    r = rng.multinomial(shots, w / w.sum())
    return {k: int(v) for k, v in zip(keys, r) if v}

def boot_neqr(items, shots, rng, reps=400):
    pts = [neqr_metrics(c, st, 4, 4) for c, st in items]
    point = (float(np.mean([x["fid"] for x in pts])), float(np.mean([x["msg_acc"] for x in pts])))
    fid = np.empty(reps); acc = np.empty(reps); n = len(items)
    for b in range(reps):
        idx = rng.integers(0, n, n); f = []; a = []
        for i in idx:
            c, st = items[i]
            m = neqr_metrics(resample_counts(c, shots, rng), st, 4, 4)
            f.append(m["fid"]); a.append(m["msg_acc"])
        fid[b] = np.mean(f); acc[b] = np.mean(a)
    return point, ci(fid), ci(acc)

def main(root):
    rng = np.random.default_rng(2026)
    rows = []; lines = []
    lines.append("95% percentile intervals. Experiment A: two-level bootstrap (circuits, then binomial shots), "
                 f"{B} resamples. NEQR 4x4: circuits and multinomial shots, 400 resamples.")
    lines.append(f"\n{'run':16} {'metric':28} {'estimate':>9}   {'95% interval':>17}   {'chance':>7}   notes")
    for name, rel in RUNS:
        res = json.load(open(f"{root}/{rel}")); meta = res["meta"]; var = res["variants"]["raw"]; C = var["counts"]; shots = res["shots"]
        for demo, label in (("A1", "repetition recovery"), ("A2", "[[5,1,3]] recovery")):
            p = [clean(C[i]).get(m["expected"], 0) / sum(C[i].values()) for i, m in enumerate(meta) if m["demo"] == demo]
            est, (lo, hi) = boot_recovery(p, shots, rng)
            chance = 0.25 if demo == "A1" else 1 / 16
            rows.append({"run": name, "metric": label, "estimate": est, "lo": lo, "hi": hi, "chance": chance, "circuits": len(p)})
            lines.append(f"{name:16} {label:28} {est:9.3f}   [{lo:.3f}, {hi:.3f}]   {chance:7.3f}   {len(p)} circuits x {shots} shots")
        items = [(clean(C[i]), m["stego"]) for i, m in enumerate(meta) if m["demo"] == "B" and m["pos_qubits"] == 4 and m["gray_bits"] == 4]
        (fid, acc), (flo, fhi), (alo, ahi) = boot_neqr(items, shots, rng)
        rows.append({"run": name, "metric": "NEQR 4x4 fidelity", "estimate": fid, "lo": flo, "hi": fhi, "chance": 1 / 16, "circuits": len(items)})
        lines.append(f"{name:16} {'NEQR 4x4 fidelity':28} {fid:9.3f}   [{flo:.3f}, {fhi:.3f}]   {1 / 16:7.3f}   {len(items)} circuits")
        correct = int(round(acc * 16 * len(items))); total = 16 * len(items)
        cp = binomtest(correct, total, 0.5)
        lo_cp, hi_cp = cp.proportion_ci(confidence_level=0.95, method="exact")
        rows.append({"run": name, "metric": "NEQR 4x4 hidden bits", "estimate": acc, "lo": alo, "hi": ahi, "chance": 0.5, "circuits": len(items),
                     "bits": total, "exact_binomial_ci": [float(lo_cp), float(hi_cp)], "p_value_vs_chance": float(cp.pvalue)})
        lines.append(f"{name:16} {'NEQR 4x4 hidden bits':28} {acc:9.3f}   [{alo:.3f}, {ahi:.3f}]   {0.5:7.3f}   {total} bits; exact binomial "
                     f"[{lo_cp:.3f}, {hi_cp:.3f}], p = {cp.pvalue:.2f} against chance")
    lines.append("\nThe exact binomial interval treats the bits as independent, which they are not strictly (16 bits per image); the circuit bootstrap does not.")
    text = "\n".join(lines)
    print(text)
    os.makedirs(f"{root}/hardware_ci", exist_ok=True)
    open(f"{root}/hardware_ci/hardware_ci.txt", "w").write(text + "\n")
    rows = json.loads(json.dumps(rows), parse_float=lambda x: float(f"{float(x):.7g}"))
    json.dump(rows, open(f"{root}/hardware_ci/hardware_ci.json", "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1])
