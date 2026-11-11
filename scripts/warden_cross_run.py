#!/usr/bin/env python3
import json, os, sys, numpy as np
import demoA_eve_empirical as e

RUNS = [("kingston 11-10", "hardware_ibm_kingston/ibm_results.json"),
        ("kingston 11-11", "hardware_ibm_kingston/batch2_11nov/ibm_results_batch2.json"),
        ("fez 11-11", "hardware_ibm_fez/ibm_results_fez.json"),
        ("marrakesh 11-11", "hardware_ibm_marrakesh/ibm_results_marrakesh.json")]
CODES = (("A1", "repetition"), ("A2", "[[5,1,3]]"))
SETTINGS = ((1.0, 20), (0.01, 10_000))
ALPHA = 0.05
SPLITS = 20
TRIALS = 4000

def read(root, rel, demo):
    res = json.load(open(f"{root}/{rel}")); meta = res["meta"]; C = res["variants"]["raw"]["counts"]
    nb = 2 if demo == "A1" else 4; zero = "0" * nb
    keys = [format(k, f"0{nb}b") for k in range(2 ** nb)]
    base, msgs, seen = [], [], False
    for i, m in enumerate(meta):
        if m["demo"] != demo:
            continue
        cnt = e.counts_of(C, i, keys)
        if m["msg"] == zero and seen:
            base.append(cnt)
            continue
        if m["msg"] == zero:
            seen = True; base.append(cnt)
        msgs.append(cnt)
    return base, msgs

def halves(base, msgs, rng):
    ba = np.zeros_like(base[0]); bb = np.zeros_like(base[0]); ma = []; mb = []
    for v in base:
        a, b = e.split(v, rng); ba += a; bb += b
    for v in msgs:
        a, b = e.split(v, rng); ma.append(a); mb.append(b)
    return ba, ma, bb, mb

def smooth(v):
    return (v + .5) / (v + .5).sum()

def prof(base, msgs):
    return smooth(base), np.mean([smooth(v) for v in msgs], 0)

def truth(base, msgs):
    return base / base.sum(), np.mean([v / v.sum() for v in msgs], 0)

def point(n, f, llr, P0_cal, P0_te, Q_te, rng):
    mix = (1 - f) * P0_te + f * Q_te
    s_cal = rng.multinomial(n, P0_cal, size=TRIALS) @ llr
    tau = np.quantile(s_cal, 1 - ALPHA)
    s0 = rng.multinomial(n, P0_te, size=TRIALS) @ llr
    s1 = rng.multinomial(n, mix, size=TRIALS) @ llr
    fa0 = np.mean(s0 > 0) + .5 * np.mean(s0 == 0)
    md0 = np.mean(s1 < 0) + .5 * np.mean(s1 == 0)
    fa1 = np.mean(s0 > tau) + .5 * np.mean(s0 == tau)
    tp1 = np.mean(s1 > tau) + .5 * np.mean(s1 == tau)
    return {"FA_thr0": fa0, "MD_thr0": md0, "PE_thr0": .5 * (fa0 + md0), "FA_recal": fa1, "TPR_recal": tp1}

def tv(p, q):
    return 0.5 * float(np.abs(p - q).sum())

def main(root):
    data = {(d, name): read(root, rel, d) for d, _ in CODES for name, rel in RUNS}
    rows = []; lines = []
    for d, code in CODES:
        lines.append(f"\n=== {code}: warden profile from the TRAIN run, evaluated on the TEST run ===")
        lines.append(f"medians over {SPLITS} random halvings of the test data, [quartiles] for P_E and TPR; {TRIALS} Monte-Carlo trials per point")
        for f, n in SETTINGS:
            lines.append(f"\n{code}, message in {'every codeword' if f == 1 else f'{f:.0%} of the codewords'}, n = {n:,} codewords")
            lines.append(f"{'train':16} {'test':16} | {'threshold 0 (set by the train run)':^42} | {'threshold set on test-run covers (FA target 5%)':^34}")
            lines.append(f"{'':16} {'':16} | {'FA':>5} {'MD':>5} {'P_E [q25-q75]':>20}    | {'FA':>5} {'TPR [q25-q75]':>20}")
            for trn, _ in RUNS:
                for ten, _ in RUNS:
                    acc = []
                    for s in range(SPLITS):
                        rng = np.random.default_rng(1000 + s)
                        btr, mtr = data[(d, trn)]
                        bte, mte = data[(d, ten)]
                        if trn == ten:
                            ba, ma, bb, mb = halves(btr, mtr, rng)
                            P0, Q = prof(ba, ma); P0c = P0; P0t, Qt = truth(bb, mb)
                        else:
                            P0, Q = prof(sum(btr), mtr)
                            ba, ma, bb, mb = halves(bte, mte, rng)
                            P0c = smooth(ba); P0t, Qt = truth(bb, mb)
                        llr = np.log(((1 - f) * P0 + f * Q) / P0)
                        acc.append(point(n, f, llr, P0c, P0t, Qt, rng))
                    med = {k: float(np.median([a[k] for a in acc])) for k in acc[0]}
                    q25 = {k: float(np.percentile([a[k] for a in acc], 25)) for k in acc[0]}
                    q75 = {k: float(np.percentile([a[k] for a in acc], 75)) for k in acc[0]}
                    rows.append({"code": code, "f": f, "n": n, "train": trn, "test": ten, "same_run": trn == ten,
                                 "median": med, "q25": q25, "q75": q75})
                    rng_pe = f"{med['PE_thr0']:.2f} [{q25['PE_thr0']:.2f}-{q75['PE_thr0']:.2f}]"
                    rng_tp = f"{med['TPR_recal']:.2f} [{q25['TPR_recal']:.2f}-{q75['TPR_recal']:.2f}]"
                    lines.append(f"{trn:16} {ten:16} | {med['FA_thr0']:5.2f} {med['MD_thr0']:5.2f} {rng_pe:>20}    | {med['FA_recal']:5.2f} {rng_tp:>20}"
                                 + ("   same run" if trn == ten else ""))
    lines.append("\n=== Distance between cover (baseline) distributions of two runs ===")
    lines.append("total variation distance; 95% interval from 2000 multinomial resamples of both runs; 'noise floor' = same run, two disjoint halves")
    rng = np.random.default_rng(5)
    drift = []
    for d, code in CODES:
        lines.append(f"\n{code}")
        base = {name: sum(data[(d, name)][0]) for name, _ in RUNS}
        for i, (a, _) in enumerate(RUNS):
            for b, _ in RUNS[i:]:
                if a == b:
                    vals = []
                    for _ in range(2000):
                        h1, h2 = e.split(base[a], rng)
                        vals.append(tv(h1 / h1.sum(), h2 / h2.sum()))
                    label = "noise floor"
                else:
                    pa = base[a] / base[a].sum(); pb = base[b] / base[b].sum()
                    vals = []
                    for _ in range(2000):
                        ra = rng.multinomial(int(base[a].sum()), pa); rb = rng.multinomial(int(base[b].sum()), pb)
                        vals.append(tv(ra / ra.sum(), rb / rb.sum()))
                    label = ""
                if a == b:
                    point_est = float(np.median(vals))
                else:
                    point_est = tv(pa, pb)
                lo, hi = np.percentile(vals, [2.5, 97.5])
                drift.append({"code": code, "a": a, "b": b, "tv": point_est, "lo": float(lo), "hi": float(hi), "noise_floor": a == b})
                lines.append(f"  {a:16} vs {b:16} TV = {point_est:.3f}  [{lo:.3f}, {hi:.3f}] {label}  shots: {int(base[a].sum()):,} / {int(base[b].sum()):,}")
    lines.append("\nCover distribution (probability of each syndrome word, baseline circuits):")
    for d, code in CODES:
        nb = 2 if d == "A1" else 4
        keys = [format(k, f"0{nb}b") for k in range(2 ** nb)]
        lines.append(f"  {code}: words {' '.join(keys[:4])}{' ...' if nb > 2 else ''}")
        for name, _ in RUNS:
            b = sum(data[(d, name)][0]); p = b / b.sum()
            lines.append(f"    {name:16} " + " ".join(f"{x:.3f}" for x in p[:4]) + f"   P(word 0...0) = {p[0]:.3f}   shots = {int(b.sum()):,}")
    text = "\n".join(lines)
    print(text)
    os.makedirs(f"{root}/cross_run_warden", exist_ok=True)
    open(f"{root}/cross_run_warden/cross_run_warden.txt", "w").write(text + "\n")
    json.dump(json.loads(json.dumps({"warden": rows, "drift": drift}, default=float), parse_float=lambda x: float(f"{float(x):.7g}")), open(f"{root}/cross_run_warden/cross_run_warden.json", "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1])
