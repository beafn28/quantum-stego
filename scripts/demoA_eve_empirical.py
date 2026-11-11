#!/usr/bin/env python3
import json, sys, numpy as np

def counts_of(C, i, keys):
    d = {s.replace(" ", ""): v for s, v in C[i].items()}
    return np.array([d.get(k, 0) for k in keys], dtype=np.int64)

def split(counts, rng):
    half = rng.multivariate_hypergeometric(counts, counts.sum() // 2)
    return half, counts - half

def pe_for_n(n, f, P0_test, Q_test, llr, trials, rng):
    c0 = rng.multinomial(n, P0_test, size=trials)
    mix = (1 - f) * P0_test + f * Q_test
    c1 = rng.multinomial(n, mix, size=trials)
    s0 = c0 @ llr; s1 = c1 @ llr
    fa = np.mean(s0 > 0) + 0.5 * np.mean(s0 == 0)
    md = np.mean(s1 < 0) + 0.5 * np.mean(s1 == 0)
    return 0.5 * (fa + md), fa, md

def n_needed(f, P0_test, Q_test, llr, rng, target=0.01, trials=4000):
    lo, hi = 1, 2
    while pe_for_n(hi, f, P0_test, Q_test, llr, trials, rng)[0] > target:
        lo, hi = hi, hi * 2
        if hi > 5_000_000:
            return None
    while hi - lo > max(1, lo // 50):
        mid = (lo + hi) // 2
        if pe_for_n(mid, f, P0_test, Q_test, llr, trials, rng)[0] > target:
            lo = mid
        else:
            hi = mid
    return hi

def analyze(path, demo, rng):
    res = json.load(open(path)); meta = res["meta"]; C = res["variants"]["raw"]["counts"]
    nb = 2 if demo == "A1" else 4; zero = "0" * nb
    keys = [format(k, f"0{nb}b") for k in range(2 ** nb)]
    base_tr = np.zeros(len(keys), np.int64); base_te = np.zeros(len(keys), np.int64)
    msg_tr = []; msg_te = []
    seen_zero = False
    for i, m in enumerate(meta):
        if m["demo"] != demo:
            continue
        a, b = split(counts_of(C, i, keys), rng)
        if m["msg"] == zero and seen_zero:
            base_tr += a; base_te += b
            continue
        if m["msg"] == zero:
            seen_zero = True
            base_tr += a; base_te += b
        msg_tr.append(a); msg_te.append(b)
    norm = lambda v: (v + 0.5) / (v + 0.5).sum()
    P0_tr = norm(base_tr); Q_tr = np.mean([norm(v) for v in msg_tr], axis=0)
    P0_te = base_te / base_te.sum(); Q_te = np.mean([v / v.sum() for v in msg_te], axis=0)
    out = {"demo": demo, "file": path.split("/")[-1], "baseline_shots_train": int(base_tr.sum()), "baseline_shots_test": int(base_te.sum()), "rows": []}
    for f in (1.0, 0.1, 0.01):
        Pf_tr = (1 - f) * P0_tr + f * Q_tr
        llr = np.log(Pf_tr / P0_tr)
        n_emp = n_needed(f, P0_te, Q_te, llr, rng)
        n_mod = n_needed(f, P0_tr, Q_tr, llr, rng)
        pe1 = pe_for_n(max(1, n_emp // 2), f, P0_te, Q_te, llr, 4000, rng)[0] if n_emp else None
        floor = None
        if n_emp is None:
            floor = {nn: round(pe_for_n(nn, f, P0_te, Q_te, llr, 2000, rng)[0], 3) for nn in (10**5, 10**6, 5 * 10**6)}
        out["rows"].append({"f": f, "n_empirical": n_emp, "n_model": n_mod, "PE_with_half": pe1, "PE_floor": floor})
        emp = f"{n_emp:>8}" if n_emp else "   NEVER"
        extra = f"(with n/2: P_E={pe1:.3f})" if pe1 is not None else f"warden P_E floor: {floor}"
        print(f"{out['file']:28} {demo} f={f:<5} n(P_E<=1%): empirical={emp}  model={n_mod}   {extra}", flush=True)
    return out

if __name__ == "__main__":
    rng = np.random.default_rng(11)
    allout = []
    for p in sys.argv[1:]:
        for demo in ("A1", "A2"):
            allout.append(analyze(p, demo, rng))
    json.dump(allout, open("demoA_eve_empirical.json", "w"), indent=1)
