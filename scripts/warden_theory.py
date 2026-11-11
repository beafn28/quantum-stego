#!/usr/bin/env python3
import json, os, sys, numpy as np
from scipy.optimize import minimize_scalar
import demoA_eve_empirical as e
import warden_cross_run as w

TARGET = 0.01
FS = (1.0, 0.1, 0.01)
B = 1000

def chernoff(p, q):
    ok = (p > 0) & (q > 0)
    p = p[ok]; q = q[ok]
    r = minimize_scalar(lambda l: np.log(np.sum(p ** l * q ** (1 - l))), bounds=(0, 1), method="bounded")
    return float(-r.fun)

def n_bound(C):
    return float(np.log(0.5 / TARGET) / C) if C > 0 else float("inf")

def distributions(base, msgs):
    P0 = base.sum(0) / base.sum()
    Q = np.mean([v / v.sum() for v in msgs], 0)
    return P0, Q

def main(root):
    rng = np.random.default_rng(404)
    rows = []; lines = []
    lines.append("Chernoff bound: for i.i.d. codewords and exact knowledge of both distributions, the error of the likelihood-ratio test with equal priors,")
    lines.append(f"P_E = (FA + MD)/2, satisfies P_E <= 0.5 exp(-n C), with C the Chernoff information. n_bound = ln(0.5/{TARGET}) / C codewords always suffice for P_E <= {TARGET:.0%}.")
    lines.append(f"Plug-in distributions from the full run; interval from {B} multinomial resamples of the baseline and of every message circuit.")
    lines.append(f"Empirical: median over 20 random train/test halvings of the real shots (the 4.3 procedure), with the number of halvings in which the warden never reaches {TARGET:.0%}.")
    for demo, code in w.CODES:
        lines.append(f"\n{code}")
        lines.append(f"{'run':16} {'f':>5} {'C (nats)':>10} {'n_bound':>10} {'95% interval':>22} {'n_empirical':>12} {'fails/20':>9}")
        for name, rel in w.RUNS:
            base, msgs = w.read(root, rel, demo)
            base = np.array(base); P0, Q = distributions(base, msgs)
            ns = {f: [] for f in FS}
            for f in FS:
                for s in range(20):
                    r2 = np.random.default_rng(1000 + s)
                    ba, ma, bb, mb = w.halves(list(base), msgs, r2)
                    P0tr, Qtr = w.prof(ba, ma); P0te, Qte = w.truth(bb, mb)
                    llr = np.log(((1 - f) * P0tr + f * Qtr) / P0tr)
                    ns[f].append(e.n_needed(f, P0te, Qte, llr, r2, trials=2000))
            for f in FS:
                mix = (1 - f) * P0 + f * Q
                C = chernoff(P0, mix); nb = n_bound(C)
                bs = []
                for _ in range(B):
                    b2 = np.array([rng.multinomial(int(v.sum()), v / v.sum()) for v in base])
                    m2 = [rng.multinomial(int(v.sum()), v / v.sum()) for v in msgs]
                    P0b, Qb = distributions(b2, m2)
                    bs.append(n_bound(chernoff(P0b, (1 - f) * P0b + f * Qb)))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                ok = [n for n in ns[f] if n is not None]
                emp = float(np.median(ok)) if ok else None
                rows.append({"code": code, "run": name, "f": f, "C": C, "n_bound": nb, "lo": float(lo), "hi": float(hi),
                             "n_empirical_median": emp, "fails": 20 - len(ok)})
                emp_txt = "never" if emp is None else f"{emp:.0f}"
                lines.append(f"{name:16} {f:5.2f} {C:10.2e} {nb:10.0f} {f'[{lo:.0f}, {hi:.0f}]':>22} {emp_txt:>12} {20 - len(ok):>9}")
    text = "\n".join(lines)
    print(text)
    os.makedirs(f"{root}/warden_theory", exist_ok=True)
    open(f"{root}/warden_theory/warden_theory.txt", "w").write(text + "\n")
    json.dump(json.loads(json.dumps(rows, default=float), parse_float=lambda x: float(f"{float(x):.7g}")), open(f"{root}/warden_theory/warden_theory.json", "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1])
