#!/usr/bin/env python3
import json, os, sys, numpy as np
from analyze import cal_matrices

RUNS = [("kingston 11-10", "hardware_ibm_kingston/ibm_results.json"),
        ("kingston 11-11", "hardware_ibm_kingston/batch2_11nov/ibm_results_batch2.json"),
        ("fez 11-11", "hardware_ibm_fez/ibm_results_fez.json"),
        ("marrakesh 11-11", "hardware_ibm_marrakesh/ibm_results_marrakesh.json")]
B = 2000

def clean(c):
    return {s.replace(" ", ""): v for s, v in c.items()}

def main(root):
    rng = np.random.default_rng(9)
    rows = []; lines = []
    lines.append("Error budget of the all-zero-message circuits. The measured readout matrices (calibration circuits in each run) give the success probability")
    lines.append("that readout error alone would allow, prod_q P(0|0)_q over the measured qubits. The remainder is attributed to the circuit under a")
    lines.append("multiplicative model, success = readout x (1 - eps)^n2q, where eps absorbs every non-readout error per two-qubit gate (gate, idle, crosstalk).")
    lines.append("This is an effective figure, not a hardware gate error. 95% intervals: binomial resampling of the zero-message shots.")
    lines.append(f"\n{'run':16} {'code':11} {'qubits':>6} {'n2q':>4} {'measured':>9} {'readout only':>13} {'ratio':>7} {'eps per 2q gate':>16}   {'95% interval':>17}")
    for name, rel in RUNS:
        res = json.load(open(f"{root}/{rel}")); meta = res["meta"]; var = res["variants"]["raw"]; C = var["counts"]
        M = cal_matrices(res, var)
        for demo, code in (("A1", "repetition"), ("A2", "[[5,1,3]]")):
            zero = "0" * (2 if demo == "A1" else 4)
            ok = 0; tot = 0; phys = None; n2q = None
            for i, m in enumerate(meta):
                if m["demo"] == demo and m["msg"] == zero:
                    c = clean(C[i]); ok += c.get(zero, 0); tot += sum(c.values()); phys = m["measured_physical_qubits"]; n2q = m["n2q"]
            p = ok / tot
            ro = float(np.prod([M[q][0, 0] for q in phys]))
            ratio = p / ro
            eps = 1 - ratio ** (1 / n2q)
            bs = rng.binomial(tot, p, size=B) / tot
            eb = 1 - (bs / ro) ** (1 / n2q)
            lo, hi = np.percentile(eb, [2.5, 97.5])
            rows.append({"run": name, "code": code, "qubits": phys, "n2q": n2q, "shots": tot, "measured": p, "readout_only": ro,
                         "ratio": ratio, "eps_per_2q": float(eps), "lo": float(lo), "hi": float(hi)})
            lines.append(f"{name:16} {code:11} {len(phys):6d} {n2q:4d} {p:9.3f} {ro:13.3f} {ratio:7.3f} {eps:16.4f}   [{lo:.4f}, {hi:.4f}]")
    lines.append("\nLimits: independent-error model; the readout matrices were measured on the full device in the same job but not on the same shots; "
                 "the zero-message circuit is assumed to return the all-zero syndrome ideally; the 2q-gate count is the transpiled one.")
    text = "\n".join(lines)
    print(text)
    os.makedirs(f"{root}/error_budget", exist_ok=True)
    open(f"{root}/error_budget/error_budget.txt", "w").write(text + "\n")
    json.dump(json.loads(json.dumps(rows, default=float), parse_float=lambda x: float(f"{float(x):.7g}")), open(f"{root}/error_budget/error_budget.json", "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1])
