#!/usr/bin/env python3
import json, sys, numpy as np
from collections import defaultdict

def cal_matrices(res, var):
    M = {}; cc = var["cal_counts"]
    for gi, g in enumerate(res["calib_groups"]):
        c0, c1 = cc[2 * gi], cc[2 * gi + 1]
        for i, q in enumerate(g):
            s0 = sum(v for s, v in c0.items() if s.replace(" ", "")[::-1][i] == "1") / sum(c0.values())
            s1 = sum(v for s, v in c1.items() if s.replace(" ", "")[::-1][i] == "0") / sum(c1.values())
            M[q] = np.array([[1 - s0, s1], [s0, 1 - s1]])
    return M

def mitigate(counts, phys, M):
    k = len(phys); shots = sum(counts.values())
    p = np.zeros([2] * k)
    for s, v in counts.items():
        b = s.replace(" ", "")[::-1]
        p[tuple(int(b[i]) for i in range(k))] += v / shots
    for i, q in enumerate(phys):
        inv = np.linalg.inv(M[q])
        p = np.moveaxis(np.tensordot(inv, p, axes=([1], [i])), 0, i)
    p = np.clip(p, 0, None); p /= p.sum()
    out = {}
    for idx in zip(*np.nonzero(p > 1e-9)):
        s = "".join(str(idx[i]) for i in range(k))[::-1]
        out[s] = float(p[idx])
    return out

def neqr_metrics(dist, stego, n, q):
    N = len(stego); tot = sum(dist.values())
    good = {format(stego[k], f"0{q}b") + format(k, f"0{n}b") for k in range(N)}
    p_valid = sum(v for s, v in dist.items() if s in good) / tot
    fid = sum(np.sqrt(dist.get(s, 0) / tot / N) for s in good) ** 2
    msg_ok = pix_ok = 0
    for k in range(N):
        votes = [0.0, 0.0]; best = (0, None)
        for s, v in dist.items():
            if int(s[-n:], 2) == k:
                votes[int(s[-n - 1])] += v
                if v > best[0]: best = (v, s)
        msg_ok += int(np.argmax(votes)) == (stego[k] & 1)
        pix_ok += best[1] is not None and int(best[1][:q], 2) == stego[k]
    return {"p_valid": p_valid, "fid": fid, "msg_acc": msg_ok / N, "pix_acc": pix_ok / N}

def main(path):
    res = json.load(open(path)); meta = res["meta"]
    tag = "SIMULATOR (dry run)" if res.get("dry_run") else f"REAL HARDWARE {res['backend']}"
    print(f"== {tag} | shots={res['shots']} ==")
    summary = {}
    for vname, var in res["variants"].items():
        M = cal_matrices(res, var)
        ro = {q: (round(m[1, 0], 4), round(m[0, 1], 4)) for q, m in M.items()}
        print(f"\n[{vname}] job={var['job_id']} usage={var['qpu_usage']}  readout P(1|0),P(0|1) mean="
              f"{np.mean([v[0] for v in ro.values()]):.4f},{np.mean([v[1] for v in ro.values()]):.4f}")
        A = defaultdict(lambda: {"raw": [], "mit": []}); B = defaultdict(lambda: defaultdict(list))
        for m, c in zip(meta, var["counts"]):
            cc = {s.replace(" ", ""): v for s, v in c.items()}
            mit = mitigate(cc, m["measured_physical_qubits"], M)
            if m["demo"] in ("A1", "A2"):
                A[m["demo"]]["raw"].append(cc.get(m["expected"], 0) / sum(cc.values()))
                A[m["demo"]]["mit"].append(mit.get(m["expected"], 0))
                A[m["demo"]]["depth"] = m["depth"]; A[m["demo"]]["n2q"] = m["n2q"]
            else:
                key = (m["pos_qubits"], m["gray_bits"])
                for lab, d in (("raw", cc), ("mit", mit)):
                    for kk, vv in neqr_metrics(d, m["stego"], *key).items():
                        B[key][f"{lab}_{kk}"].append(vv)
                B[key]["depth"].append(m["depth"]); B[key]["n2q"].append(m["n2q"])
        print("Experiment A (P[correct syndrome] = P[message recovered in 1 shot])")
        for d, v in A.items():
            print(f"  {d}: depth={v['depth']} 2q={v['n2q']}  raw={np.mean(v['raw']):.4f} (min {np.min(v['raw']):.4f})"
                  f"  mitigated={np.mean(v['mit']):.4f}")
        print("Experiment B (NEQR-LSB): pos,gray | depth 2q | fid raw -> mitig | msg_acc | pix_acc")
        for key, v in sorted(B.items()):
            print(f"  {2**key[0]:>2}px q={key[1]} | {np.mean(v['depth']):6.0f} {np.mean(v['n2q']):5.0f} | "
                  f"{np.mean(v['raw_fid']):.3f} -> {np.mean(v['mit_fid']):.3f} | {np.mean(v['raw_msg_acc']):.3f} | {np.mean(v['raw_pix_acc']):.3f}")
        summary[vname] = {"A": {k: {kk: (float(np.mean(vv)) if isinstance(vv, list) else vv) for kk, vv in v.items()} for k, v in A.items()},
                          "B": {f"{2**k[0]}px_q{k[1]}": {kk: float(np.mean(vv)) for kk, vv in v.items()} for k, v in B.items()},
                          "usage": var["qpu_usage"]}
    json.dump(summary, open(path.replace(".json", "_summary.json"), "w"), indent=1, default=str)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ibm_results.json")
