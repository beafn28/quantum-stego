#!/usr/bin/env python3
import sys, json, time, numpy as np
import _common as c
from analyze import neqr_metrics
import demoA_eve_empirical as e

def fmt(v, d=1):
    return format(v, f'.{d}f')

def prep(res, demo, rng):
    meta = res["meta"]; C = res["variants"]["raw"]["counts"]
    nb = 2 if demo == "A1" else 4; zero = "0" * nb; keys = [format(k, f"0{nb}b") for k in range(2 ** nb)]
    btr = np.zeros(len(keys), np.int64); bte = np.zeros(len(keys), np.int64); mtr = []; mte = []; seen = False
    for i, m in enumerate(meta):
        if m["demo"] != demo: continue
        a, b = e.split(e.counts_of(C, i, keys), rng)
        if m["msg"] == zero and seen: btr += a; bte += b; continue
        if m["msg"] == zero: seen = True; btr += a; bte += b
        mtr.append(a); mte.append(b)
    norm = lambda v: (v + .5) / (v + .5).sum()
    return norm(btr), np.mean([norm(v) for v in mtr], 0), bte / bte.sum(), np.mean([v / v.sum() for v in mte], 0)

def summarize(path):
    res = json.load(open(path)); var = res["variants"]["raw"]; meta = res["meta"]
    A = {"A1": [], "A2": []}; neqr = []
    for m, cnt in zip(meta, var["counts"]):
        cc = {s.replace(" ", ""): v for s, v in cnt.items()}
        if m["demo"] in A:
            A[m["demo"]].append(cc.get(m["expected"], 0) / sum(cc.values()))
        elif m["pos_qubits"] == 4 and m["gray_bits"] == 4:
            neqr.append(neqr_metrics(cc, m["stego"], 4, 4))
    date = res["started_utc"][:10]
    return res, {"chip": res["backend"], "date": date, "job": var["job_id"],
                 "A1": np.mean(A["A1"]), "A2": np.mean(A["A2"]),
                 "fid": np.mean([x["fid"] for x in neqr]), "bit": np.mean([x["msg_acc"] for x in neqr]), "nbits": 16 * len(neqr)}

def main(paths):
    c.title("DEMO 3 - Hiding in the noise of a real QPU (raw IBM data)")
    rows = [summarize(p) for p in paths]
    print(f"{'chip':14} {'date':10} {'job':22} {'repetition':>10} {'[[5,1,3]]':>10} {'NEQR 4x4':>9} {'hidden bits':>16}")
    for _, r in rows:
        print(f"{r['chip']:14} {r['date']:10} {r['job']:22} {fmt(r['A1'] * 100):>9}% {fmt(r['A2'] * 100):>9}% {fmt(r['fid'] * 100):>8}%"
              f" {fmt(r['bit'] * 100):>6}% of {r['nbits']}")
    print(f"{c.GREY}repetition and [[5,1,3]]: message recovered per shot. NEQR 4x4: chance = 6.25%. Hidden bits: chance = 50%.{c.END}")

    print(f"\n{c.BOLD}The warden knows the chip's noise and applies the likelihood-ratio test (held-out data):{c.END}")
    print(f"{'chip':20} {'code':10} {'message in every codeword':>32} {'message in 1% of codewords':>34}")
    rng = np.random.default_rng(7); t = time.time()
    for res, r in rows:
        for demo, name in (("A1", "repetition"), ("A2", "[[5,1,3]]")):
            P0, Q, P0te, Qte = prep(res, demo, rng)
            llr1 = np.log(Q / P0)
            n1 = e.n_needed(1.0, P0te, Qte, llr1, rng, trials=2000)
            f = 0.01; llr = np.log(((1 - f) * P0 + f * Q) / P0)
            pe = e.pe_for_n(10_000, f, P0te, Qte, llr, 1000, rng)[0]
            chip = f"{r['chip']} {r['date'][5:]}"
            print(f"{chip:20} {name:10} {'99% detection with ' + str(n1).rjust(2) + ' codewords':>32} {'with 10,000 codewords: error ' + fmt(pe, 2):>34}")
    print(f"{c.GREY}[{time.time() - t:.0f} s]  Error 0.50 = no discrimination. The warden's success at a low rate depends on how")
    print(f"well it has profiled the chip's noise. 20-split validation: results/*/demoA_eve*.txt{c.END}")

if __name__ == "__main__":
    main(sys.argv[1:])
