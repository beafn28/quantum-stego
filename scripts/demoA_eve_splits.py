import json, sys, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("e", "demoA_eve_empirical.py"); e = importlib.util.module_from_spec(spec); spec.loader.exec_module(e)

def prep(path, demo, rng):
    res = json.load(open(path)); meta = res["meta"]; C = res["variants"]["raw"]["counts"]
    nb = 2 if demo == "A1" else 4; zero = "0" * nb; keys = [format(k, f"0{nb}b") for k in range(2 ** nb)]
    btr = np.zeros(len(keys), np.int64); bte = np.zeros(len(keys), np.int64); mtr = []; mte = []; seen = False
    for i, m in enumerate(meta):
        if m["demo"] != demo: continue
        a, b = e.split(e.counts_of(C, i, keys), rng)
        if m["msg"] == zero and seen: btr += a; bte += b; continue
        if m["msg"] == zero: seen = True; btr += a; bte += b
        mtr.append(a); mte.append(b)
    norm = lambda v: (v + .5) / (v + .5).sum()
    return norm(btr), np.mean([norm(v) for v in mtr], 0), bte / bte.sum(), np.mean([v / v.sum() for v in mte], 0), int(btr.sum())

out = []
for path in sys.argv[1:]:
    for demo in ("A1", "A2"):
        for f in (1.0, 0.1, 0.01):
            ns = []; ntrain = None
            for s in range(20):
                rng = np.random.default_rng(1000 + s)
                P0, Q, P0te, Qte, ntrain = prep(path, demo, rng)
                llr = np.log(((1 - f) * P0 + f * Q) / P0)
                ns.append(e.n_needed(f, P0te, Qte, llr, rng, trials=2000))
            ok = [n for n in ns if n is not None]
            row = {"file": path.split('/')[-1], "demo": demo, "f": f, "train_baseline_shots": ntrain,
                   "fails": len(ns) - len(ok), "median": float(np.median(ok)) if ok else None,
                   "min": min(ok) if ok else None, "max": max(ok) if ok else None}
            out.append(row)
            print(f"{row['file']:26} {demo} f={f:<5} train baseline={ntrain:>6}  n(P_E<=1%): median={row['median']}  range=[{row['min']}, {row['max']}]  warden fails in {row['fails']}/20 splits", flush=True)
json.dump(out, open("demoA_eve_splits.json", "w"), indent=1)
