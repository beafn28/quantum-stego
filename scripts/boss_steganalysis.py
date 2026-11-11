#!/usr/bin/env python3
import os, sys, json, time, glob
import numpy as np
from PIL import Image
from multiprocessing import Pool
import conseal, sealwatch
from sealwatch.ensemble_classifier import FldEnsembleTrainer

PX = 512 * 512
PAYLOAD_BYTES = {"X25519": 318, "RSA-2048": 542, "ML-KEM-768": 1374, "Hybrid+ML-DSA-65": 4715}
ALPHAS = {k: v * 8 / PX for k, v in PAYLOAD_BYTES.items()}
METHODS = ["LSBR", "LSBM", "HILL"]

def load(p):
    return np.array(Image.open(p))

def embed(x, method, alpha, seed):
    if method == "LSBR":
        return conseal.lsb.simulate(x, alpha, modify=conseal.LSB_REPLACEMENT, locate=conseal.LOCATION_PERMUTED, seed=seed)
    if method == "LSBM":
        return conseal.lsb.simulate(x, alpha, modify=conseal.LSB_MATCHING, locate=conseal.LOCATION_PERMUTED, seed=seed)
    if method == "HILL":
        return conseal.hill.simulate_single_channel(x, alpha, seed=seed)
    raise ValueError(method)

def feat(x):
    f = sealwatch.srmq1.extract(x)
    return np.concatenate([np.asarray(f[k]).ravel() for k in sorted(f)]).astype(np.float32)

def job(args):
    path, method, alpha, seed = args
    x = load(path)
    y = x if method is None else embed(x, method, alpha, seed)
    out = {"feat": feat(y)}
    if method in (None, "LSBR"):
        out["ws"] = float(sealwatch.ws.attack(y.astype(np.uint8)))
    out["changes"] = float((y != x).mean())
    return out

def extract_variant(paths, method, alpha, outdir, tag, pool):
    fn = os.path.join(outdir, f"{tag}.npz")
    if os.path.exists(fn):
        return np.load(fn)
    t = time.time()
    res = pool.map(job, [(p, method, alpha, 1000 + i) for i, p in enumerate(paths)], chunksize=8)
    X = np.stack([r["feat"] for r in res])
    ws = np.array([r.get("ws", np.nan) for r in res]); ch = np.array([r["changes"] for r in res])
    np.savez(fn, X=X, ws=ws, changes=ch)
    print(f"  {tag}: {X.shape} in {time.time() - t:.0f}s, mean pixel change {ch.mean() * 100:.3f}%", flush=True)
    return np.load(fn)

def pe_from_scores(sc, ss):
    thr = np.unique(np.concatenate([sc, ss]))
    best = 0.5
    for t in thr:
        pfa = np.mean(sc > t); pmd = np.mean(ss <= t)
        best = min(best, 0.5 * (pfa + pmd))
    return best

def ensemble_pe(Xc, Xs, tr, te, seed=1):
    trainer = FldEnsembleTrainer(np.ascontiguousarray(Xc[tr]), np.ascontiguousarray(Xs[tr]), seed=seed, verbose=0)
    out = trainer.train()
    clf = out[0] if isinstance(out, tuple) else out
    pc = clf.predict(Xc[te]); ps = clf.predict(Xs[te])
    ptr = clf.predict(Xs[tr])
    stego_lab = 1 if np.mean(ptr == 1) >= np.mean(ptr != 1) else (-1 if -1 in np.unique(ptr) else 0)
    pfa = np.mean(pc == stego_lab); pmd = np.mean(ps != stego_lab)
    return 0.5 * (pfa + pmd), pfa, pmd, getattr(clf, "num_base_learners", None), getattr(clf, "d_sub", None)

if __name__ == "__main__":
    folder, outdir = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    os.makedirs(outdir, exist_ok=True)
    allp = sorted(glob.glob(os.path.join(folder, "*.pgm")), key=lambda p: int(os.path.basename(p)[:-4]))
    rng = np.random.default_rng(2027)
    paths = [allp[i] for i in sorted(rng.choice(len(allp), n, replace=False))]
    perm = rng.permutation(n); tr, te = perm[: n // 2], perm[n // 2:]
    json.dump({"images": [os.path.basename(p) for p in paths], "train": tr.tolist(), "test": te.tolist(), "alphas_bpp": ALPHAS,
               "payload_bytes": PAYLOAD_BYTES}, open(os.path.join(outdir, "setup.json"), "w"), indent=1)
    print(f"{n} BOSSbase images ({len(tr)} train / {len(te)} test). Rates (bpp): " +
          ", ".join(f"{k}={v:.4f}" for k, v in ALPHAS.items()), flush=True)
    results = []
    with Pool(os.cpu_count()) as pool:
        C = extract_variant(paths, None, 0, outdir, "cover", pool)
        for method in METHODS:
            for name, alpha in ALPHAS.items():
                S = extract_variant(paths, method, alpha, outdir, f"{method}_{name}", pool)
                t = time.time()
                pe, pfa, pmd, L, dsub = ensemble_pe(C["X"], S["X"], tr, te)
                row = {"method": method, "payload": name, "bytes": PAYLOAD_BYTES[name], "alpha_bpp": alpha,
                       "PE_ensemble_SRMQ1": pe, "PFA": pfa, "PMD": pmd, "L": L, "d_sub": dsub,
                       "pixels_changed_pct": float(S["changes"].mean() * 100)}
                if method == "LSBR":
                    row["PE_WS_test"] = pe_from_scores(C["ws"][te], S["ws"][te])
                results.append(row)
                print(f"{method:5} {name:18} alpha={alpha:.4f} bpp  P_E(SRMQ1+ensemble)={pe:.3f} (FA {pfa:.3f}, MD {pmd:.3f})"
                      + (f"  P_E(WS)={row['PE_WS_test']:.3f}" if 'PE_WS_test' in row else "") + f"  [{time.time() - t:.0f}s]", flush=True)
                json.dump(results, open(os.path.join(outdir, "results.json"), "w"), indent=1)
    print("DONE", flush=True)
