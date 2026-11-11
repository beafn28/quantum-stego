#!/usr/bin/env python3
import sys, glob, os, json, numpy as np
from PIL import Image
from multiprocessing import Pool
import conseal, sealwatch

SIZES = [64, 128, 256, 512]
C_ROOT = 0.02 * 512
POLICIES = {"fixed rate 0.02 bpp": lambda N: 0.02 * N, "root: c*sqrt(N)": lambda N: C_ROOT * np.sqrt(N), "fixed ML-KEM (10,992 bits)": lambda N: 10992}

def crop(x, s):
    o = (x.shape[0] - s) // 2
    return x[o:o + s, o:o + s]

def job(args):
    path, i = args
    x0 = np.array(Image.open(path)); out = []
    for s in SIZES:
        x = np.ascontiguousarray(crop(x0, s)); N = s * s
        row = {"s": s, "cover": float(sealwatch.ws.attack(x))}
        for name, f in POLICIES.items():
            alpha = min(f(N) / N, 1.0)
            y = conseal.lsb.simulate(x, alpha, modify=conseal.LSB_REPLACEMENT, locate=conseal.LOCATION_PERMUTED, seed=10_000 + i)
            row[name] = float(sealwatch.ws.attack(y.astype(np.uint8)))
        out.append(row)
    return out

def auc(c, s):
    c = np.asarray(c); s = np.asarray(s)
    order = np.argsort(np.concatenate([c, s]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return (ranks[len(c):].sum() - len(s) * (len(s) + 1) / 2) / (len(c) * len(s))

def pe(c, s):
    best = 0.5
    for t in np.unique(np.concatenate([c, s])):
        best = min(best, 0.5 * (np.mean(c > t) + np.mean(s <= t)))
    return best

if __name__ == "__main__":
    folder = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    allp = sorted(glob.glob(os.path.join(folder, "*.pgm")), key=lambda p: int(os.path.basename(p)[:-4]))
    rng = np.random.default_rng(31); paths = [allp[i] for i in sorted(rng.choice(len(allp), n, replace=False))]
    with Pool(os.cpu_count()) as pool:
        res = pool.map(job, [(p, i) for i, p in enumerate(paths)], chunksize=16)
    out = []
    for k, s in enumerate(SIZES):
        cov = [r[k]["cover"] for r in res]
        for name, f in POLICIES.items():
            st = [r[k][name] for r in res]; N = s * s
            row = {"size": s, "N": N, "policy": name, "bits": float(f(N)), "bpp": float(min(f(N) / N, 1)),
                   "AUC_WS": float(auc(cov, st)), "PE_WS": float(pe(np.array(cov), np.array(st)))}
            out.append(row)
            print(f"{s:>3}x{s:<3} {name:28} bits={row['bits']:>8.0f}  bpp={row['bpp']:.4f}  AUC={row['AUC_WS']:.3f}  P_E={row['PE_WS']:.3f}", flush=True)
    json.dump(out, open("boss_srl_results.json", "w"), indent=1)
