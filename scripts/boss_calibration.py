import json, os, sys, numpy as np, time
from multiprocessing import Pool
import conseal
import boss_steganalysis as B
B.METHODS = []
def embed_su(x, method, alpha, seed):
    return conseal.suniward.simulate_single_channel(x, alpha, seed=seed)
B.embed = lambda x, m, a, s: embed_su(x, m, a, s)
folder, outdir = sys.argv[1], sys.argv[2]
setup = json.load(open(os.path.join(outdir, "setup.json")))
paths = [os.path.join(folder, f) for f in setup["images"]]; tr = np.array(setup["train"]); te = np.array(setup["test"])
res = []
with Pool(os.cpu_count()) as pool:
    C = np.load(os.path.join(outdir, "cover.npz"))
    for a in (0.4, 0.1):
        S = B.extract_variant(paths, "SUNIWARD", a, outdir, f"SUNIWARD_{a}", pool)
        pe, pfa, pmd, L, d = B.ensemble_pe(C["X"], S["X"], tr, te)
        res.append({"alpha": a, "PE": pe, "PFA": pfa, "PMD": pmd})
        print(f"S-UNIWARD {a} bpp: P_E={pe:.3f} (FA {pfa:.3f}, MD {pmd:.3f})", flush=True)
json.dump(res, open(os.path.join(outdir, "calibration.json"), "w"), indent=1)
