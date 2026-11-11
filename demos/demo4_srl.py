#!/usr/bin/env python3
import sys, os, glob, time, numpy as np
from multiprocessing import Pool
import _common as c
from boss_srl import SIZES, POLICIES, job, pe

def main(folder, K=300):
    allp = sorted(glob.glob(os.path.join(folder, "*.pgm")), key=lambda p: int(os.path.basename(p)[:-4]))
    rng = np.random.default_rng(31); paths = [allp[i] for i in sorted(rng.choice(len(allp), K, replace=False))]
    c.title(f"DEMO 4 - Square-root law on {K} BOSSbase images (LSB + WS detector)")
    t = time.time()
    with Pool(os.cpu_count()) as pool:
        res = pool.map(job, [(p, i) for i, p in enumerate(paths)], chunksize=8)
    print(f"{c.GREY}{K * len(SIZES) * 4} analyses in {time.time() - t:.0f} s{c.END}\n")
    print(f"{'detector error (P_E)':28}" + "".join(f"{f'{s}x{s}':>10}" for s in SIZES))
    for name in POLICIES:
        fila = []
        for k, s in enumerate(SIZES):
            fila.append(pe(np.array([r[k]["cover"] for r in res]), np.array([r[k][name] for r in res])))
        print(f"{name:28}" + "".join(f"{v:>10.2f}" for v in fila))
    print(f"\n{c.GREY}Fixed ML-KEM: 10,992 bits exceed the 4,096 pixels of a 64x64 cover; that cell is capped at 1.0 bpp (128x128: 0.67 bpp).")
    print(f"0.50 = chance. Fixed rate: the detector improves as the image grows. Root: the error stays flat.")
    print(f"With {K} images the figures vary by about +-{0.5 / np.sqrt(K):.2f}"
          + f"; reference with 4,000 images: results/steganalysis_BOSSbase/boss_srl_results.json{c.END}")

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300)
