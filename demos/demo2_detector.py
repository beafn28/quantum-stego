#!/usr/bin/env python3
import sys, os, time, json, numpy as np
from multiprocessing import Pool
from PIL import Image
import _common as c
import democ, conseal, sealwatch
from stegdet import embed

SCHEMES = {"X25519": "X25519", "ML-KEM-768": "ML-KEM-768"}

def feat(x):
    f = sealwatch.srmq1.extract(x)
    return np.concatenate([np.asarray(f[k]).ravel() for k in sorted(f)]).astype(np.float32)

def work(args):
    path, seed, payloads = args
    x = np.array(Image.open(path)); rng = np.random.default_rng(seed); px = x.size
    out = {("cover", None): feat(x)}
    for p, bits in payloads.items():
        y, _ = embed(x, bits, rng.bytes(32), mode="lsbr")
        out[("LSBR", p)] = feat(y)
        out[("HILL", p)] = feat(conseal.hill.simulate_single_channel(x, len(bits) / px, seed=int(rng.integers(1 << 30))))
    return out

class Ensemble:
    def __init__(self, Z, k):
        self.sub, self.w, self.b = Z[k + "__sub"], Z[k + "__w"], Z[k + "__b"]
    def predict(self, X):
        votes = np.zeros(len(X), int)
        for s, w, b in zip(self.sub, self.w, self.b):
            votes += np.sign(X[:, s] @ w - b).astype(int)
        tie = votes == 0
        votes[tie] = np.sign(np.random.RandomState(6020).rand(tie.sum()) - 0.5).astype(int)
        return np.sign(votes).astype(int)

def main(folder, model, K=40, seed=1):
    Z = np.load(model); meta = json.loads(str(Z["meta"])); S = meta["setup"]
    test = [S["images"][i] for i in S["test"]]
    pick = np.random.default_rng(seed).choice(len(test), K, replace=False)
    paths = [os.path.join(folder, test[i]) for i in pick]
    bob, alice = democ.Bob(), democ.Alice()
    payloads = {}
    for p in SCHEMES:
        framed = democ.frame(democ.seal(SCHEMES[p], bob, alice)[0])
        assert len(framed) == S["payload_bytes"][p], (p, len(framed))
        payloads[p] = democ.to_bits(framed).astype(np.uint8)
    c.title(f"DEMO 2b - Modern detector against {K} BOSSbase images it has not seen")
    t = time.time()
    with Pool(os.cpu_count()) as pool:
        R = pool.map(work, [(pth, 5000 + i, payloads) for i, pth in enumerate(paths)])
    print(f"{c.GREY}{K * 5} analyses (cover + 4 stego variants per image) in {time.time() - t:.0f} s{c.END}\n")
    Xc = np.stack([r[("cover", None)] for r in R])
    print(f"{'hide with':13} {'payload':11} {'detects message':>16} {'false alarm':>13} {'error P_E':>10}   {'P_E with 1,000':>14}")
    for k, d in meta["models"].items():
        m, p = k.split("__"); clf = Ensemble(Z, k)
        Xs = np.stack([r[(m, p)] for r in R]); lab = d["stego_label"]
        det = np.mean(clf.predict(Xs) == lab); fa = np.mean(clf.predict(Xc) == lab)
        pe = 0.5 * (fa + 1 - det)
        name = "LSB" if m == "LSBR" else "HILL (adapt.)"
        print(f"{name:13} {p:11} {det * 100:15.0f}% {fa * 100:12.0f}% {pe:>10.2f}   {d['PE_test_1000']:>14.2f}")
    print(f"\n{c.GREY}P_E = (false alarms + misses)/2; 0.50 = chance. With {K} images the live figure varies by about")
    print(f"+-{0.5 / np.sqrt(K):.2f}; the reference is the 1,000-image column.{c.END}")

if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 40, int(a[4]) if len(a) > 4 else 1)
