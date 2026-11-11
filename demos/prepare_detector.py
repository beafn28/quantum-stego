#!/usr/bin/env python3
import sys, os, json, pickle, numpy as np
from sealwatch.ensemble_classifier import FldEnsembleTrainer

PAYLOADS = ["X25519", "ML-KEM-768"]
METHODS = ["LSBR", "HILL"]

def train(Xc, Xs, seed=1):
    out = FldEnsembleTrainer(np.ascontiguousarray(Xc), np.ascontiguousarray(Xs), seed=seed, verbose=0).train()
    clf = out[0] if isinstance(out, tuple) else out
    p = clf.predict(Xs)
    lab = 1 if np.mean(p == 1) >= 0.5 else (-1 if -1 in np.unique(p) else 0)
    return clf, lab

if __name__ == "__main__":
    d = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "detectors.npz"
    setup = json.load(open(os.path.join(d, "setup.json")))
    tr, te = np.array(setup["train"]), np.array(setup["test"])
    C = np.load(os.path.join(d, "cover.npz"))["X"]
    meta = {"setup": {"images": setup["images"], "train": setup["train"], "test": setup["test"],
                      "payload_bytes": setup["payload_bytes"], "alphas_bpp": setup["alphas_bpp"]}, "models": {}}
    arrays = {}
    for m in METHODS:
        for p in PAYLOADS:
            S = np.load(os.path.join(d, f"{m}_{p}.npz"))["X"]
            clf, lab = train(C[tr], S[tr])
            pfa = np.mean(clf.predict(C[te]) == lab); pmd = np.mean(clf.predict(S[te]) != lab)
            k = f"{m}__{p}"; bls = clf.base_learners
            arrays[k + "__sub"] = np.stack([b.subspace for b in bls]).astype(np.int32)
            arrays[k + "__w"] = np.stack([b.learner.w for b in bls]).astype(np.float64)
            arrays[k + "__b"] = np.array([float(b.learner.b) for b in bls])
            meta["models"][k] = {"stego_label": int(lab), "PE_test_1000": float(0.5 * (pfa + pmd)), "L": len(bls)}
            print(f"{m:5} {p:11} P_E on the 1,000 test images = {0.5 * (pfa + pmd):.3f}", flush=True)
    np.savez_compressed(out, meta=json.dumps(meta), **arrays)
    print("saved", out, f"{os.path.getsize(out) / 1e6:.1f} MB")
