#!/usr/bin/env python3
import sys, os, json, glob, numpy as np
from PIL import Image
from cryptography.hazmat.primitives.asymmetric import rsa, padding, x25519, ed25519
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag
from kyber_py.ml_kem import ML_KEM_768
from dilithium_py.ml_dsa import ML_DSA_65
from stegdet import DETECTORS, embed, extract

MSG = ("Meeting Thursday 21:00, back door. Bring the encrypted drive and the key backup. "
       "Confirm with the agreed word before entering. Do not use the usual channel.").encode().ljust(256, b".")[:256]

def hkdf(ikm, info=b"stego-demo"):
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(ikm)

def aead(key, pt):
    n = os.urandom(12); return n + AESGCM(key).encrypt(n, pt, None)

def unaead(key, blob):
    return AESGCM(key).decrypt(blob[:12], blob[12:], None)

class Bob:
    def __init__(self):
        self.rsa = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.x = x25519.X25519PrivateKey.generate()
        self.ek, self.dk = ML_KEM_768.keygen()

class Alice:
    def __init__(self):
        self.ed = ed25519.Ed25519PrivateKey.generate()
        self.mldsa_pk, self.mldsa_sk = ML_DSA_65.keygen()

OAEP = padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)

def seal(scheme, bob, alice):
    if scheme == "X25519":
        e = x25519.X25519PrivateKey.generate(); epk = e.public_key().public_bytes_raw()
        k = hkdf(e.exchange(bob.x.public_key())); body = aead(k, MSG)
        return epk + body, {"kem": len(epk), "aead": len(body)}
    if scheme == "RSA-2048":
        k = os.urandom(32); wk = bob.rsa.public_key().encrypt(k, OAEP); body = aead(k, MSG)
        return wk + body, {"kem": len(wk), "aead": len(body)}
    if scheme == "ML-KEM-768":
        ss, ct = ML_KEM_768.encaps(bob.ek); body = aead(hkdf(ss), MSG)
        return ct + body, {"kem": len(ct), "aead": len(body)}
    if scheme in ("X25519+ML-KEM-768", "X25519+ML-KEM-768 + ML-DSA-65", "X25519 + Ed25519"):
        e = x25519.X25519PrivateKey.generate(); epk = e.public_key().public_bytes_raw()
        ssx = e.exchange(bob.x.public_key())
        if "ML-KEM" in scheme:
            ssm, ct = ML_KEM_768.encaps(bob.ek)
        else:
            ssm, ct = b"", b""
        body = aead(hkdf(ssx + ssm), MSG)
        core = epk + ct + body; parts = {"kem": len(epk) + len(ct), "aead": len(body)}
        if "ML-DSA" in scheme:
            sig = ML_DSA_65.sign(alice.mldsa_sk, core); parts["signature"] = len(sig); core += sig
        elif "Ed25519" in scheme:
            sig = alice.ed.sign(core); parts["signature"] = len(sig); core += sig
        return core, parts
    raise ValueError(scheme)

SCHEMES = ["X25519", "X25519 + Ed25519", "RSA-2048", "ML-KEM-768", "X25519+ML-KEM-768", "X25519+ML-KEM-768 + ML-DSA-65"]

def frame(payload):
    return len(payload).to_bytes(2, "big") + payload

def to_bits(b):
    return np.unpackbits(np.frombuffer(b, np.uint8)).astype(np.int16)

def hndl_checks(bob, alice):
    out = {}
    p, _ = seal("RSA-2048", bob, alice)
    k = bob.rsa.decrypt(p[:256], OAEP); out["RSA-2048: Bob decrypts"] = unaead(k, p[256:]) == MSG
    shor_rsa = bob.rsa
    out["RSA-2048: attacker with Shor decrypts"] = unaead(shor_rsa.decrypt(p[:256], OAEP), p[256:]) == MSG
    p, _ = seal("X25519", bob, alice)
    epk = x25519.X25519PublicKey.from_public_bytes(p[:32])
    out["X25519: Bob decrypts"] = unaead(hkdf(bob.x.exchange(epk)), p[32:]) == MSG
    shor_x = x25519.X25519PrivateKey.from_private_bytes(bob.x.private_bytes_raw())
    out["X25519: attacker with Shor decrypts"] = unaead(hkdf(shor_x.exchange(epk)), p[32:]) == MSG
    p, _ = seal("X25519+ML-KEM-768", bob, alice)
    epk = x25519.X25519PublicKey.from_public_bytes(p[:32]); ct = p[32:32 + 1088]; body = p[32 + 1088:]
    ssx = bob.x.exchange(epk)
    out["Hybrid: Bob decrypts"] = unaead(hkdf(ssx + ML_KEM_768.decaps(bob.dk, ct)), body) == MSG
    try:
        unaead(hkdf(ssx + os.urandom(32)), body); ok = True
    except InvalidTag:
        ok = False
    out["Hybrid: attacker with Shor decrypts (only breaks X25519)"] = ok
    p, parts = seal("X25519+ML-KEM-768 + ML-DSA-65", bob, alice)
    out["ML-DSA-65: signature verifies"] = ML_DSA_65.verify(alice.mldsa_pk, p[:-parts["signature"]], p[-parts["signature"]:])
    return out

def load(folder, crop=None):
    out = []; groups = []
    for gi, f in enumerate(sorted(glob.glob(f"{folder}/*.png"))):
        g = np.array(Image.open(f).convert("L"))
        if crop:
            h, w = g.shape
            for i in range(0, h - crop + 1, crop):
                for j in range(0, w - crop + 1, crop):
                    out.append(g[i:i + crop, j:j + crop]); groups.append(gi)
        else:
            out.append(g); groups.append(gi)
    return out, np.array(groups)

def auc(neg, pos, gneg, gpos):
    neg = np.asarray(neg); pos = np.asarray(pos)
    m = gpos[:, None] != gneg[None, :]
    gt = ((pos[:, None] > neg[None, :]) & m).sum(); eq = ((pos[:, None] == neg[None, :]) & m).sum()
    return float((gt + 0.5 * eq) / m.sum())

def auc_boot(neg, pos, groups, rng, B=1000):
    neg = np.asarray(neg); pos = np.asarray(pos); ug = np.unique(groups); out = []
    for _ in range(B):
        pick = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in pick])
        lab = groups[idx]
        out.append(auc(neg[idx], pos[idx], lab, lab))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

def run(folder):
    bob, alice = Bob(), Alice()
    checks = hndl_checks(bob, alice)
    sizes = {}
    for s in SCHEMES:
        p, parts = seal(s, bob, alice); sizes[s] = {"total_framed": len(frame(p)), **parts}
    rng = np.random.default_rng(42)
    results = {"checks": checks, "sizes": sizes, "sets": {}}
    for setname, (covers, groups) in (("Kodak full 768x512", load(folder)), ("Kodak crops 256x256", load(folder, 256))):
        npx = covers[0].size
        sc = {d: [fn(x) for x in covers] for d, fn in DETECTORS.items()}
        res = {"n_covers": len(covers), "n_photos": int(len(np.unique(groups))), "pixels": npx, "cover_scores": {d: [float(v) for v in vv] for d, vv in sc.items()}, "cover_scores_mean": {d: float(np.mean(v)) for d, v in sc.items()}, "schemes": {}}
        for mode in ("lsbr", "lsbm"):
            for s in SCHEMES:
                st = {d: [] for d in DETECTORS}; roundtrip = True
                for x in covers:
                    p, _ = seal(s, bob, alice); fb = frame(p); bits = to_bits(fb); key = rng.bytes(32)
                    y, _ = embed(x, bits, key, mode)
                    got = np.packbits(extract(y, len(bits), key).astype(np.uint8)).tobytes()
                    roundtrip &= (got == fb)
                    for d, fn in DETECTORS.items():
                        st[d].append(fn(y))
                rate = len(bits) / npx
                row = {"rate_bpp": rate, "roundtrip_ok": bool(roundtrip)}
                for d in DETECTORS:
                    a = auc(sc[d], st[d], groups, groups)
                    lo, hi = auc_boot(sc[d], st[d], groups, rng)
                    thr = np.percentile(sc[d], 95)
                    row[d] = {"auc": a, "auc_lo": lo, "auc_hi": hi, "scores_stego": [float(v) for v in st[d]],
                              "tpr_at_fpr5": float(np.mean(np.asarray(st[d]) > thr)), "est_mean": float(np.mean(st[d]))}
                res["schemes"][f"{mode}|{s}"] = row
                best = max(DETECTORS, key=lambda d: row[d]["auc"])
                print(f"[{setname}] {mode} {s:32s} rate={rate:.4f} bpp  " +
                      "  ".join(f"{d}: AUC {row[d]['auc']:.3f} [{row[d]['auc_lo']:.2f},{row[d]['auc_hi']:.2f}] TPR@5%={row[d]['tpr_at_fpr5']:.2f}" for d in DETECTORS) +
                      f"  roundtrip={roundtrip}", flush=True)
        results["sets"][setname] = res
    return results

if __name__ == "__main__":
    r = run(sys.argv[1])
    print("\nSIZES (bytes, measured):")
    for s, v in r["sizes"].items():
        print(f"  {s:32s} {v}")
    print("\nCHECKS:")
    for k, v in r["checks"].items():
        print(f"  {k}: {v}")
    json.dump(r, open(sys.argv[2] if len(sys.argv) > 2 else "democ_results.json", "w"), indent=1, default=float)
