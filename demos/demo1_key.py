#!/usr/bin/env python3
import sys, os, numpy as np
from PIL import Image
import _common as c
import democ
from stegdet import embed, extract
from kyber_py.ml_kem import ML_KEM_768
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.exceptions import InvalidTag

def unseal(bob, framed):
    n = int.from_bytes(framed[:2], "big"); p = framed[2:2 + n]
    epk = x25519.X25519PublicKey.from_public_bytes(p[:32]); ct = p[32:32 + 1088]; body = p[32 + 1088:]
    return democ.unaead(democ.hkdf(bob.x.exchange(epk) + ML_KEM_768.decaps(bob.dk, ct)), body)

def main(img):
    x = np.array(Image.open(img).convert("L"))
    bob, alice = democ.Bob(), democ.Alice()
    payload, _ = democ.seal("X25519+ML-KEM-768", bob, alice)
    framed = democ.frame(payload); bits = democ.to_bits(framed)
    key = os.urandom(32)
    y, _ = embed(x, bits, key, mode="lsbr")
    c.title("DEMO 1 - Grover against the stego key")
    print(f"Image: {os.path.basename(img)} ({x.shape[1]}x{x.shape[0]}), hybrid X25519+ML-KEM-768 payload = {len(framed)} B")
    print(f"Stego key: 256 bits  {key.hex()[:16]}...  | pixels changed: {(y != x).mean() * 100:.2f}%")

    got = np.packbits(extract(y, len(bits), key)).tobytes()
    print(f"\n[correct key]      matching bits: {np.mean(extract(y, len(bits), key) == bits) * 100:.1f}%")
    print(f"  message: {unseal(bob, got)[:60].decode()}...")

    bad = bytearray(key); bad[0] ^= 1; bad = bytes(bad)
    xb = extract(y, len(bits), bad)
    print(f"\n[key with 1 bit flipped]   matching bits: {np.mean(xb == bits) * 100:.1f}%  (chance = 50%)")
    try:
        unseal(bob, np.packbits(xb).tobytes()); res = "decrypts (it should not)"
    except (InvalidTag, ValueError, IndexError):
        res = "does not decrypt: the AES-GCM authenticator rejects it"
    print(f"  result: {res}")
    print(f"\n{c.GREY}Grover reduces a search over 2^256 keys to about 2^128 queries to an oracle that recognizes a correct")
    print(f"extraction. 2^128 is still out of reach. Shor does not apply: the stego key is not a factoring or discrete-log problem.{c.END}")

if __name__ == "__main__":
    main(sys.argv[1])
