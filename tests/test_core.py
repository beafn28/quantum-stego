import glob, json, os, sys
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import analyze
import demoA_eve_empirical as eve
import democ
import stegdet
import warden_cross_run as wcr
import warden_theory as wt

RESULTS = os.path.join(ROOT, "results")
RUN_FILES = [os.path.join(RESULTS, rel) for _, rel in wcr.RUNS]


@pytest.mark.parametrize("mode", ["lsbr", "lsbm"])
def test_embed_extract_roundtrip(mode):
    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    bits = rng.integers(0, 2, 500).astype(np.int16)
    key = rng.bytes(32)
    y, pos = stegdet.embed(x, bits, key, mode=mode)
    assert np.array_equal(stegdet.extract(y, len(bits), key), bits)
    assert np.max(np.abs(y.astype(int) - x.astype(int))) <= 1
    assert np.count_nonzero(y != x) <= len(bits)


def test_wrong_key_does_not_extract():
    rng = np.random.default_rng(2)
    x = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    bits = rng.integers(0, 2, 1000).astype(np.int16)
    y, _ = stegdet.embed(x, bits, rng.bytes(32))
    wrong = stegdet.extract(y, len(bits), rng.bytes(32))
    assert 0.4 < np.mean(wrong == bits) < 0.6


def test_neqr_metrics_ideal_and_uniform():
    stego = [0, 1, 2, 3]
    ideal = {format(stego[k], "02b") + format(k, "02b"): 100 for k in range(4)}
    m = analyze.neqr_metrics(ideal, stego, 2, 2)
    assert m["fid"] == pytest.approx(1.0) and m["msg_acc"] == 1.0 and m["pix_acc"] == 1.0
    uniform = {format(s, "04b"): 10 for s in range(16)}
    assert analyze.neqr_metrics(uniform, stego, 2, 2)["fid"] == pytest.approx(0.25)


def test_pe_extremes():
    rng = np.random.default_rng(3)
    P = np.array([0.7, 0.1, 0.1, 0.1])
    llr = np.log(P / P)
    assert eve.pe_for_n(200, 1.0, P, P, llr, 2000, rng)[0] == pytest.approx(0.5, abs=0.05)
    Q = np.array([0.1, 0.1, 0.1, 0.7])
    assert eve.pe_for_n(200, 1.0, P, Q, np.log(Q / P), 2000, rng)[0] < 1e-3


def test_n_needed_decreases_with_embedding_fraction():
    rng = np.random.default_rng(4)
    P = np.array([0.9, 0.04, 0.03, 0.03]); Q = np.array([0.5, 0.2, 0.2, 0.1])
    n = {}
    for f in (1.0, 0.3):
        n[f] = eve.n_needed(f, P, Q, np.log(((1 - f) * P + f * Q) / P), rng, trials=2000)
    assert n[1.0] < n[0.3]


def test_chernoff_properties():
    p = np.array([0.5, 0.3, 0.2]); q = np.array([0.2, 0.3, 0.5])
    assert wt.chernoff(p, p) == pytest.approx(0.0, abs=1e-6)
    assert wt.chernoff(p, q) == pytest.approx(wt.chernoff(q, p), rel=1e-4)
    bhattacharyya = -np.log(np.sum(np.sqrt(p * q)))
    assert wt.chernoff(p, q) >= bhattacharyya - 1e-9
    assert wt.n_bound(wt.chernoff(p, q)) * wt.chernoff(p, q) == pytest.approx(np.log(50))


def test_profile_and_tv():
    base = np.array([90, 5, 3, 2]); msgs = [np.array([40, 30, 20, 10]), np.array([50, 25, 15, 10])]
    P0, Q = wcr.prof(base, msgs)
    assert P0.sum() == pytest.approx(1.0) and Q.sum() == pytest.approx(1.0)
    assert wcr.tv(P0, P0) == 0.0 and 0.0 < wcr.tv(P0, Q) <= 1.0


@pytest.mark.parametrize("path", RUN_FILES)
def test_raw_data_integrity(path):
    res = json.load(open(path))
    counts = res["variants"]["raw"]["counts"]
    assert len(counts) == len(res["meta"])
    assert all(sum(c.values()) == res["shots"] for c in counts)
    for m in res["meta"]:
        if m["demo"] in ("A1", "A2"):
            assert len(m["expected"]) == (2 if m["demo"] == "A1" else 4)
    assert not res["dry_run"]


def test_payload_sizes_and_hybrid_property():
    bob, alice = democ.Bob(), democ.Alice()
    sizes = {name: len(democ.seal(name, bob, alice)[0]) for name in democ.SCHEMES}
    assert sizes == {"X25519": 316, "X25519 + Ed25519": 380, "RSA-2048": 540, "ML-KEM-768": 1372,
                     "X25519+ML-KEM-768": 1404, "X25519+ML-KEM-768 + ML-DSA-65": 4713}
    assert democ.hndl_checks(bob, alice) == {
        "RSA-2048: Bob decrypts": True,
        "RSA-2048: attacker with Shor decrypts": True,
        "X25519: Bob decrypts": True,
        "X25519: attacker with Shor decrypts": True,
        "Hybrid: Bob decrypts": True,
        "Hybrid: attacker with Shor decrypts (only breaks X25519)": False,
        "ML-DSA-65: signature verifies": True,
    }
