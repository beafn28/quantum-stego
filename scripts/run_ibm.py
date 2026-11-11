#!/usr/bin/env python3
import argparse, json, time, datetime
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import StabilizerState

def rep3(msg):
    d = QuantumRegister(3, "d"); a = QuantumRegister(2, "a"); c = ClassicalRegister(2, "s")
    qc = QuantumCircuit(d, a, c, name=f"A1_rep3_{msg}")
    qc.cx(d[0], d[1]); qc.cx(d[0], d[2])
    err = {"00": None, "01": 0, "10": 1, "11": 2}[msg]
    if err is not None:
        qc.x(d[err])
    qc.cx(d[0], a[0]); qc.cx(d[1], a[0])
    qc.cx(d[1], a[1]); qc.cx(d[2], a[1])
    qc.measure(a, c)
    return qc, {"00": "00", "01": "01", "10": "11", "11": "10"}[msg]

STABS = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
_prep5 = StabilizerState.from_stabilizer_list([s[::-1] for s in STABS] + ["ZZZZZ"]).clifford.to_circuit()
def _syn(e):
    if e is None:
        return "0000"
    p, i = e
    return "".join("1" if (st[i] != "I" and st[i] != p) else "0" for st in STABS)
_SYN2ERR = {}
for _e in [None] + [(p, i) for i in range(5) for p in "XYZ"]:
    _SYN2ERR.setdefault(_syn(_e), _e)
assert len(_SYN2ERR) == 16
def perfect5(msg):
    d = QuantumRegister(5, "d"); a = QuantumRegister(4, "a"); c = ClassicalRegister(4, "s")
    qc = QuantumCircuit(d, a, c, name=f"A2_perfect5_{msg}")
    qc.compose(_prep5, d, inplace=True)
    e = _SYN2ERR[msg]
    if e:
        getattr(qc, e[0].lower())(d[e[1]])
    for j, st in enumerate(STABS):
        qc.h(a[j])
        for i, p in enumerate(st):
            if p == "X": qc.cx(a[j], d[i])
            elif p == "Z": qc.cz(a[j], d[i])
        qc.h(a[j]); qc.measure(a[j], c[j])
    return qc, msg[::-1]

def neqr_stego(img, msg_bits, q, tag):
    N = len(img); n = int(np.log2(N))
    pos = QuantumRegister(n, "y"); col = QuantumRegister(q, "c")
    qc = QuantumCircuit(pos, col, name=tag)
    qc.h(pos)
    stego = []
    for k, v in enumerate(img):
        stego.append((v & ~1) | msg_bits[k])
        flips = [i for i in range(n) if not (k >> i) & 1]
        bits = [b for b in range(q) if (v >> b) & 1]
        emb = (v & 1) != msg_bits[k]
        if not bits and not emb:
            continue
        for i in flips: qc.x(pos[i])
        for b in bits: qc.mcx(list(pos), col[b])
        if emb: qc.mcx(list(pos), col[0])
        for i in flips: qc.x(pos[i])
    qc.measure_all()
    return qc, stego

BATCHES = {
    1: {"seed": 2026, "baseline_extra": 0, "reps": [(1, 2, 2), (2, 2, 4), (2, 4, 4), (2, 8, 4), (3, 4, 2), (3, 8, 2), (4, 4, 2)]},
    2: {"seed": 2027, "baseline_extra": 4, "reps": [(1, 2, 4), (2, 2, 8), (2, 4, 8), (2, 8, 8), (3, 4, 6), (3, 8, 6), (4, 4, 4)]},
}

def build_all(batch=1):
    cfg = BATCHES[batch]
    rng = np.random.default_rng(cfg["seed"])
    circs, meta = [], []
    for m in ["00", "01", "10", "11"]:
        qc, exp = rep3(m); circs.append(qc); meta.append({"demo": "A1", "msg": m, "expected": exp})
    for k in range(16):
        m = format(k, "04b"); qc, exp = perfect5(m); circs.append(qc); meta.append({"demo": "A2", "msg": m, "expected": exp})
    for _ in range(cfg["baseline_extra"]):
        qc, exp = rep3("00"); circs.append(qc); meta.append({"demo": "A1", "msg": "00", "expected": exp})
        qc, exp = perfect5("0000"); circs.append(qc); meta.append({"demo": "A2", "msg": "0000", "expected": exp})
    for n, q, reps in cfg["reps"]:
        for r in range(reps):
            img = [int(x) for x in rng.integers(0, 2 ** q, 2 ** n)]
            msg = [int(x) for x in rng.integers(0, 2, 2 ** n)]
            tag = f"B_n{n}_q{q}_r{r}"
            qc, stego = neqr_stego(img, msg, q, tag)
            circs.append(qc)
            meta.append({"demo": "B", "pos_qubits": n, "gray_bits": q, "img": img, "msg": msg, "stego": stego})
    return circs, meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ibm_kingston")
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-dd", action="store_true", help="skip the dynamical-decoupling variant")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=1, choices=[1, 2], help="1 = first batch (with DD variant); 2 = new images, more repetitions, no DD variant")
    args = ap.parse_args()
    if args.batch == 2:
        args.no_dd = True
    if args.out is None:
        args.out = "ibm_results.json" if args.batch == 1 else "ibm_results_batch2.json"

    from qiskit_ibm_runtime import SamplerV2 as Sampler
    if args.dry_run:
        from qiskit_ibm_runtime.fake_provider import FakeKingston
        backend = FakeKingston(); mode = backend
        print("[DRY RUN] FakeKingston noise-model SIMULATOR: not real hardware")
    else:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()
        backend = service.backend(args.backend); mode = backend
        st = backend.status()
        print(f"[HW] {backend.name}: operational={st.operational} pending_jobs={st.pending_jobs}")

    circs, meta = build_all(args.batch)
    isa = transpile(circs, backend, optimization_level=3, seed_transpiler=11)
    for c, m in zip(isa, meta):
        meas_phys = []
        for inst in c.data:
            if inst.operation.name == "measure":
                meas_phys.append(c.find_bit(inst.qubits[0]).index)
        m["measured_physical_qubits"] = meas_phys
        m["depth"] = c.depth(); m["depth_2q"] = c.depth(lambda i: len(i.qubits) == 2)
        m["n2q"] = sum(1 for i in c.data if len(i.qubits) == 2)
        try:
            m["duration_s"] = c.estimate_duration(backend.target, unit="s")
        except Exception:
            m["duration_s"] = None
    allq = sorted({q for m in meta for q in m["measured_physical_qubits"]})

    groups = [allq[i:i + 8] for i in range(0, len(allq), 8)]
    cal = []
    for g in groups:
        for flip in (0, 1):
            qc = QuantumCircuit(backend.num_qubits, len(g), name=f"cal_{g[0]}_{flip}")
            if flip:
                qc.x(g)
            qc.measure(g, list(range(len(g))))
            cal.append(qc)
    cal_isa = transpile(cal, backend, optimization_level=0, initial_layout=list(range(backend.num_qubits)))
    variants = [("raw", False)] + ([] if args.no_dd else [("dd", True)])
    results = {"backend": backend.name, "dry_run": args.dry_run, "shots": args.shots,
               "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "calib_groups": groups, "batch": args.batch,
               "backend_calibration": str(getattr(backend.properties(), "last_update_date", None)) if hasattr(backend, "properties") else None,
               "meta": meta, "variants": {}}
    for vname, dd in variants:
        sampler = Sampler(mode=mode)
        sampler.options.default_shots = args.shots
        if not args.dry_run:
            sampler.options.dynamical_decoupling.enable = dd
            if dd:
                sampler.options.dynamical_decoupling.sequence_type = "XpXm"
        t0 = time.time()
        job = sampler.run(list(isa) + list(cal_isa))
        print(f"[{vname}] job_id={job.job_id()} ... waiting")
        res = job.result()
        counts = [r.data[list(r.data.keys())[0]].get_counts() if len(r.data.keys()) == 1
                  else _merge_regs(r) for r in res]
        usage = None
        try:
            usage = job.usage()
        except Exception:
            try: usage = job.metrics().get("usage", {})
            except Exception: pass
        results["variants"][vname] = {"job_id": job.job_id(), "wall_s": time.time() - t0,
                                      "qpu_usage": usage, "counts": counts[:len(isa)],
                                      "cal_counts": counts[len(isa):]}
        print(f"[{vname}] done. usage={usage}")
        json.dump(results, open(args.out, "w"), indent=1, default=str)
    print(f"Saved to {args.out}")

def _merge_regs(r):
    regs = list(r.data.keys())
    bits = [getattr(r.data, k).get_bitstrings() for k in regs]
    out = {}
    for parts in zip(*bits):
        s = " ".join(reversed(parts)); out[s] = out.get(s, 0) + 1
    return out

if __name__ == "__main__":
    main()
