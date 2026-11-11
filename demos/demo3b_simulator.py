#!/usr/bin/env python3
import sys, json, time, numpy as np
import _common as c
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeKingston
from analyze import neqr_metrics
from run_ibm import neqr_stego

def main(path, idx=0):
    res = json.load(open(path)); meta = res["meta"]; C = res["variants"]["raw"]["counts"]
    cases = [(m, cnt) for m, cnt in zip(meta, C) if m["demo"] == "B" and m["pos_qubits"] == 4 and m["gray_bits"] == 4]
    m, cnt = cases[idx]
    qc, stego = neqr_stego(m["img"], m["msg"], 4, "B_demo"); assert stego == m["stego"]
    c.title(f"DEMO 3b - 4x4 stego image (16 pixels, 16 hidden bits): simulator vs {res['backend']}")
    rows = []
    t = time.time()
    ideal = AerSimulator().run(transpile(qc, AerSimulator(), optimization_level=1), shots=4000, seed_simulator=1).result().get_counts()
    rows.append(("noiseless simulator", ideal, time.time() - t))
    t = time.time(); fake = FakeKingston(); noisy = AerSimulator.from_backend(fake)
    tq = transpile(qc, fake, optimization_level=3, seed_transpiler=11)
    rows.append((f"FakeKingston noisy simulator ({tq.num_nonlocal_gates()} 2q gates)",
                 noisy.run(tq, shots=4000, seed_simulator=1).result().get_counts(), time.time() - t))
    rows.append((f"real hardware {res['backend']} (job {res['variants']['raw']['job_id']})", cnt, None))
    print(f"{'':58} {'fidelity':>9} {'hidden bits':>13}")
    for name, counts, dt in rows:
        cc = {s.replace(' ', ''): v for s, v in counts.items()}
        r = neqr_metrics(cc, stego, 4, 4)
        print(f"{name:58} {r['fid'] * 100:>8.1f}% {r['msg_acc'] * 100:6.0f}% of 16" + (f"  {c.GREY}[{dt:.0f} s]{c.END}" if dt else ""))
    print(f"{c.GREY}Chance: fidelity 6.25%, hidden bits 50%. The noisy simulator is more optimistic than the real chip.{c.END}")

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
