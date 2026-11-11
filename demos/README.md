# Demos

Six demos that run offline on a laptop. No network or QPU access is needed: the hardware demos analyze the raw data of the published IBM jobs.

## Setup

From the repository root:

```
pip install numpy pillow cryptography kyber-py dilithium-py conseal sealwatch qiskit qiskit-aer qiskit-ibm-runtime
cd demos
chmod +x run_demos.sh
./run_demos.sh          # all demos, in order
./run_demos.sh 2b       # a single demo: 1, 2a, 2b, 3, 3b, 4
```

Expected layout: `demos/` next to `scripts/`, `results/` and `data/BOSSbase_1-1.01/`.

Environment variables: `PY` (Python interpreter, default `python3`), `BOSS` (BOSSbase folder), `K` (images in demo 2b, default 40), `K4` (images in demo 4, default 200).

## Demos

| ID | Script | Time* | What it computes |
|---|---|---|---|
| 1 | `demo1_key.py` | <1 s | Hides a real X25519 + ML-KEM-768 payload (1,406 B) in a BOSSbase image with a 256-bit stego key; extracts it with the right key and with a key differing in one bit. |
| 2a | `demo2_shor.py` | <1 s | Payload size per scheme; decryption of harvested RSA-2048, X25519 and hybrid payloads given the keys Shor would recover (modeled as an oracle). |
| 2b | `demo2_detector.py` | 11 s | SRMQ1 + FLD ensemble detector, trained on the 1,000 training images, applied to K test images it has not seen: covers, LSB with the real encrypted payload, and HILL at the same rate. |
| 3 | `demo3_chips.py` | 1 s | Per job: message recovery per shot, likelihood-ratio warden on held-out shots (one split), NEQR 4×4 fidelity and hidden-bit recovery. |
| 3b | `demo3b_simulator.py` | 5 s | The same NEQR 4×4 circuit in a noiseless simulator, a FakeKingston noisy simulator, and the ibm_fez job. |
| 4 | `demo4_srl.py` | 6 s | Square-root law on K4 images: WS detector error for fixed-rate, √N and fixed-size payloads at four crop sizes. |

\* Measured on an Apple Silicon laptop.

## Files

- `run_demos.sh`: runs the demos in order.
- `detectors.npz`: weights of the four ensembles used in demo 2b (random subspaces, FLD weights and thresholds). Predictions match `sealwatch` exactly on the 1,000 test images.
- `prepare_detector.py`: regenerates `detectors.npz` from the feature files written by `scripts/boss_steganalysis.py`.
- `_common.py`: shared helpers.

## Notes on the output

- Demo 2b uses a fixed seed and gives the same figures on every run. With K = 40 images the P_E shown varies by about ±0.08 from the reference measured on 1,000 images, which is printed alongside.
- In demo 2b, LSB embeds the actual encrypted payload; HILL is simulated at the same rate with `conseal` (optimal coding).
- Demo 3 uses a single train/test split, so the low-rate warden error varies between jobs. The 20-split results are in `results/*/demoA_eve*`.
- In demo 3b a single 4×4 image carries 16 hidden bits (±12 points); demo 3 aggregates 64 bits per job.
- Demo 4 with K4 = 200 varies by about ±0.04 from the 4,000-image reference in `results/steganalysis_BOSSbase/boss_srl_results.json`.
