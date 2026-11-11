# Does Quantum Help or Hurt Steganography?

Code, raw data, and demos for *Does Quantum Help or Hurt Steganography?*.

The project measures how quantum computing affects steganography in four roles: as a detector, as a breaker of the cryptography that wraps a hidden payload, as a carrier on a quantum processor, and as a carrier on optical channels. The first three are measured on IBM quantum hardware and on the BOSSbase image set. The fourth relies on published work and is not reproduced here.

## Contents

1. [Summary](#summary)
2. [Experiment A: steganography in QEC syndromes](#experiment-a-steganography-in-qec-syndromes)
3. [Experiment B: NEQR image steganography](#experiment-b-neqr-image-steganography)
4. [Experiment C: detectability of post-quantum payloads](#experiment-c-detectability-of-post-quantum-payloads)
5. [Intervals, theoretical bound and error budget](#intervals-theoretical-bound-and-error-budget)
6. [Square-root law](#square-root-law)
7. [Repository layout](#repository-layout)
8. [Requirements](#requirements)
9. [Reproducing the results](#reproducing-the-results)
10. [Demos](#demos)
11. [Limitations](#limitations)
12. [References](#references)
13. [License](#license)

## Summary

| Role of quantum | Result | Evidence |
|---|---|---|
| Detector | No known advantage. Shor does not apply to a stego key; Grover at best leaves a 256-bit key at 128 bits; the quantum steganalysis results found in the literature are simulation-only. | Literature; `demos/demo1_key.py` |
| Payload breaker | RSA- and ECC-wrapped payloads are open to harvest-now-decrypt-later. A hybrid ML-KEM payload is not, at a detectability cost that depends on the embedding method. | Experiment C |
| Carrier on a QPU | Bits survive in error syndromes, but a warden who knows the chip's noise detects them within 5–11 codewords. A 4×4 NEQR stego image is indistinguishable from random output. | Experiments A and B, three IBM chips |
| Carrier on optical channels | Covert communication is provable against physical adversaries (Bash et al., 2015); capacity follows the square-root law. | Literature; square-root law measured on BOSSbase |

## Experiment A: steganography in QEC syndromes

The message is encoded as a deliberate Pauli error on a quantum error-correcting code and read back from the syndrome (Gea-Banacloche, 2002; Shaw and Brun, 2011).

- Codes: 3-qubit repetition code (2 bits per codeword) and [[5,1,3]] code (4 bits per codeword).
- 4,000 shots per circuit.
- Metric: probability of recovering the message from a single shot, without readout mitigation.

| Backend | Date | Job ID | QPU time | Repetition | [[5,1,3]] |
|---|---|---|---|---|---|
| ibm_kingston | 2026-11-10 | `dbpob88qtr0c738eojog` | 55 s | 92.6% | 78.7% |
| ibm_kingston | 2026-11-11 | `dbq0vfgou4as73cudb70` | 94 s | 92.6% | 81.0% |
| ibm_fez | 2026-11-11 | `dbq44joqtr0c738fab50` | 93 s | 92.4% | 66.5% |
| ibm_marrakesh | 2026-11-11 | `dbq488gou4as73cuiag0` | 96 s | 94.8% | 57.6% |

All three backends are IBM Heron processors with 156 qubits. The 2026-11-10 file also contains a dynamical-decoupling variant (job `dbpocugou4as73cu0n60`, 55 s). FakeKingston noisy simulator for comparison: 97.7% and 88.2%.

**Warden.** The warden knows the chip's natural syndrome distribution and applies a likelihood-ratio test, trained on half of the real shots and evaluated on the other half, over 20 random splits (`scripts/demoA_eve_splits.py`).

| Backend | Date | Codewords for 99% detection, message in every codeword (repetition / [[5,1,3]]) | Warden failures out of 20 splits, message in 1% of codewords (repetition / [[5,1,3]]) |
|---|---|---|---|
| ibm_kingston | 2026-11-10 | 7–9 / 5–7 | 12 / 14 (2,000-shot profile) |
| ibm_kingston | 2026-11-11 | 7–9 / 5–6 | 6 / 9 |
| ibm_fez | 2026-11-11 | 7–9 / 8–9 | 6 / 11 |
| ibm_marrakesh | 2026-11-11 | 7–8 / 10–11 | 2 / 11 |

At 1% rate the warden needs tens of thousands of codewords and often fails with a finite chip profile. Low-rate stealth therefore depends on how well the warden knows the channel, which is consistent with the Shaw–Brun condition.

**Warden transfer between runs** (`scripts/warden_cross_run.py`, output in `results/cross_run_warden/`). The warden above is trained and tested on the same run. Here the likelihood ratio is built from one run and applied to another: 16 ordered pairs per code, of which 4 are same-run, 2 are the same chip (kingston, about 10 hours apart, same physical qubits) and 10 are across chips. Each value is the median over 20 random halvings of the test data (4,000 Monte-Carlo trials per point; quartiles in `cross_run_warden.txt`).

- *Cover distributions.* Total variation distance between the no-message syndrome distributions of two runs. Repetition code: 0.002 between the two kingston runs, 0.008 kingston–fez, 0.020 kingston–marrakesh, 0.025 fez–marrakesh (noise floor, two halves of one run: 0.003–0.008). [[5,1,3]]: 0.025 between the kingston runs (noise floor 0.010–0.024), 0.115–0.134 kingston–fez, 0.211–0.228 kingston–marrakesh, 0.104 fez–marrakesh. Probability of the all-zero syndrome in the covers, [[5,1,3]]: 0.81–0.82 kingston, 0.69 fez, 0.60 marrakesh.
- *Message in every codeword, 20 codewords:* both wardens below detect in all 32 pairs (P_E 0.00–0.01 with the fixed threshold).
- *Message in 1% of the codewords, 10,000 codewords, fixed threshold (statistic compared against 0):* P_E = 0.50 in 6 of 12 off-diagonal pairs for the repetition code and 12 of 12 for [[5,1,3]]. In these cells the warden flags every sequence or none of them (false alarms or misses equal to 1.00). Between the two kingston runs the repetition code gives P_E = 0.11 and 0.16 (same-run: 0.06–0.29); [[5,1,3]] gives 0.50 in both directions.
- *Same setting, threshold recalibrated on cover shots of the observed run (false-alarm target 5%).* Median true-positive rate:

Repetition code

| Profile from \ observed | kingston 11-10 | kingston 11-11 | fez 11-11 | marrakesh 11-11 |
|---|---|---|---|---|
| kingston 11-10 | 0.92 | 0.90 | 0.85 | 0.95 |
| kingston 11-11 | 0.86 | 0.91 | 0.86 | 0.94 |
| fez 11-11 | 0.84 | 0.90 | 0.92 | 0.95 |
| marrakesh 11-11 | 0.59 | 0.86 | 0.83 | 0.97 |

[[5,1,3]] code

| Profile from \ observed | kingston 11-10 | kingston 11-11 | fez 11-11 | marrakesh 11-11 |
|---|---|---|---|---|
| kingston 11-10 | 0.97 | 0.91 | 0.46 | 0.49 |
| kingston 11-11 | 0.37 | 0.95 | 0.46 | 0.50 |
| fez 11-11 | 0.45 | 0.89 | 0.55 | 0.53 |
| marrakesh 11-11 | 0.23 | 0.84 | 0.54 | 0.62 |

The achieved false-alarm rate is 0.00–0.11 in every cell except the kingston 11-10 same-run [[5,1,3]] one (0.25). Excluding the kingston 11-10 column, the spread within a column is at most 0.13: with the threshold recalibrated, detection depends mostly on the chip observed and little on the chip that supplied the profile. The kingston 11-10 column is lower because that run has 4,000 baseline shots against 20,000 in the others, so its calibration half (2,000 shots) places the threshold too high.

Caveats: four runs within 10 hours, so the same-chip result is one pair in two directions and says nothing about multi-day calibration drift; the 20 halvings reuse the same shots, so the quartiles measure the variation of the split and not of the run; both wardens know the embedding, and recalibration assumes covers from the observed channel are available. A plausible reason for the fixed-threshold failures is that a shift in the cover distribution moves the statistic at first order in the shift while the 1% signal enters at second order in the embedding rate; this was not isolated with a separate experiment.

## Experiment B: NEQR image steganography

LSB embedding on NEQR quantum images (Zhang et al., 2013). Metrics: fidelity of the measured distribution to the ideal stego image, and recovery rate of the hidden bits.

ibm_kingston, 2026-11-10:

| Image | Two-qubit gates | Noisy simulator | Hardware | Hidden bits recovered |
|---|---|---|---|---|
| 2×1 px, 2-bit | 1 | 98.7% | 97.5% | 100% |
| 2×2 px, 2-bit | 72 | 90.0% | 84.1% | 100% |
| 2×2 px, 4-bit | 110 | 80.9% | 69.1% | 100% |
| 2×2 px, 8-bit | 213 | 64.0% | 39.3% | 100% |
| 4×2 px, 4-bit | 448 | 50.6% | 28.1% | 100% |
| 4×2 px, 8-bit | 719 | 28.6% | 3.7% | 87.5% |
| 4×4 px, 4-bit | 1,595 | 13.9% | 6.1% | 50% |

4×4 image on every run (random output gives 6.25% fidelity and 50% bit recovery):

| Backend | Date | Fidelity | Hidden bits recovered |
|---|---|---|---|
| ibm_kingston | 2026-11-10 | 6.1% | 50.0% of 32 |
| ibm_kingston | 2026-11-11 | 6.3% | 48.4% of 64 |
| ibm_fez | 2026-11-11 | 6.2% | 48.4% of 64 |
| ibm_marrakesh | 2026-11-11 | 5.9% | 54.7% of 64 |

## Experiment C: detectability of post-quantum payloads

A 256-byte message is encrypted with AES-256-GCM, and the session key travels with each scheme. Payload sizes are taken from the libraries:

| Scheme | Payload |
|---|---|
| X25519 | 318 B |
| X25519 + Ed25519 | 382 B |
| RSA-2048 (OAEP) | 542 B |
| ML-KEM-768 | 1,374 B |
| X25519 + ML-KEM-768 | 1,406 B |
| X25519 + ML-KEM-768 + ML-DSA-65 | 4,715 B |

Given the private keys that Shor's algorithm would recover, the RSA-2048 and X25519 payloads decrypt and the hybrid payload does not (`scripts/democ.py`).

**Setup.** BOSSbase 1.01, 2,000 grayscale images of 512×512 pixels, split 1,000 / 1,000 for training and testing. Embedding with `conseal`. Detection with the SRMQ1 rich model and the FLD ensemble classifier (Kodovský, Fridrich, Holub, 2012) from `sealwatch`. Metric: P_E = min (P_FA + P_MD) / 2 on the test set, where 0.5 is chance.

| Embedding | X25519 | RSA-2048 | ML-KEM-768 | Hybrid + ML-DSA-65 |
|---|---|---|---|---|
| LSB replacement | 0.29 | 0.24 | 0.16 | 0.07 |
| LSB matching (±1) | 0.28 | 0.23 | 0.16 | 0.07 |
| HILL | 0.49 | 0.49 | 0.47 | 0.42 |

**Calibration.** S-UNIWARD with the same setup gives P_E = 0.23 at 0.4 bpp and 0.42 at 0.1 bpp, against about 0.18–0.20 and 0.37–0.40 published with the full SRM. The detector used here is slightly weaker than the state of the art, so the detectability figures are conservative.

## Intervals, theoretical bound and error budget

All of it is recomputed from the raw hardware data with `scripts/hardware_ci.py`, `scripts/warden_theory.py` and `scripts/error_budget.py` (outputs in `results/hardware_ci/`, `results/warden_theory/`, `results/error_budget/`).

**Confidence intervals.** 95% percentile intervals. Experiment A: two-level bootstrap (resample circuits, then binomial shots), 2,000 resamples. NEQR 4×4: resampling of circuits and multinomial shots, 400 resamples. Chance: 0.25 (repetition), 0.0625 ([[5,1,3]] and NEQR fidelity), 0.5 (hidden bits).

| Metric | kingston 11-10 | kingston 11-11 | fez 11-11 | marrakesh 11-11 |
|---|---|---|---|---|
| repetition recovery | 0.926 [0.915, 0.934] | 0.926 [0.914, 0.935] | 0.924 [0.914, 0.934] | 0.948 [0.941, 0.955] |
| [[5,1,3]] recovery | 0.787 [0.780, 0.794] | 0.810 [0.804, 0.817] | 0.665 [0.654, 0.675] | 0.576 [0.569, 0.583] |
| NEQR 4x4 fidelity | 0.061 [0.052, 0.070] | 0.063 [0.059, 0.067] | 0.062 [0.056, 0.066] | 0.059 [0.053, 0.063] |
| NEQR 4x4 hidden bits | 0.500 [0.375, 0.594] | 0.484 [0.344, 0.625] | 0.484 [0.375, 0.625] | 0.547 [0.422, 0.641] |

The four hidden-bit intervals (32 to 64 bits per run) and the four fidelity intervals contain chance. At these sample sizes a difference below about 10 points cannot be resolved; the data are consistent with chance, they do not prove equality.

**Theoretical bound for the warden.** For i.i.d. codewords, the likelihood-ratio test with exact knowledge of both distributions satisfies P_E ≤ 0.5·exp(−nC), with C the Chernoff information between the cover distribution and the stego mixture (1−f)·P0 + f·Q. Therefore n = ln(50)/C codewords always suffice for P_E ≤ 1%. The bound is computed from the full-run distributions (95% intervals in `warden_theory.txt`) and compared with the median over 20 train/test halvings of the real shots:

| Code | Run | n bound (f=1 / 0.1 / 0.01) | n measured, median (f=1 / 0.1 / 0.01) | Warden failures out of 20 (f=0.01) |
|---|---|---|---|---|
| repetition | kingston 11-10 | 11 / 579 / 42,628 | 8 / 444 / 92,160 | 12 |
| repetition | kingston 11-11 | 11 / 579 / 42,310 | 8 / 424 / 37,632 | 8 |
| repetition | fez 11-11 | 11 / 565 / 40,006 | 8 / 404 / 39,680 | 6 |
| repetition | marrakesh 11-11 | 10 / 428 / 26,943 | 7 / 300 / 28,416 | 2 |
| [[5,1,3]] | kingston 11-10 | 8 / 602 / 42,858 | 6 / 488 / 104,448 | 14 |
| [[5,1,3]] | kingston 11-11 | 7 / 464 / 29,109 | 5 / 328 / 25,472 | 8 |
| [[5,1,3]] | fez 11-11 | 12 / 1,033 / 86,381 | 8 / 772 / 80,896 | 11 |
| [[5,1,3]] | marrakesh 11-11 | 15 / 1,362 / 119,222 | 10 / 1,000 / 192,512 | 11 |

The bound lies above the measured median at f = 1 and f = 0.1 in all eight cases, as an upper bound must. C falls by a factor of 43–93 from f = 1 to f = 0.1 and by 63–88 from f = 0.1 to f = 0.01 (an f² law would give 100), so the number of codewords needed grows roughly as 1/f²; this is the square-root law in this channel. At f = 0.01 the measured median exceeds the bound by the largest factors for kingston 11-10, the run with the smallest profile (2,000 training shots). The profile size as the cause was not tested separately.

**Error budget of the zero-message circuits.** The readout matrices measured in each run give the success probability that readout error alone would allow. The remainder is expressed as an effective error per two-qubit gate under a multiplicative model, success = readout × (1 − ε)^n2q. It absorbs gate, idle and crosstalk errors and is not a hardware gate error; it differs between the two codes on the same chip, so the model is descriptive.

| Run | Code | Measured | Readout only | Effective error per two-qubit gate [95%] |
|---|---|---|---|---|
| kingston 11-10 | repetition | 0.935 | 0.998 | 0.0054 [0.0047, 0.0060] |
| kingston 11-10 | [[5,1,3]] | 0.807 | 0.994 | 0.0034 [0.0032, 0.0036] |
| kingston 11-11 | repetition | 0.936 | 0.999 | 0.0055 [0.0052, 0.0058] |
| kingston 11-11 | [[5,1,3]] | 0.824 | 0.983 | 0.0029 [0.0028, 0.0030] |
| fez 11-11 | repetition | 0.935 | 0.996 | 0.0053 [0.0050, 0.0056] |
| fez 11-11 | [[5,1,3]] | 0.693 | 0.990 | 0.0060 [0.0059, 0.0062] |
| marrakesh 11-11 | repetition | 0.955 | 0.995 | 0.0034 [0.0032, 0.0037] |
| marrakesh 11-11 | [[5,1,3]] | 0.596 | 0.943 | 0.0077 [0.0075, 0.0079] |

Readout error accounts for at most about 6% of the loss (lowest readout-only value 0.943, [[5,1,3]] on marrakesh).

## Square-root law

4,000 BOSSbase images, central crops from 64 to 512 pixels, LSB replacement, WS detector without training (`scripts/boss_srl.py`). Detector error P_E:

| Payload | 64×64 | 128×128 | 256×256 | 512×512 |
|---|---|---|---|---|
| Fixed rate, 0.02 bpp | 0.43 | 0.37 | 0.26 | 0.14 |
| Proportional to √N | 0.15 | 0.14 | 0.14 | 0.14 |
| Fixed, 10,992 bits (ML-KEM-768) | 0.01 | 0.00 | 0.01 | 0.05 |

The fixed-rate and √N policies coincide at 512×512 by construction. 10,992 bits do not fit in a 64×64 cover (4,096 pixels), so that cell uses 1.0 bpp; the other columns use 0.67, 0.17 and 0.04 bpp.

## Repository layout

```
.
├── scripts/
│   ├── run_ibm.py               Builds and submits the circuits of experiments A and B
│   ├── analyze.py               Metrics per experiment, raw and with readout mitigation
│   ├── demoA_eve_empirical.py   Likelihood-ratio warden on held-out shots
│   ├── demoA_eve_splits.py      Warden over 20 train/test splits
│   ├── warden_cross_run.py      Warden profile transferred between runs and chips
│   ├── warden_theory.py         Chernoff bound against the measured warden
│   ├── hardware_ci.py           Bootstrap intervals of the hardware metrics
│   ├── error_budget.py          Readout vs. remaining error per run
│   ├── reproduce_offline.sh     Tests plus regeneration and comparison of the stored analyses
│   ├── democ.py                 Cryptographic payloads and decryption checks
│   ├── stegdet.py               Keyed LSB embedding and extraction
│   ├── boss_steganalysis.py     Experiment C (SRMQ1 + ensemble)
│   ├── boss_calibration.py      Detector calibration with S-UNIWARD
│   └── boss_srl.py              Square-root law
├── demos/                       Offline demos (see demos/README.md)
├── tests/                       pytest suite (embedding, metrics, warden, payload sizes, raw-data integrity)
├── requirements.txt
├── CITATION.cff
├── results/
│   ├── hardware_ibm_kingston/   Raw job data and analyses (second run in batch2_11nov/)
│   ├── hardware_ibm_fez/
│   ├── hardware_ibm_marrakesh/
│   ├── cross_run_warden/        Warden transfer between runs and chips
│   ├── hardware_ci/             Bootstrap intervals
│   ├── warden_theory/           Chernoff bound against measurement
│   ├── error_budget/            Readout vs. remaining error
│   ├── simulator/               FakeKingston noisy-simulator run
│   └── steganalysis_BOSSbase/   Experiment C, calibration and square-root law
└── LICENSE
```

Each `ibm_results*.json` file contains, per circuit, the measured counts, the circuit metadata (image, message, physical qubits, depth, two-qubit gate count), the readout-calibration counts, the job ID and the QPU usage reported by IBM.

## Requirements

- Python 3.10 or later
- `qiskit` 2.6.2, `qiskit-aer` 0.18.2, `qiskit-ibm-runtime` 0.52.0
- `cryptography` 50.0.1, `kyber-py`, `dilithium-py`
- `conseal` 2026.11, `sealwatch` 2026.6
- `numpy`, `pillow`

```
pip install -r requirements.txt
```

`requirements.txt` pins the versions listed above; `numpy`, `scipy` and `pillow` have lower bounds only, since the versions used for the 2026-11 runs were not recorded. The analyses in `results/` were regenerated and checked with numpy 2.5.3, scipy 1.18.1 and pillow 12.3.0.

BOSSbase 1.01 is not redistributed. Download it from <https://dde.binghamton.edu/download/> (SHA-256 of the zip: `9823e888d4cfa36e94a58676416ea840de3edf1eb663f605451abae3ba8c8524`) and extract it to `data/BOSSbase_1-1.01/`.

## Reproducing the results

Run from `scripts/`.

Analysis of the published hardware data (no QPU access needed):

```
python analyze.py ../results/hardware_ibm_fez/ibm_results_fez.json
python warden_cross_run.py ../results
python hardware_ci.py ../results
python warden_theory.py ../results
python error_budget.py ../results
python demoA_eve_splits.py ../results/hardware_ibm_kingston/ibm_results.json \
    ../results/hardware_ibm_kingston/batch2_11nov/ibm_results_batch2.json \
    ../results/hardware_ibm_fez/ibm_results_fez.json \
    ../results/hardware_ibm_marrakesh/ibm_results_marrakesh.json
```

Everything above in one command (runs the tests, regenerates the analyses into a temporary directory and compares them with the stored ones; about one minute):

```
bash reproduce_offline.sh
```

The Monte-Carlo analyses (`warden_cross_run.py`, `warden_theory.py`) are seeded but not bit-for-bit identical across platforms: the random-number generators call the system math library, so a few resampled values differ. The comparison therefore uses a tolerance of 2% relative or 0.015 absolute on the JSON outputs. A run on macOS with Python 3.14, numpy 2.5.3 and scipy 1.18.1 differed from the stored outputs by at most 0.01 in rates and 1% in bootstrap bounds.

New hardware run of experiments A and B (requires an IBM Quantum account saved with `QiskitRuntimeService.save_account()`; about 95 s of QPU time):

```
python run_ibm.py --dry-run
python run_ibm.py --batch 2 --backend ibm_fez --out ibm_results_fez.json
```

Experiment C and square-root law:

```
python boss_steganalysis.py ../data/BOSSbase_1-1.01 <out_dir> 2000
python boss_calibration.py  ../data/BOSSbase_1-1.01 <out_dir>
python boss_srl.py          ../data/BOSSbase_1-1.01 4000
```

## Demos

`demos/run_demos.sh` runs six demos offline on the published data, using a detector pre-trained on the 1,000 training images. Details in [`demos/README.md`](demos/README.md).

## Limitations

- Four hardware runs on three chips, two of them on one chip 10 hours apart: enough to show that the results reproduce, not enough to characterize drift.
- Experiment A: encoding, noise and decoding happen on the same chip; there is no channel between two parties.
- Experiment B: 2 to 8 images per size and run; the 4×4 bit-recovery figures rest on 32–64 bits (±6–9 points).
- Experiment C: uncompressed images only (JPEG not tested); SRMQ1 instead of the full SRM or a deep detector; HILL simulated with optimal coding.
- Shor is modeled as an oracle that returns the private key. No current quantum computer can factor RSA-2048.
- Optical-channel results are cited, not reproduced.
- Statements about prior work reflect a literature search from November 2026 and are not exhaustive.

## References

- G. J. Simmons, "The Prisoners' Problem and the Subliminal Channel," CRYPTO 1983.
- J. Gea-Banacloche, "Hiding messages in quantum data," *J. Math. Phys.* 43, 4531 (2002).
- B. A. Shaw, T. A. Brun, "Quantum steganography with noisy quantum channels," *Phys. Rev. A* 83, 022310 (2011).
- M. Gong et al., "Experimental exploration of five-qubit quantum error-correcting code with superconducting qubits," *National Science Review* 9(1), nwab011 (2021).
- Y. Zhang et al., "NEQR: a novel enhanced quantum representation of digital images," *Quantum Information Processing* 12 (2013).
- B. A. Bash et al., "Quantum-secure covert communication on bosonic channels," *Nature Communications* 6, 8626 (2015).
- B. Sanguinetti et al., "Perfectly secure steganography: hiding information in the quantum noise of a photograph," *Phys. Rev. A* 93, 012336 (2016).
- X. Liu, Z. Qu, X. Chen, X. Wang, "Special Quantum Steganalysis Algorithm for Quantum Secure Communications Based on Quantum Discriminator," *KSII TIIS* 17(6) (2023).
- R. W. Wardhani et al., "Toward Hybrid Classical Deep Learning-Quantum Methods for Steganalysis," *IEEE Access* 12 (2024).
- A. D. Ker, T. Pevný, J. Kodovský, J. Fridrich, "The Square Root Law of Steganographic Capacity," ACM MM&Sec 2008.
- P. Bas, T. Filler, T. Pevný, "Break Our Steganographic System: The Ins and Outs of Organizing BOSS," Information Hiding 2011.
- J. Kodovský, J. Fridrich, V. Holub, "Ensemble Classifiers for Steganalysis of Digital Media," *IEEE TIFS* 7(2) (2012).
- B. Li, M. Wang, J. Huang, X. Li, "A new cost function for spatial image steganography," IEEE ICIP 2014.
- NIST FIPS 203 (ML-KEM) and FIPS 204 (ML-DSA), August 2024.

## License

MIT (see [`LICENSE`](LICENSE)).
