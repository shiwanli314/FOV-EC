# FOV-EC: Shared Field-of-View Early Classification for Boar Sperm Motility

Official open-source implementation and reproducibility package for:

> **FOV-EC: Budget-constrained early classification of boar sperm motility in shared fields of view with interrupted trajectories**

---

## Overview

In computer-assisted sperm analysis (CASA), a single camera records dozens of spermatozoa simultaneously within each microscopy field of view (FOV), so acquisition cannot stop until the longest retained trajectory finishes. Individual tracks also terminate prematurely when cells exit the imaging boundary or lose tracking continuity between scheduled checkpoints.

**FOV-EC** addresses these coupled constraints by decoupling online observation scheduling from post-closure readout:

1. **Dual-budget online scheduling**: Regulates field extensions and per-track continuations across regular checkpoints ($w \in \{31, 46, 61, 76, 91\}$) plus a gated sixth window ($w = 106$), enforcing coupled 61-position cumulative mean caps on both field length and per-track reservations across incoming fields.
2. **Closed-field readout & same-field context calibration**: After field acquisition ends, scores active-stop tracks using an independent weighted readout head, five-layer observed-only same-field calibration, residual ExtraTrees refinement, and bounded horizon adjustments.
3. **Endpoint compensation for interrupted tracks**: Retains all coordinates recorded between the last completed checkpoint and track loss, applying pixel-quantization debiasing, lightweight exit sub-networks, and local kernel-3 convolutional refinement.

> **Release contents**: This repository provides the sequential FOV-EC inference and replay engine (`Proposed(fold)`), frozen five-fold leave-one-boar-out weights, single-threaded CPU timing benchmark, offline early-stopping baselines (Table 2 & Fig. 2), ten same-prefix external classifiers (Table 3), video arrival-order robustness evaluation (Fig. S1), and subgroup/rule-boundary analyses (Table S1).

---

## Repository Structure

```text
FOV-EC/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt                  # Core dependencies (replay, timing, verification)
├── requirements_baselines.txt        # Extended dependencies (retraining Table 3 baselines)
├── scripts/
│   ├── download_data.py              # Install & SHA-256 verify Harvard Dataverse raw files
│   ├── run_replay.py                 # Live sequential FOV-EC replay from raw 2D coordinates
│   ├── run_timing.py                 # Single-threaded CPU latency benchmark
│   ├── verify_benchmarks.py          # Verify Table 2, Fig. 2, Table 3, Fig. S1, Table S1
│   └── train_external_baselines.py   # Retrain all 10 external classifiers (Table 3)
└── fov_ec_runtime/
    ├── 01_论文正式版/结果/            # Archived evaluation CSV/GZ tables
    └── 02_实验代码/                   # Sequential runtime core, frozen fold weights,
                                      # and benchmark verification scripts
```

---

## Environment Setup

Tested on Windows 11 (x64) with **Python 3.14.2** (CPU-only single-threaded inference on an AMD Ryzen 7 7735H, 16 GB RAM, no GPU required for replay or verification):

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

To retrain all ten external classifiers from scratch (Table 3), install the extended dependencies:

```bash
pip install -r requirements_baselines.txt
```

---

## 1. Download Public Dataset

This study uses the public CC0 1.0 boar sperm motility dataset on Harvard Dataverse:

- **Dataset**: Aragón, A. (2022). *Coordinates and motility parameters from boar sperm exposed to various concentrations of ketanserin*. Harvard Dataverse, V1. https://doi.org/10.7910/DVN/JDJVBT
- **Source paper**: Rodríguez-Martínez, E. A., et al. (2023). *Cytometry Part A*, 103(8), 655–663. https://doi.org/10.1002/cyto.a.24732

Because Harvard Dataverse's web firewall often blocks automated script downloads (HTTP 403), the recommended workflow is to download `Saul_traj.txt` and `Saul_Motility_Results.txt` in a browser from the DOI link above into a local folder, then install and SHA-256 verify them with:

```bash
python scripts/download_data.py --local-dir /path/to/downloaded_files
```

If direct API access is permitted in your network environment (or to re-verify already-installed files), you can also run:

```bash
python scripts/download_data.py
```

---

## 2. Quick Start: Live Online Replay from Raw Coordinates

Run FOV-EC sequentially from raw 2D coordinates on a single held-out boar (`balder`, 59 fields, ~15 s on CPU):

```bash
python scripts/run_replay.py --boar balder
```

Run full five-fold leave-one-boar-out replay across all **275 fields / 20,121 enrolled tracks** and verify zero budget violations and numerical equivalence (`max|diff| < 2e-6`) against archived outputs:

```bash
python scripts/run_replay.py --all
```

### Programmatic Interface

Each held-out fold instantiates `Proposed(fold)` and processes one microscopy field at a time through a strict step-by-step packet reader callback (`process(read)`), ensuring future coordinates are never accessible before scheduled checkpoints:

```python
import sys
from pathlib import Path

repo = Path(".").resolve()
sys.path.insert(0, str(repo / "fov_ec_runtime/02_实验代码/公共文件"))
sys.path.insert(0, str(repo / "fov_ec_runtime/02_实验代码/实验二_共享视场与主模型/代码"))

from 主模型 import Proposed
from live21 import packets, reader

model = Proposed(fold=0)  # Held-out boar: 0=balder, 1=berthrand, 2=emperador, 3=heimdall, 4=loki
# field_xy: float64 array of shape (n_tracks, 106, 2) with NaN after track termination
result = model.process(reader(packets(field_xy)))
# result keys: 'stop', 'seen', 'lost', 'extend', 'field', 'reserved', 'scores', 'classes'
```

---

## 3. Reproducing Paper Benchmarks

Verify all paper benchmark tables and supplementary analyses in one command (read-only verification of archived predictions; no GPU required):

```bash
python scripts/verify_benchmarks.py
```

This checks:
- **Table 2**: Offline early-stopping baselines (Fixed 61, TwoStage31, CALIMERA, TEASER, OfflineTrack, Fixed 91) on 6,054 complete tracks.
- **Fig. 2**: Paired 270-field maximum observation length comparison (FOV-EC vs. OfflineTrack: 58.67 vs. 87.67 positions, −33.08%).
- **Table 3**: Ten external classifiers across four model families on identical observed prefixes (6,054 complete and 19,991 eligible tracks; 271-field positive-rate MAE).
- **Fig. S1**: Video arrival-order robustness across original order, 192 random permutations, and 64 blocked permutations.
- **Table S1**: Stratification by ketanserin concentration, distance to the nearest CASA rule threshold, and the 12,499 partially observed tracks (`Table S1C`).

### Single-Threaded CPU Latency Benchmark

Verify archived single-threaded CPU timing (`S7_推理耗时.csv`, excluding the weighted readout head described in Section 2.3.2):

```bash
python scripts/run_timing.py
```

To re-benchmark live single-threaded CPU latency on your own hardware across all 275 fields and 746 checkpoint decisions:

```bash
python scripts/run_timing.py --live
```

### Retraining External Classifiers (Table 3)

To retrain all ten external classifiers from scratch on the exact prefixes selected by FOV-EC (requires `requirements_baselines.txt` and raw data):

```bash
python scripts/train_external_baselines.py
```

---

## License

This codebase is released under the [MIT License](LICENSE). The underlying boar sperm dataset is licensed under CC0 1.0 by its original authors on Harvard Dataverse.

## Citation

If you use this code in your research, please cite our manuscript (citation details to be updated upon publication) and the originating dataset/study:

- Aragón, A. (2022). Coordinates and motility parameters from boar sperm exposed to various concentrations of ketanserin. *Harvard Dataverse*, V1. https://doi.org/10.7910/DVN/JDJVBT
- Rodríguez-Martínez, E. A., Rivas, C. U., Ayala, M. E., Blanco-Rodríguez, R., Juarez, N., Hernandez-Vargas, E. A., & Aragón, A. (2023). A new computational approach, based on images trajectories, to identify the subjacent heterogeneity of sperm to the effects of ketanserin. *Cytometry Part A*, 103(8), 655–663. https://doi.org/10.1002/cyto.a.24732
