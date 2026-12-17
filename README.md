# Fault-Tolerant Strassen-Like Matrix Multiplication

Research code and reproducibility data accompanying *Fault-Tolerant Strassen-Like Matrix Multiplication: Algebraic Diversity, Optimality within Decomposition Pairs, and Reliability–Accuracy Tradeoffs*.

This repository contains experiments for exact erasure recovery, Strassen–Winograd parity constructions, transformed Strassen pairs (Orbit-I/II/III), rank-deficient pairs, and the numerically optimized Orbit-III-N construction. It also includes Pluto and entangled polynomial code benchmarks.

## Installation

Python 3.10 or newer is recommended. From the repository root:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The experimental scripts use NumPy, SymPy, Numba, SciPy, Matplotlib and pandas. No external datasets are required. The full run may take time, particularly exact rank enumeration, numerical searches and extended-precision reference multiplication.

## Reproducing the experiments

Run from the repository root. The published snapshots of the experimental outputs are already included in `results/` and `figures/`; rerunning scripts may overwrite these local files. Keep a copy of the original outputs if comparing platforms.

### 1. Base experiments and variability

```bash
python experiments.py
python orbit_search.py
python supplemental.py
python make_tables.py
python variability.py
python variability_plots.py
```

This generates exact erasure enumerators, model-based latency and group failures, recursive-work curves, floating-point measurements, and variability plots. The optional table-generation script writes a LaTeX table fragment (`tables.tex`); the manuscript itself is not needed to run it.

### 2. Check the supplied Orbit-III and Orbit-III-N results

```bash
python -c "from validate import structural; structural()"
python validate.py
```

The structural check independently enumerates the output-column subset geometry and checks the full labeled failure mask against the exact Orbit-III calculation. The full validation also reruns the matched-mask numerical tests using the fixed rational candidate supplied in `results/optimized.json`.

### 3. Optionally repeat the construction searches

```bash
python deep.py
python opt.py
python cert_opt.py
python validate.py
```

These repeat the rank-deficient screening, continuous basis optimization and restricted rational/integer search. The search outcomes and floating-point results may vary with numerical libraries and platforms. The included `optimized.json` is the certified candidate used in the manuscript, not a claim of global numerical optimality.

## Repository contents

| File or directory | Purpose |
|---|---|
| `experiments.py` | Bilinear coefficient definitions, exact modular rank certificates, reliability and base numerical experiments |
| `orbit_search.py` | Search for complementary Strassen transformations |
| `supplemental.py` | Other worker-time models, recursive reliability and EPC accuracy |
| `variability.py`, `variability_plots.py` | Individual error measurements, dispersion and placement variability |
| `deep.py` | Rank-deficient transformation screening |
| `opt.py`, `cert_opt.py` | Basis optimization and exact recovery-mask certification |
| `validate.py` | Structural verification and matched-mask numerical experiments |
| `make_tables.py` | Rebuild tabulated results and schematic geometry |
| `mpi_benchmark.py` | Optional MPI starter harness (not benchmarked in the study) |
| `results/` | Raw observations, summaries, masks, search outputs and certificates |
| `figures/` | Vector PDF figures from the study |

## Key result files

- `enumerators.json`, `failure_masks.npz`: complete characteristic-zero fatal-pattern enumerators and masks; bitmasks index **surviving** workers.
- `structural.json`: output-column subset profile and patternwise match.
- `deficient_certificates.json`, `Qonly_certificate.json`, `optimized.json`: certified representative constructions.
- `orbit_search.csv`, `deficient.json`, `orbit_best.json`, `Qopt.json`, `Globalopt.json`: exploratory search outputs.
- `floating_samples.csv`, `floating_variability.csv`, `optimization_samples.csv`, `optimization_summary.csv`, `optimization_masks.json`, `optimization_stability.csv`: empirical accuracy and matched-mask amplification measurements/statistics.
- `correlated.csv`, `placement_samples.csv`, `placement_variability.csv`, `latency_models.csv`, `latency_variability.csv`: model-based reliability, latency and placement dispersion.

## Optional MPI experiment

Install an MPI runtime and `mpi4py` separately, then launch, for example:

```bash
python -m pip install mpi4py
mpiexec -n 15 python mpi_benchmark.py --scheme Orbit-III --size 1024 --trials 30
```

This is an unexecuted starter harness from the manuscript package, not a validated distributed performance benchmark. It uses one coordinator plus one MPI rank per worker and does not implement permanent worker failures, GPU kernels, or cancellation of outstanding tasks.

## Interpretation and limitations

Exact modular-rank calculations certify characteristic-zero recoverability for the specified coefficient matrices. The seeded numerical searches are not exhaustive classifications. Patternwise dominance compares rank-ten pairs under a common law on canonically labeled worker masks. Numerical amplification optimization is nonconvex and does not establish global minimax optimality.

Numerical experiments are local CPU FP32/FP64 tests; extended-precision references and pseudoinverses may vary by BLAS/platform. Error bars describe dispersion, not independent-sample confidence intervals. Analytical latency curves are model-based, not cluster timings. Distributed MPI/GPU performance remains to be validated independently.

## Citation

Please cite the accompanying journal manuscript once its bibliographic details are finalized. The earlier work is:

O. B. Güney and S. S. Arslan, “Fault-Tolerant Strassen-Like Matrix Multiplication,” arXiv:2210.04441, 2022. https://arxiv.org/abs/2210.04441

## Licensing

A software/data license has not been selected in this package. The authors should agree on the licensing terms before making the repository public.
