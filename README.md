# TrajMIQ

**Quantization-Aware Representation Learning for Multi-Measure Trajectory Indexing**

Train a trajectory encoder once, store one 16-byte code per trip, and search the same index with Hausdorff, Dynamic Time Warping (DTW), discrete Fréchet or Edit Distance with Real Penalty (ERP).

[Training and experiments](RUN.md) · [Technical appendix (PDF)](supplement/TrajMIQ-appendix.pdf) · [Results and protocols](evidence/README.md)

## Train and search from a fresh clone

Use Python 3.12 on Linux or macOS. Run the following from a terminal. You do not need a GPU, downloaded trajectories, pretrained weights, or the paper's saved results.

```bash
git clone https://github.com/AbedMazin25/TrajMIQ.git
cd TrajMIQ
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m trajmiq demo
python -m trajmiq query --id 432 --measure dtw --k 5
```

`demo` generates 480 trips, initializes a small two-layer network from scratch, runs one epoch of predictive pretraining and one epoch of joint ranking, then fits sixteen bytes of residual quantization on the training split. It compares eight held-out queries with exhaustive search under each measure. Look for `Codes: (480, 16), 7680 bytes` followed by four recall lines. The byte count is for codes, not the encoder, codebooks or raw points.

`query` runs in a **new process**. It reloads the model and index, encodes the query, excludes its own ID, scores the same codes and reranks the 50 closest candidates using their original coordinates. The JSON result contains neighbor IDs and trajectory distances. Refinement does not guarantee that every true neighbor was shortlisted.

```bash
# Change measures without rebuilding the index.
python -m trajmiq query --id 432 --measure all --k 3

# Train the uniform one-byte-per-block control in a different directory.
python -m trajmiq demo --layout uniform --out runs/uniform
```

The quick example uses generated data and shorter training. Its scores are **not** the published benchmark scores. Output directories are never reused by `demo` or `fit`; use `--out runs/another-run` to repeat.

## Train on your own CSV

Use UTF-8 CSV with columns `trip_id,lon,lat`, one observation per row, longitude first. ID order is determined by first appearance; order the points within each trip by traversal. Provide at least 320 distinct trips, with two or more points per trip. The first 80% train the encoder and quantizers, the next 10% select checkpoints, and the rest are test queries. Order or shuffle whole trips before running if the file is sorted by time, geography or class.

```bash
# The CSV produced by the demo is a complete example of the input format.
python -m trajmiq fit --csv runs/demo/trips.csv --out runs/csv-fit
python -m trajmiq query --run runs/csv-fit --measure frechet --k 5
```

Replace `runs/demo/trips.csv` with your own file. To search for a new trip, pass `--csv new-trip.csv` instead of `--id`; the file must contain just one trip with the same header. A new trip is not automatically excluded from the gallery. To train longer, set `--pretrain-epochs`, `--rank-epochs` and optionally `--device cuda`. The `fit` command uses the compact example network, not the six-layer research schedule.

The output contains `pretrain/` and `shared/` checkpoints, `index.npz` (codes, centers, block assignments and gates), `gallery.npz` (raw data for refinement), `config.json` and `metrics.json`. Treat these files as private when using your own data.

## Run the paper experiments

For a six-layer shared model, start with an authorized dataset, **not** the demo checkpoints. For example, point the following command to the extracted GeoLife `Data` directory. Remove `--dry-run` to execute the printed steps. The full experiment needs substantial compute and disk space.

```bash
python -m trajmiq paper geolife --source '/path/to/Geolife Trajectories 1.3/Data' --dry-run
```

The [run guide](RUN.md) covers data sources, split checks, the 10K and million-trajectory protocols, single-measure baselines, ablations, exact search and the matched RAM/NVMe comparison. The [Porto-10K selection manifest](DATA.md) reconstructs the original long-trip sample from UCI's `train.csv` with `python -m trajmiq paper porto --source /path/to/train.csv`. The guide identifies experiments requiring the external selector or specific hardware. Raw trajectories, pretrained weights and third-party repositories are not bundled.

## Verify the reported numbers without retraining

```bash
python3 -I reproduce.py --bootstrap
```

This separate standard-library script verifies the release checksums and aggregates the stored scores and timings, including 10,000 paired bootstrap resamples. It does not train a model or benchmark your computer. See the [evidence dictionary](evidence/README.md) for how each file relates to the paper.

Run `python tradeoffs.py` after installing the package to check the additional workload, payload and residual-layout comparisons against Appendices AH–AI. The [run guide](RUN.md#8-recompute-the-new-workload-memory-and-layout-comparisons) also documents the live experiments and deterministic exact-search edge cases.

## Code map

| Location | Purpose |
|---|---|
| [`trajmiq/pipeline.py`](trajmiq/pipeline.py) | From raw coordinates through training, evaluation and query reload |
| [`trajmiq/core/`](trajmiq/core/) | Preprocessing, backbone, geometric head, both training stages and exact spatial search |
| [`trajmiq/quantization.py`](trajmiq/quantization.py) | Training-only byte allocation and residual codebook fitting |
| [`trajmiq/index.py`](trajmiq/index.py) | Reusable 16-byte index with uniform and residual layouts |
| [`trajmiq/recipes.py`](trajmiq/recipes.py) | Six-layer training commands and dataset pipelines |
| [`trajmiq/experiments/`](trajmiq/experiments/) | Baselines, controls, query students and timed retrieval kernels |
| [`tests/`](tests/) | Numerical checks and index correctness tests |
| [`supplement/`](supplement/) | Technical appendix, its TeX sources and the submission abstract |

The landmark comparison adapts Deng et al., *Using Lower-Bound Representations for Trajectory Similarity Learning* (2026), for candidate ranking. Only the separate analytical spatial tree certifies exact results under the paper’s numerical conditions. Dataset and dependency providers retain their respective rights.