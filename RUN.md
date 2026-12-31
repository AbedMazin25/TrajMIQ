# Reproduction guide

Use the [quick start](README.md#train-and-search-from-a-fresh-clone) for a complete small run. This guide covers training from source datasets, reproducing the comparisons, and inspecting the underlying implementation. Commands assume Bash and the repository root. No environment path hacks, existing model files, remote clusters, or author accounts are needed for the quick start.

## 1. Install and test

Use Python 3.12 in a new environment. Install PyTorch for your device before installing the package if you need a particular wheel. On Linux, choose the CPU or GPU wheel, not both. The smaller example defaults to CPU. Full training is intended for a dedicated GPU; use your scheduler or `nvidia-smi` to select an available device and export `CUDA_VISIBLE_DEVICES` accordingly.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Optional Linux CPU wheel:
# python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
# Optional Linux CUDA 12.8 wheel, on a compatible GPU and driver:
# python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[test]'
python -m pip check
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "$(uname -s)" = Darwin ]; then
  export DYLD_LIBRARY_PATH="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/torch/lib"
fi
CUDA_VISIBLE_DEVICES='' NUMBA_NUM_THREADS=2 python -m pytest -q tests
CUDA_VISIBLE_DEVICES='' NUMBA_NUM_THREADS=1 python -m trajmiq.check_residuals
```

Use the macOS setting for pytest and standalone experiment modules because PyTorch and Faiss can bundle separate OpenMP runtimes. The main `python -m trajmiq` CLI handles this itself. Do not load two OpenMP runtimes or disable assertions with `python -O`. The test suite exercises the training stages, parity and projection conditions, exact search, both 16-byte layouts, train-only codebook fitting and stable self-exclusion. `check_residuals` tests the optimized full-scan kernel on generated vectors, separately from the end-to-end example.

## 2. Train from raw points

```bash
python -m trajmiq demo --out runs/example
python -m trajmiq query --run runs/example --id 432 --measure all --k 3 --depth 50
python -m trajmiq fit --csv runs/example/trips.csv --layout uniform --out runs/second-fit
python -m trajmiq query --run runs/second-fit --measure hausdorff --k 5
```

`demo` and `fit` use the same training code. The former creates the input CSV; the latter takes an existing CSV with `trip_id,lon,lat` in traversal order. They train a two-layer model from random parameters with 128 output dimensions. Set `--pretrain-epochs`, `--rank-epochs`, `--seed`, `--device cpu|cuda`, `--layout uniform|residual` and `--queries` as needed. Small runs need at least 320 trips because a PQ byte selects one of 256 centroids trained on the first 80% of trips. The first eight held-out queries are evaluated by default. Each searches the full gallery except itself. Evaluation compares the first ten approximate results and the best ten after reranking 50 candidates against exhaustive trajectory distances. Raw point order is preserved; the encoder compacts long paths, whereas reranking uses all original points.

For an external query, supply a single trajectory:

```bash
printf 'trip_id,lon,lat\nnew,0.001,0.002\nnew,0.002,0.002\nnew,0.003,0.004\nnew,0.004,0.006\n' > runs/query.csv
python -m trajmiq query --run runs/example --csv runs/query.csv --measure dtw --k 5
```

The example and CSV fit both save trained parameters, the actual compressed index, metadata, the raw gallery for refinement and a `metrics.json` file. The query command re-encodes points with the saved model; it does not read an answer table or an embedding of the query. `trajmiq.index.SharedIndex` fits a single code table, supports arbitrary learned block allocations, and uses within-block cross terms for residual scoring. The readable full scan in `index.py` is not the optimized latency benchmark in Section 7. Keep generated artifacts private when using nonpublic data. Load only trusted local pickle files and model checkpoints.

## 3. Full six-layer shared model from source data

Obtain authorized inputs from the dataset providers. Example paths below are placeholders for *local files*, not URLs to run as code. Raw trajectories and training checkpoints are not redistributed. Work in a fresh checkout for each independent experiment. You can first append `--dry-run` to the `paper` command to inspect every underlying invocation without reading input files, training or writing results.

| Input | Path passed to `--source` | Training-normalizer fingerprint |
|---|---|---|
| [GeoLife 1.3](https://www.microsoft.com/en-us/download/details.aspx?id=52367) | Directory `Data` containing `*/Trajectory/*.plt` | `7e8a7b0e0d771310` |
| [T-Drive](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/) | Directory containing 10,357 per-taxi `.txt` files from the full fourteen-part distribution | `65b00919b4cadf6a` |
| [Porto-1M, UCI 339](https://archive.ics.uci.edu/dataset/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015) | Original competition training file `train.csv` | `e2175191e91dfdf2` |
| Porto-10K | UCI training CSV or archive (the ordered selection manifest is included) | `5827728f4d1fa32f` |

```bash
export RAW=/absolute/path/to/authorized/data
# Choose a dataset. Each command is an independent, long-running experiment.
python -m trajmiq paper geolife --source "$RAW/Geolife Trajectories 1.3/Data" --workers 4
python -m trajmiq paper tdrive --source "$RAW/taxi_log_2008_by_id" --workers 4
python -m trajmiq paper porto --source "$RAW/train.csv" --workers 4
python -m trajmiq paper porto_1m --source "$RAW/train.csv"
```

For example, the first command prepares GeoLife, checks its fingerprint, computes the four reference matrices, initializes the six-layer encoder, pretrains it for 65 epochs, runs shared ranking for 36 epochs, evaluates retrieval and exports a queryable index. To query that result:

```bash
python -m trajmiq query --run runs/geolife_s2021 --id 7000 --measure all --depth 250
```

The wrapper uses fresh `data/<dataset>`, `model/checkpoints/`, `results/trajmiq/` and `runs/<dataset>_s<seed>/` paths. It stops if an existing run would be overwritten. Use `--dry-run` to print the individual commands for recovery after a partial run. The normalizer fingerprint checks training statistics, not complete file equality. A mismatch indicates the inputs or preprocessing differ. Do not relabel new results as the published run.

**10K collections.** Training, validation and test IDs are [0,6000), [6000,7000) and [7000,10000). For GeoLife and T-Drive, use sampling seed 2021. Each FP32 reference distance matrix requires about 400 MB before overhead. The ERP gap is the training mean. Computing dense matrices is part of evaluating these small collections and training the supervised baselines; the pretraining objective does not consume distance labels.

**Porto-10K.** This is an archived long-trip collection (101–888 observations), not a random sample of Porto rides and not a prefix of Porto-1M. The original selection rule is unknown. We recovered the ordered public `TRIP_ID` values. `paper porto` uses the included list to select the corresponding records from the UCI archive, `train.csv.zip` or `train.csv`, in the benchmark order. To prepare only the data, run `python -m trajmiq.experiments.prepare_porto_10k --archive "$RAW/train.csv"` followed by `python -m trajmiq.check_data porto`. Use a fresh working directory for the all-in-one command. A trusted folder with the original `trajs_10000.pkl` and `meta.json` remains supported. The other 10K samplers use seed 2021. See [dataset attribution](DATA.md).

**Porto-1M.** Use the original training CSV, not the test set. The preparation script filters trips to 15–300 points and takes a seed-2021 permutation. Training uses IDs [0,50000), validation [50000,51000). No million-by-million matrix is built. The input parser retains the filtered trips in memory, so reserve substantial RAM and disk. The reference GTX 1080 Ti run took 12.83 hours to pretrain, 28.23 hours for ranking and 626 seconds to encode the database. The 10K shared indices use uniform PQ; the million-trip export uses the error-driven residual allocation. The full paired evaluation needs the additional steps in Sections 6–7.

## 4. Individual stages, specialists and baselines

Skip any stage that has already completed. For example, after `paper geolife` do **not** repeat `pretrain`, `shared` or `export`. When working manually, run the data preparation, fingerprint and distance commands printed by `paper ... --dry-run` first. All paths are relative to the repository root. The following commands illustrate the training stages for one prepared dataset.

```bash
DS=geolife
python -m trajmiq.recipes "$DS" pretrain --seed 2021
python -m trajmiq.recipes "$DS" shared --seed 2021
python -m trajmiq.recipes "$DS" export --seed 2021
```

The six-layer configuration uses 128 embedding coordinates, model width 256, four attention heads and a 256-point encoder limit. The shared trainer's `--metric dtw` field does not restrict shared training to one measure. Each specialist starts from the same Stage-1 checkpoint within a dataset and seed. Add `--dry-run` to a training stage to print its exact flags.

```bash
DS=geolife
for m in hausdorff dtw frechet erp; do
  python -m trajmiq.recipes "$DS" specialist --measure "$m" --seed 2021
done
python -m trajmiq.baselines --dataset "$DS" --seeds 2021 \
  --methods coord_transport coord_sw2 neutraj convtraj trajcl hitjepa movsemcl simformer trajgat \
  --metrics hausdorff dtw frechet erp
python -m trajmiq.experiments.baseline_opq --dataset "$DS" --seed 2021
```

**Table 3.** Repeat the block for `tdrive` and `porto`. Inspect `results/trajmiq/trajmiq_v3p2_${DS}_s2021_<measure>/metrics.json` and `..._shared/metrics_shared.json`. In the code `HR@10` is recall@10. Compare `results/baselines/` and `results/r3_baseline_opq/` with `evidence/specialists.tsv`. The original PQ runs and the OPQ refits are separate; the latter include their own PQ values. These are common-protocol implementations. Native configurations in the appendix are separate experiments; original third-party training repositories are not redistributed.

**Table 4 and exact search.** Generate the OPQ budget comparison before the active-coordinate script, which checks that it is using the same encoder. The last command runs the earlier fixed-order benchmark, checking the tenth distance against exhaustive search, not every ordered ID.

```bash
(
  export CUDA_VISIBLE_DEVICES='' NUMBA_NUM_THREADS=1
  python -m trajmiq.experiments.budget_opq --dataset "$DS" --seed 2021 --out "results/trajmiq_phasea/opq_${DS}.json"
  python -m trajmiq.experiments.active_budget --dataset "$DS" --seed 2021 --out "results/trajmiq_phasea/active_${DS}.json"
  python -m trajmiq.experiments.exact_cpu --datasets "$DS" --n-queries 100 --bf-queries 100
)
```

For Appendix R's randomized, paired comparison of exhaustive search, bounded linear scan and the tree, use the following after preparing each collection. It checks all ten ordered IDs. Defaults select IDs 9900–9999 for GeoLife and 999800–999899 for Porto-1M.

```bash
for ds in geolife porto_1m; do
  for m in hausdorff dtw frechet erp; do
    CUDA_VISIBLE_DEVICES='' NUMBA_NUM_THREADS=1 python -m trajmiq.experiments.matched_exact \
      --dataset "$ds" --metric "$m" --queries 100 --out "results/exact/${ds}_${m}.json"
  done
done
```

For the four-way comparison in Appendix R, prepare GeoLife and Porto-1M and run `python -m trajmiq.experiments.ordered_bounds --out results/exact/bound_order.json`. It checks ordered neighbors across all four methods and compares distance calls within each scan or tree pair. Construction and JIT warm-up are outside the query timers. The saved aggregate table uses `evidence/bound_order.tsv`, with times in nanoseconds and per-query positions, not gallery identifiers.

To exercise the 10K retrieval benchmark for a four-layer specialist, point `CKPT` at a corresponding four-layer Stage-2 file (not the six-layer model trained above):

```bash
DS=porto
CKPT=/path/to/four_layer/stage2_dtw_best.pt
python -m trajmiq.benchmark --dataset "$DS" --metric dtw --ckpt "$CKPT" --run-id porto_dtw_10k \
  --train-end 6000 --db-sizes 10000 --n-queries 200
```

The historical 10K figures and Table 5 reflect archived checkpoints and bounds, not a promise that a new build will yield identical pruning or timing. For Table 3's analytical comparison, finish the 16-byte budget experiments above and provide the original archive described in Section 7:

```bash
export LB_ARCHIVE=/absolute/path/to/LB-TrajRep-main.tar.gz
for m in hausdorff dtw frechet; do
  python -m trajmiq.experiments.lbtrajrep --dataset "$DS" --metric "$m" --archive "$LB_ARCHIVE" \
    --out "results/trajmiq_r3/lb_${DS}_${m}.json"
done
python -m trajmiq.experiments.landmark_budget --dataset "$DS" --out "results/trajmiq_r3/landmark_budget_${DS}.json"
```

The separate active-versus-random control uses `python -m trajmiq.experiments.pair_mining --dataset porto --seed 2021 --s2-epochs 35`. Both arms start from identical random weights and score the last ranking epoch. The archived experiment generated a Stage 1 file, but non-strict loading did not restore its parameters or the validation-selected model. The release makes the resulting scratch protocol explicit, omits the unused pretraining, and reads full-run call counts from each final history entry. This affects this four-layer control only.

Once all three collections and ERP specialists exist, `python -m trajmiq.experiments.erp_subsample --out results/trajmiq_r10/erp.json` rebuilds exact neighbors after perturbing the same test trips in query and database roles (Appendix AF).

## 5. Layout study and training controls

Build GeoLife Stage 1 for seed 2021 first. Each layout in a seed shares its pretraining checkpoint. Select on validation queries only. These are 15 ranking fits, separate from the main 10K fits.

```bash
for seed in 2022 2023; do python -m trajmiq.recipes geolife pretrain --seed "$seed"; done
for seed in 2021 2022 2023; do
  for arm in structured dense grouped mlp_masked mlp; do
    python -m trajmiq.recipes geolife layout --arm "$arm" --seed "$seed"
  done
done
```

Each `results/layouts/geolife_s<seed>/<arm>/` includes its protocol, validation history, selected checkpoints, test arrays and a summary. Compare FP32-selected checkpoints before and after PQ, then PQ-selected checkpoints separately (Appendix N). For the matched fresh-readout study, run the seed-2021 layout command for `trajmiq_lite` and `fresh_full` as well.

For a new three/four-measure study, pin both arms to **one** local Stage-1 file. This verifies a matched initialization, not equality to the original file. The JPQ-inspired experiment starts from the PQ-selected seed-2022 models and is an adaptation for trajectories.

```bash
s1=model/checkpoints/trajmiq_v3p2_geolife_s2021_s1/stage1_best.pt
digest=$(python -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$s1")
for n in 3 4; do
  python -m trajmiq.experiments.shared_controls --dataset geolife --arm structured --seed 2021 \
    --epochs 36 --stage1 "$s1" --paired-stage1-sha256 "$digest" --train-measures "$n" \
    --select-common-three --out "results/paired_geolife_$n"
done
python -m trajmiq.experiments.joint_quantization --dataset geolife --seed 2022 --epochs 6 \
  --ckpt-root results/layouts/geolife_s2022 --arms structured dense mlp_masked \
  --s1 model/checkpoints/trajmiq_v3p2_geolife_s2022_s1/stage1_best.pt --out results/jpq_geolife_2022.json
```

## 6. Porto-1M reference sample and full scans

The shared six-layer checkpoint and its fixed FP32 gallery are `model/checkpoints/trajmiq_v3_porto1m_s2021_shared/{stage2_shared_best.pt,psi_shared.npy}`. The reference command below draws 1,000 queries without replacement from [300000,980000), seed 20271223, distinct from the final 1,000 development queries. It solves all four measures using the binary64 tree and checks eight ordered lists per measure exhaustively. Allow eight CPU threads for this initial step.

```bash
(
  export CUDA_VISIBLE_DEVICES=''
  python -m trajmiq.experiments.paired_replay --out results/trajmiq_r9/labels.json
  export NUMBA_NUM_THREADS=1
  python -m trajmiq.experiments.compare_requests --teacher-only --paired-replay results/trajmiq_r9/labels.json \
    --out results/trajmiq_r10/teacher.json
  python -m trajmiq.experiments.allocation_check --index results/trajmiq_r10/teacher.json \
    --out results/trajmiq_r10/teacher_allocation.json
)
```

Compare the per-query counts at depths 10, 250 and 500 against `evidence/gallery.tsv.gz`. The allocation control checks the nine initial bytes and seven corrections by digest, then fits the seven missing first-stage codebooks. It reports training distortion and the nine-byte and centered-uniform controls. See Appendix AG.

The optimized scan and students are specialized to the original learned allocation `[2,1,0,0,0,0,2,2,2,1,0,0,1,0,3,2]`. If training on a different platform changes that layout, the specialized replay stops rather than silently using the wrong offsets. The general `SharedIndex` exported in Section 3 still supports the new allocation. A seed does not guarantee bitwise identical training across devices.

## 7. Optional: matched RAM and NVMe requests

Use Section 6's data, query sample and teacher. Train the raw-XY query students. Set `CUDA_VISIBLE_DEVICES` to a free, assigned GPU explicitly. The 200K model sees additional teacher predictions, not additional trajectory-distance labels.

```bash
mkdir -p results/trajmiq_r8
python -m trajmiq.experiments.residual_student train --arch conv_attn --epochs 300 --n-distill 50000 \
  --out results/trajmiq_r8/aqd_v4_conv_attn_gpu.npz
python -m trajmiq.experiments.residual_student train --arch conv_attn --epochs 150 --n-distill 200000 \
  --out results/trajmiq_r8/aqd_v4_conv_attn_200k.npz
```

This comparison needs the original [LB-TrajRep `main` archive](https://github.com/LIWEIDENG0830/LB-TrajRep/archive/refs/heads/main.tar.gz) from Deng et al., revision `adda27cf801ce3be87dc220490b0deec01231972`, SHA-256 `edbd647671f1183dce678d29cf7e6c087a7057c2fd0dcffcfe93115b82469cc3`. It is not bundled. The adapter checks revision, archive and selected source members. A moving branch or a repackaged commit archive can have a different digest. Use an absolute path to the original archive. Do not extract or run code from its download directory or bypass the checks. If that version is unavailable, use the independent Section 6 path and the stored landmark results.

The storage study requires Linux, local PCIe NVMe, ext4, 4 KiB pages and working direct I/O at `results/trajmiq_ssd/`. The script checks the backing device and refuses buffered fallback. The new extent file contains roughly 799 MB of raw coordinates. The common scan requested about 17.90 GiB of aligned reads in the recorded run. Use a dedicated machine with authorization and enough RAM for the reference gallery.

```bash
export LB_ARCHIVE=/absolute/path/to/LB-TrajRep-main.tar.gz
python -m trajmiq.check_data porto_1m --build-pack
(
  export CUDA_VISIBLE_DEVICES=''
  NUMBA_NUM_THREADS=8 python -m trajmiq.experiments.landmark_labels --threads 8 --out results/trajmiq_r5/labels
  export NUMBA_NUM_THREADS=1
  python -m trajmiq.experiments.landmark_million --archive "$LB_ARCHIVE" \
    --labels results/trajmiq_r5/labels --out results/trajmiq_r5/landmark_fit
  python -m trajmiq.experiments.compare_requests --paired-replay results/trajmiq_r9/labels.json \
    --out results/trajmiq_r9/replay.json
  python -m trajmiq.experiments.compare_requests --matched-scan --paired-replay results/trajmiq_r9/labels.json \
    --out results/trajmiq_r10/paired.json
  python -m trajmiq.experiments.allocation_check
)
```

The first replay provides validation-selected weights and a reference for identity checks. It does **not** use equal screening. The second replay checks frozen codes and references, interleaves 44,000 requests, verifies all 8,000 direct requests against RAM, and writes `paired.json` and `paired.json.gallery.json`. Use Appendix AG for the comparison with matching scans. Timing depends on hardware, software and workload. Historical experiments included as source references may need their own original checkpoints or intermediate data; not every historical environment is distributed.

## 8. Recompute the new workload, memory and layout comparisons

The following independent checks use the numerical environment from Section 1. The first reconstructs the six exhibits in Appendices AH and AI from the exported hit counts and timing records, including 10,000 paired bootstrap resamples. The second checks 40 deterministic edge cases both cold and warm against exhaustive ordered neighbors (80 searches).

```bash
python tradeoffs.py
CUDA_VISIBLE_DEVICES='' NUMBA_NUM_THREADS=1 python -m trajmiq.check_exact
```

For an actual ERP replay, complete Section 7 first. The new timing run only accesses RAM. It uses the same teacher, students, query sample and landmark scoring weights. It spends unused index capacity on residual precision for the wider landmark record. Compare times **within** this 16,000-request run, not across runs.

```bash
CUDA_VISIBLE_DEVICES='' NUMBA_NUM_THREADS=1 python -m trajmiq.experiments.compare_requests \
    --matched-scan --erp-budget --paired-replay results/trajmiq_r9/labels.json \
    --out results/erp_budget/erp.json
```

For the residual-layout study, complete Section 5's GeoLife fits, including `fresh_full` and `trajmiq_lite`. For T-Drive run Section 4's pretraining and Section 5's `layout` commands for seed 2021 and arms `structured`, `dense`, `grouped`. The following commands never train a new encoder. They freeze full-precision validation checkpoints and fit both codes on 6,000 training inputs. CPU encoding is the portable default. `--device cuda` matches the original GTX 1080 Ti forward passes on a dedicated pre-Ampere card. Last decimals can vary across devices. The fixed checksums in the three-vs-four measure controls do not apply to these independently trained fits.

```bash
for seed in 2021 2022 2023; do
  for arm in structured dense grouped; do
    python -m trajmiq.experiments.residual_layouts --dataset geolife --seed "$seed" --arm "$arm" \
      --out "results/crossed/geolife_${seed}_${arm}.json"
  done
done
for arm in fresh_full trajmiq_lite; do
  python -m trajmiq.experiments.residual_layouts --dataset geolife --seed 2021 --arm "$arm" \
    --out "results/crossed/geolife_2021_${arm}.json"
done
for arm in structured dense grouped; do
  python -m trajmiq.experiments.residual_layouts --dataset tdrive --seed 2021 --arm "$arm" \
    --out "results/crossed/tdrive_2021_${arm}.json"
done
```

Run the alternative method-specific implementations, for example, with `python -m trajmiq.experiments.alternate_protocols --dataset geolife --seeds 2021`. Repeat for `porto` and `tdrive`. These are our implementations, not the original authors’ repositories. The additional common-protocol controls use `python -m trajmiq.baselines --dataset geolife --methods trajagg trajswap_clean --seeds 2021`. See Appendix AI for the difference between original and refit scores.

## 9. Recompute measurements and rebuild the PDF

```bash
python3 -I reproduce.py --bootstrap
mkdir -p .venv/appendix-build
tectonic -X compile supplement/src/appendix.tex --outdir "$PWD/.venv/appendix-build" --keep-logs
```

The first command is a separate standard-library analysis of the bundled measurements. See [the evidence dictionary](evidence/README.md) for their units, contrasts and uncertainty. The second command requires Tectonic, which may fetch standard TeX packages on first use. The reference supplement is 70 pages with its linked contents and Appendices AH–AJ. It was built with three passes of pdfLaTeX on TeX Live 2026; page breaks can differ under Tectonic. The release checksums cover distributed files, not generated outputs.