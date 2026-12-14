# scanningforstrangeness

<p align="center">
  <img src="https://img.shields.io/badge/Python-3-00599C?logo=python&logoColor=white" alt="Python 3" />
  <img src="https://img.shields.io/badge/MinkowskiEngine-Sparse%202D-0284c7" alt="MinkowskiEngine Sparse 2D" />
  <img src="https://img.shields.io/badge/Input-U%2FV%2FW%20%7C%20512%C3%97512-16a34a" alt="Input: U/V/W | 512×512" />
  <img src="https://img.shields.io/badge/Data-ROOT%20TTree%20%E2%86%92%20Shards-lightgrey" alt="Data: ROOT TTree to Shards" />
</p>

**Multi-Plane Sparse Imaging Preprocessor, Sparse-UResNet Evidence Classifier, and Training Runtime — Built with PyTorch, `MinkowskiEngine`, and `uproot`.**

`scanningforstrangeness` converts dense `U/V/W` readout planes (`512 × 512` by default) from a ROOT `TTree` into contiguous sparse PyTorch shards (`shard_*.pt` and `index.pt`), trains a multi-plane 2D `MultiPlaneSparseEvidenceUResNet` binary classifier with weight-sampled class-balanced batches, and writes step-indexed checkpoints alongside a TSV loss log. All runtime parameters are configured through environment variables in `config.py`.

---

## Architecture & Pipeline

1. **ROOT-to-Shard Preprocessing (`process.py`):**
   `write_shards_from_root()` streams `BR_U`, `BR_V`, `BR_W`, `BR_Y`, and `BR_WGT` from `ROOT_FILE`/`TREE` via `uproot` in chunks of `CHUNK_EVENTS`, using a `ThreadPoolExecutor` (`UPROOT_DECOMP_WORKERS`), `faulthandler` timeouts (`FAULTHANDLER_TIMEOUT`), and optional `SIGUSR1` traceback dumps. `event_to_sparse()` selects pixels strictly above `THRESH` (default `0.0`), encodes `(plane, row, col)` `int32` coordinates (`0 = u`, `1 = v`, `2 = w`) and 2-channel `float16` features `[1.0, log1p(max(val, 0.0))]`, inserts a zeroed dummy entry for empty events (`total == 0`), and zero-fills malformed events unless `STRICT_SHAPES=1` (logging up to `MAX_BAD_EVENT_LOG` warnings and recording `bad_events`). `pack_events()` atomically writes (`_atomic_torch_save`) `shard_00000.pt`… (`SHARD_EVENTS` events per shard) and an `index.pt` manifest containing inferred `H`/`W`, `thresh`, `n_events`, `shard_events`, `labels`, `weights`, `nnz`, `bad_events`, and `branches`.
2. **Sharded Dataset & Multi-Plane Sparse UResNet (`dataset.py`, `model.py`):**
   `ShardDataset` reads `index.pt` with an LRU shard cache (`cache_size=2`) and yields `(coords, feats, label)` with `int32` coordinates and `float32` features. `BalancedBatchSampler` draws `BATCH_SIZE // 2` signal and `BATCH_SIZE // 2` background indices per batch (with replacement, proportional to non-negative event weights) and lex-sorts each batch by `(shard_id, local_id)` to keep shard access local. `collate_sparse_planes()` (aliased as `collate_me_fusion`) groups coordinates by plane `("u", "v", "w")`, builds a `[B, 3]` `available_mask`, and inserts a zeroed dummy pixel for missing or empty planes. `MultiPlaneSparseEvidenceUResNet` runs a shared 2D sparse UResNet encoder–decoder (`tiny`: `16 / (1,1,1)`, `small`: `32 / (1,1,1,1)`, `base`: `32 / (2,2,2,2)`, `wide`: `48 / (2,2,2,2)`; `SparseLayerNorm`, `ResBlock`, stride-2 `Down`/`Up` with `ME.cat` skips, and a two-block bottleneck), projects `1 × 1` local evidence maps (`local_head`, or per-plane `local_heads` if `separate_plane_heads=True`), global-sum pools each plane with learnable `plane_scale`/`plane_bias`, and masks and sums them into `event_logit` (optionally adding a `ZeroInitCorrection` MLP over the masked mean global-average-pooled embedding when `use_correction=True`). Compatibility fallbacks handle differing `MinkowskiEngine` APIs (`replace_feature`, `MinkowskiSubmanifoldConvolution`).
3. **Training, Validation & Checkpointing (`train.py`, `config.py`):**
   `train_llr()` loads `index.pt`, drops empty events (`nnz == 0` when `nnz` is present), creates a deterministic train/validation split (`VAL_FRACTION`, `SEED`) guaranteeing at least one event from each class in the training split, and optimises `BCEWithLogitsLoss` with `SGD` (`LR0`, `MOMENTUM`, `WEIGHT_DECAY`) and polynomial decay (`poly_lr`, `POLY_POWER`). It supports RAM-cached validation batches (`VAL_CACHE_BATCHES`), periodic evaluation (`VAL_EVERY`, `VAL_BATCHES`, plus `MAX_STEPS`), optional logit and gradient diagnostics (`TRAIN_DIAGNOSTICS_EVERY`), buffered TSV logging (`LOSS_LOG_PATH`, `LOG_FLUSH_EVERY`), and step-0 plus periodic checkpoints (`CHECKPOINT_EVERY`) written as `<stem>_step0000000<suffix>` containing `step`, `model`, `optimizer`, `initial_random_state`, and `random_state`.

> **Note:** Running `process.py` deletes existing `shard_*.pt`, `.shard_*.pt.tmp.*`, and `index.pt` files in `SHARDS_DIR` before writing new shards, and overrides `H`/`W` from the first chunk when all three planes agree on a different shape. In `train.py`, runs always start from step `0` (saved checkpoints are not auto-resumed), validation uses sequential unweighted batches (`shuffle=False`) rather than `BalancedBatchSampler`, and `MultiPlaneSparseEvidenceUResNet` is instantiated with `in_ch=2`, `use_correction=False`, and `separate_plane_heads=False`.

---

## Quickstart

This repository does not ship a dependency manifest (`pyproject.toml` or `requirements.txt`). Install Python 3 with `numpy`, `uproot`, `torch`, and `MinkowskiEngine` before running either stage; `train.py` uses CUDA automatically when `torch.cuda.is_available()` is true and otherwise falls back to CPU.

### 1. Convert a ROOT `TTree` into Sparse Shards

```bash
# Default input: events.root (tree: events) -> shards/
python process.py

# Override input, branches, geometry, or sharding via environment variables
ROOT_FILE=/path/to/events.root \
TREE=events \
SHARDS_DIR=shards \
H=512 W=512 THRESH=0.0 \
SHARD_EVENTS=2048 CHUNK_EVENTS=256 \
python process.py
```

### 2. Train the Multi-Plane Sparse UResNet

```bash
# Default training run: reads shards/index.pt -> checkpoints/checkpoint_step*.pt and loss.tsv
python train.py

# Custom backbone, schedule, and output paths
SHARDS_DIR=shards \
BACKBONE=small EMBED_DIM=256 \
BATCH_SIZE=32 MAX_STEPS=10000 LR0=0.01 \
VAL_FRACTION=0.1 VAL_EVERY=2000 VAL_BATCHES=50 \
CHECKPOINT_EVERY=1000 CHECKPOINT_PATH=checkpoints/checkpoint.pt \
LOSS_LOG_PATH=loss.tsv \
python train.py
```

### Outputs

- **`<SHARDS_DIR>/shard_00000.pt` …** — Packed sparse tensors containing `start_event`, `n_events`, `coords` (`[N, 3]` `int32`), `feats` (`[N, 2]` `float16`), and `starts` (`[n_events + 1]` `int64`).
- **`<SHARDS_DIR>/index.pt`** — Dataset manifest (`H`, `W`, `thresh`, `n_events`, `shard_events`, `labels`, `weights`, `nnz`, `bad_events`, `branches`).
- **`<stem>_step0000000<suffix>`** — Checkpoints saved at step `0` and every `CHECKPOINT_EVERY` steps (e.g. `checkpoints/checkpoint_step0000000.pt`, `checkpoints/checkpoint_step0010000.pt`).
- **`<LOSS_LOG_PATH>`** — Tab-separated log with header `#step\tis_val\tloss` (`is_val=0` logged every step; `is_val=1` on validation steps). Stdout prints training metrics every 200 steps and validation loss when a validation step also satisfies `step % 200 == 0`.

---

## Docker

Four Dockerfiles cover preprocessing, GPU/CPU training, and full test execution:

- **[`Dockerfile.process`](Dockerfile.process)** — `python:3.10-slim` with `numpy<2`, `uproot>=5`, `cramjam` (for LZ4/ZSTD-compressed ROOT files), and CPU-only PyTorch (`2.1.2` by default).
- **[`Dockerfile.train`](Dockerfile.train)** — CUDA GPU training image based on `pytorch/pytorch:2.1.2-cuda11.8-cudnn8-devel` with `MinkowskiEngine` compiled from source (`--force_cuda --blas=openblas`) and Thrust header patches for newer CUDA toolkits.
- **[`Dockerfile.train.cpu`](Dockerfile.train.cpu)** — CPU-only training image based on `ubuntu:22.04` (Python 3.10, GCC 11) with CPU-only PyTorch and `MinkowskiEngine` built with `--cpu_only --blas=openblas`.
- **[`Dockerfile.test`](Dockerfile.test)** — Standalone test image mirroring `Dockerfile.train.cpu` through `MinkowskiEngine` (for Docker layer cache reuse) and adding `uproot>=5`, `cramjam`, all five scripts, and `tests/` to run the entire suite with zero skips.

```bash
# Build images (or use `make build`)
docker build -f Dockerfile.process -t sfs-process .
docker build -f Dockerfile.train -t sfs-train .
docker build -f Dockerfile.train.cpu -t sfs-train-cpu .
docker build -f Dockerfile.test -t sfs-test .

# 1. Preprocess events.root -> shards/
docker run --rm -v "$PWD:/data" \
  -e ROOT_FILE=/data/events.root \
  -e SHARDS_DIR=/data/shards \
  sfs-process

# 2. Train on CUDA GPU (pass --ipc=host or --shm-size when NUM_WORKERS > 0)
docker run --rm --gpus all --ipc=host -v "$PWD:/data" \
  -e SHARDS_DIR=/data/shards \
  -e CHECKPOINT_PATH=/data/checkpoints/checkpoint.pt \
  -e LOSS_LOG_PATH=/data/loss.tsv \
  sfs-train

# 3. Train on CPU
docker run --rm --ipc=host -v "$PWD:/data" \
  -e SHARDS_DIR=/data/shards \
  -e CHECKPOINT_PATH=/data/checkpoints/checkpoint.pt \
  -e LOSS_LOG_PATH=/data/loss.tsv \
  sfs-train-cpu
```

> **Build tips:** On `Dockerfile.train`, narrow `--build-arg TORCH_CUDA_ARCH_LIST="8.6"` to speed up compilation, tune `--build-arg MAX_JOBS=2` on low-RAM hosts, or pass `--build-arg PYTORCH_IMAGE=pytorch/pytorch:2.2.1-cuda12.1-cudnn8-devel` for CUDA 12.1. Both training Dockerfiles also accept `MINKOWSKI_ENGINE_REPO` and `MINKOWSKI_ENGINE_REF`. On `linux/arm64` hosts where PyTorch's `/whl/cpu` index lacks a `2.1.2` wheel, build with `--platform linux/amd64` or override `--build-arg TORCH_INDEX_URL=https://pypi.org/simple`.

---

## Tests

The test suite uses Python's standard `unittest` runner (and is also compatible with `pytest`). Pure-Python and NumPy unit tests run everywhere; integration tests requiring `torch`, `uproot`, or `MinkowskiEngine` skip automatically when those packages are unavailable.

```bash
# Run locally (or via `make test`)
python -m unittest discover -s tests -v

# Run the full test suite inside Dockerfile.test (all dependencies installed)
docker build -f Dockerfile.test -t sfs-test .
docker run --rm sfs-test
# Or: make docker-test

# Common Makefile shortcuts (run `make help` for the full list and overrides)
make check
make build-process && make process ROOT_FILE=events.root SHARDS_DIR=shards
make build-train && make train
make build-train-cpu && make train-cpu
```

---

## Configuration

All settings are read from environment variables in [`config.py`](config.py):

### Preprocessing (`process.py`)

| Variable | Aliases | Default | Description |
| :--- | :--- | :--- | :--- |
| `ROOT_FILE` | — | `events.root` | Input ROOT file path |
| `TREE` | — | `events` | Input `TTree` name |
| `BR_U`, `BR_V`, `BR_W` | — | `detector_image_{u,v,w}` | Plane image branch names |
| `BR_Y` | — | `is_signal` | Binary label branch name |
| `BR_WGT` | — | `w_nominal` | Event weight branch name |
| `H`, `W` | — | `512`, `512` | Expected plane height and width (auto-inferred if all three planes agree) |
| `THRESH` | — | `0.0` | Keep pixels strictly greater than `THRESH` |
| `STRICT_SHAPES` | — | `0` | Set to `1` to raise on malformed events instead of zero-filling |
| `SHARD_EVENTS` | — | `2048` | Events packed per `shard_*.pt` file |
| `CHUNK_EVENTS` | — | `256` | Entries read per `uproot` chunk |
| `MAX_BAD_EVENT_LOG` | — | `25` | Maximum malformed-event warnings emitted |
| `UPROOT_DECOMP_WORKERS` | — | `2` | Thread pool size for `uproot` decompression (`0` disables) |
| `FAULTHANDLER_TIMEOUT` | — | `120` | Seconds before dumping a traceback on a stalled chunk read |
| `SHARDS_DIR` | `PROCESS_OUT_DIR`, `SHARDS_OUT` | `shards` | Output directory for shards and `index.pt` |

### Model & Training (`train.py`)

| Variable | Aliases | Default | Description |
| :--- | :--- | :--- | :--- |
| `BACKBONE` | — | `small` | `MultiPlaneSparseEvidenceUResNet` preset (`tiny`, `small`, `base`, `wide`) |
| `EMBED_DIM` | — | `256` | Projected embedding dimension (class default is `128`) |
| `SEED` | — | `123` | RNG seed for NumPy, PyTorch, CUDA, split, and sampler |
| `BATCH_SIZE` | `BATCH` | `32` | Total batch size (must be even for balanced sampling) |
| `NUM_WORKERS` | — | `4` | `DataLoader` worker count (`persistent_workers` enabled when `> 0`) |
| `MAX_STEPS` | — | `10000` | Number of optimisation steps |
| `LR0` | `LR` | `0.01` | Initial SGD learning rate |
| `WEIGHT_DECAY` | — | `1e-4` | SGD weight decay |
| `MOMENTUM` | — | `0.9` | SGD momentum |
| `POLY_POWER` | — | `0.9` | Exponent for polynomial LR decay |
| `VAL_FRACTION` | `VAL_FRAC` | `0.1` | Fraction of valid (`nnz > 0`) events reserved for validation (`[0, 1)`) |
| `VAL_EVERY` | — | `2000` | Run validation every `N` steps (`0` disables) |
| `VAL_BATCHES` | — | `50` | Number of validation batches per evaluation when uncached |
| `VAL_CACHE_BATCHES` | — | `0` | Number of validation batches pinned in RAM (`0` disables caching) |
| `CHECKPOINT_EVERY` | — | `1000` | Save step `0` and every `N` steps (`0` disables) |
| `CHECKPOINT_PATH` | `OUT` | `checkpoints/checkpoint.pt` | Base path used to format `<stem>_step<step:07d><suffix>` |
| `LOSS_LOG_PATH` | — | `loss.tsv` | TSV training/validation loss log path |
| `LOG_FLUSH_EVERY` | — | `50` | Flush interval (in steps) for `LOSS_LOG_PATH` (`0` disables) |
| `TRAIN_DIAGNOSTICS_EVERY` | — | `0` | Print logit stats and gradient L2 norm every `N` steps (`0` disables) |

---

## Files

- [`config.py`](config.py): Environment-variable parsing, aliases, and default settings for preprocessing, model, and training.
- [`process.py`](process.py): Streaming `uproot` reader, sparsification (`event_to_sparse`), shard packing (`pack_events`), and atomic `index.pt`/shard writer (`write_shards_from_root`).
- [`dataset.py`](dataset.py): LRU-cached `ShardDataset`, weight-sampled `BalancedBatchSampler`, and `collate_sparse_planes` (`collate_me_fusion`).
- [`model.py`](model.py): `MultiPlaneSparseEvidenceUResNet` 2D sparse UResNet with preset configurations, local evidence pooling, and optional embedding correction (`ZeroInitCorrection`).
- [`train.py`](train.py): End-to-end training and validation loop (`train_llr`), polynomial LR schedule (`poly_lr`), TSV logging, and checkpoint serialisation.
- [`Dockerfile.process`](Dockerfile.process), [`Dockerfile.train`](Dockerfile.train), [`Dockerfile.train.cpu`](Dockerfile.train.cpu), [`Dockerfile.test`](Dockerfile.test), [`.dockerignore`](.dockerignore), [`Makefile`](Makefile): Container definitions, test image, and build/run shortcuts.
- [`tests/`](tests/): `unittest` suite covering `config.py`, `process.py`, `dataset.py`, `model.py`, and `train.py` (with automatic skips when optional dependencies are absent).
