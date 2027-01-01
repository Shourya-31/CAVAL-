# CAVAL

**Context-Aware Video Anomaly Localisation Framework** is a modular PyTorch
research baseline that produces frame-level anomaly scores and retains
object-, scene-, and motion-branch evidence for inspection.

> **Research status:** an inference pass is not training or evaluation. Scores
> from a missing checkpoint are explicitly marked as untrained diagnostics.
> No dataset, frame labels, detector weights, or CAVAL checkpoint is bundled.
> The synthetic smoke clip is only an execution test.

## Problem and architecture

Video anomaly detection asks which frames deviate from expected activity.
CAVAL targets fine-grained contextual inspection: whether object evidence,
scene context, or motion contributes an association with a frame score. The
attention weights and branch heads are model diagnostics; they do **not** prove
the causal reason an event is anomalous.

The primary architectural source is the supplied CAVAL presentation. Its
results/ablation slides are placeholders, so this project makes no claims about
reported performance. The accident-anticipation paper informs only the use of
temporal fusion and time-aware weighting; its diffusion denoising and
actor-critic policy are not part of CAVAL.

```mermaid
flowchart LR
    V[Video] --> F[Frame sampling, resize, source timestamps]
    F --> X[Shared trainable visual CNN]
    F --> D[Object proposals or optional COCO detector]
    D --> R[ROI crops, boxes, confidence]
    F --> S[Scene embeddings]
    F --> M[DisMo embeddings or Farneback flow]
    X --> O[Object-aware context attention + temporal GRU]
    R --> O
    S --> C[Scene-aware difference fusion + MLP]
    O --> C
    M --> T[Motion projection + temporal GRU]
    O --> G[Branch projections, learned gates, time embedding]
    C --> G
    T --> G
    G --> H[Temporal GRU]
    H --> P[Frame-wise logits + sigmoid probabilities]
    P --> E[CSV, evidence JSON, score graph, annotated video]
```

### Modules

| Module | Responsibility |
| --- | --- |
| `feature_extraction/frame_extractor.py` | Decode/sampling, source frame indices and timestamps |
| `feature_extraction/object_detector.py` | OpenCV moving-region proposals; optional pretrained torchvision detector |
| `feature_extraction/object_features.py` | ROI crops, normalized boxes, confidence, appearance summaries |
| `feature_extraction/visual_features.py` | RGB frame normalization for the trainable visual encoder |
| `feature_extraction/scene_features.py` | Scene statistics and spatial color descriptor |
| `feature_extraction/motion_features.py` | Official DisMo `forward_sliding` adapter or named Farneback fallback |
| `models/feature_extractor.py` | Shared compact trainable frame/ROI CNN |
| `models/object_aware.py` | Scene-conditioned object attention and temporal modeling |
| `models/scene_aware.py` | Global features, temporal differences, object-context MLP fusion |
| `models/motion_aware.py` | Motion projection and temporal GRU |
| `models/feature_fusion.py` | Branch alignment, learned gates, time embedding, GRU and frame weights |
| `models/context_localizer.py` | Frame logits, probabilities, branch scores and attention |
| `training/` | Strict frame-supervised dataset, video split, BCE loss and checkpointed trainer |
| `evaluation/` | Frame/temporal metrics and seven branch ablations |
| `inference/` | Video prediction, structured contextual evidence and visual outputs |

The visual CNN is initialized from scratch and is trained with CAVAL. It is not
a pretrained semantic encoder. The default object backend uses explicitly-labelled **moving foreground
proposals**, not semantic object categories, so the smoke test does not
silently download model weights. Set `backend: auto` to try torchvision's
pretrained Faster R-CNN COCO detector; if its weights cannot be obtained or
loaded, it logs the error and falls back to foreground proposals.

## Installation

The implementation targets Python 3.11 and supports CPU or CUDA. Python 3.11 is
recommended for a clean Ubuntu 22.04/WSL2 environment. Python 3.11 was not
installed on the development machine, so local execution uses a separate
CPython 3.12.10 environment. The machine has an NVIDIA RTX 4060 and a
CUDA-capable driver; the code supports Python 3.11 and 3.12. Use a separate
environment:

### Ubuntu 22.04 / WSL2

```bash
cd CAVAL
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Choose **one** PyTorch build. For the CUDA 12.6 wheels used by the inspected
DisMo README (the NVIDIA driver must support CUDA 12.6):

```bash
pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu126
```

For CPU-only use:

```bash
pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining packages and check the runtime:

```bash
pip install -r requirements.txt
python -c "import torch, torchvision, cv2; print(torch.__version__, torchvision.__version__, cv2.__version__, torch.cuda.is_available())"
```

For Windows PowerShell, use `py -3.11 -m venv .venv` and activate with
`.venv\Scripts\Activate.ps1`. Use CPython, not an MSYS2 Python build: the latter
does not accept the standard PyTorch Windows wheel tags.

## Dataset preparation

The generic supervised pipeline does not download datasets. UCSD Ped2,
ShanghaiTech, or a custom video set can be supplied by the user after checking
each dataset's terms. CUHK Avenue recovery and its normal-only experiment are
documented separately below. Put generic videos below `data/raw/` and
configure `data.video_dir` in `configs/default.yaml`.

### Frame-wise CSV annotations

Create `data/annotations/frame_annotations.csv` with exactly these required
columns:

```csv
video,frame_index,label
train/normal_001.mp4,0,0
train/normal_001.mp4,1,0
train/normal_001.mp4,2,1
```

`frame_index` is the original zero-based video frame index; `label` is binary.
Every sampled frame in each selected video must have a row. Missing labels are
an error, not silently treated as normal. Relative video paths are preferred
when filenames are not unique.

### Temporal interval JSON

Alternatively, create `data/annotations/temporal_intervals.json`:

```json
{
  "videos": [
    {
      "video": "test/event_001.mp4",
      "intervals": [
        {"start_frame": 120, "end_frame": 168}
      ]
    }
  ]
}
```

Intervals are inclusive. `start_time`/`end_time` (seconds) are also accepted.
Outside intervals is interpreted as normal, so interval annotations must
describe the complete video timeline. Video-level labels are never expanded
into fabricated frame labels.

The trainer splits **videos**, using `seed`, `data.test_fraction`, and
`training.validation_fraction`. A leakage-free train/validation/test split
requires at least three separately annotated videos.

### CUHK Avenue normal-only experiment

The Avenue archive is available from the official [CUHK Avenue dataset
page](https://www.cse.cuhk.edu.hk/~leojia/projects/detectabnormal/dataset.html).
Do not use third-party mirrors. To recover archives on Windows, follow that
page's current download links and save the files separately before validation:

```powershell
New-Item -ItemType Directory -Force F:\cuhk_avenue\official_recovery
curl.exe --fail --location --retry 5 --retry-all-errors --continue-at - `
  --output F:\cuhk_avenue\official_recovery\Avenue_Dataset.zip.part `
  https://www.cse.cuhk.edu.hk/~leojia/projects/detectabnormal/Avenue_Dataset.zip
if ($LASTEXITCODE -ne 0) { throw "Avenue dataset download failed" }
Rename-Item F:\cuhk_avenue\official_recovery\Avenue_Dataset.zip.part Avenue_Dataset.zip
curl.exe --fail --location --retry 5 --retry-all-errors --continue-at - `
  --output F:\cuhk_avenue\official_recovery\ground_truth_demo.zip.part `
  https://www.cse.cuhk.edu.hk/~leojia/projects/detectabnormal/ground_truth_demo.zip
if ($LASTEXITCODE -ne 0) { throw "Avenue labels download failed" }
Rename-Item F:\cuhk_avenue\official_recovery\ground_truth_demo.zip.part ground_truth_demo.zip
```

Run preparation from the project root. It validates both ZIP central
directories and CRCs before extraction, refuses to overwrite existing data,
decodes every video, reads each `volLabel` MAT cell array, and checks all frame
alignments:

```powershell
.\.venv\Scripts\python.exe prepare_avenue.py `
  --dataset-archive F:\cuhk_avenue\official_recovery\Avenue_Dataset.zip `
  --ground-truth-archive F:\cuhk_avenue\official_recovery\ground_truth_demo.zip
```

The dataset and ground-truth paths are configurable under `avenue` in
`configs/default.yaml`. For this benchmark, training splits only the 16
normal `training_videos` into training and validation **by video**. Test videos
and masks are excluded from model selection and all gradient updates. Since
the training split has no abnormal frame labels, the Avenue path uses a
normal-only next-frame feature forecasting objective (Smooth L1 over scene,
Farneback motion, and object-summary features); it does not expand video labels
into frame labels.

```powershell
.\.venv\Scripts\python.exe train_avenue.py --config configs/default.yaml
.\.venv\Scripts\python.exe evaluate_avenue.py `
  --config configs/default.yaml `
  --checkpoint checkpoints\avenue\<run-name>\best.pt
```

Training atomically updates a `last.pt` checkpoint each epoch and writes the
best validation checkpoint, optimizer state, training history, GPU-memory
measurements, and report. Resume a stopped run from its last committed epoch
with a larger total epoch count:

```powershell
.\.venv\Scripts\python.exe train_avenue.py `
  --config configs/default.yaml `
  --resume checkpoints\avenue\<run-name>\last.pt `
  --epochs 15
```

Evaluation reads annotations only after loading the
trained checkpoint and calibrates scores from held-out normal training
videos. It produces temporal ROC-AUC/AP and official Avenue spatial
mask-IoU accuracies at thresholds 0.2–0.8. Spatial predictions are unions of
foreground proposal boxes on anomalous frames; they are not pixel-level model
outputs. Seven branch configurations are inference-time masks on the shared
full-model checkpoint, not separately trained ablations.

Reports, predictions, graphs, and annotated test video are written under
`outputs/`; generated datasets, caches, and checkpoints remain excluded by
`.gitignore`. Do not interpret smoke tests, untrained inference, or any run
without a completed Avenue training report as benchmark results.

The recorded local run used seed 17, CUDA on an RTX 4060 Laptop GPU, and 10
epochs. It selected epoch 10 (validation forecasting loss 0.003515) from 12
normal training clips and 4 normal validation clips. Evaluation used all 21
held-out clips (15,324 frames, 3,712 positive frames). Full CAVAL measured
frame ROC-AUC 0.6496 and AP 0.4077; at the validation-calibrated 0.99 score
quantile its precision was 1.000, recall 0.0202, and F1 0.0396. Temporal-event
F1 at that threshold was 0.0. The best inference ablation by frame ROC-AUC was
scene+motion (0.6728 AUC, 0.5004 AP), but its recall was 0.0032. These are
single-seed results from this implementation, not state-of-the-art claims.
The full-model official spatial score was 0.6452 at IoU > 0.5; interpret it
with care because this metric averages thresholded IoU across every frame,
including empty-mask frames. Exact results, including all IoU thresholds and
per-video measurements, are in the generated reports and CSV files.

## Training

```bash
python train.py --config configs/default.yaml
```

The supervised objective is masked `BCEWithLogitsLoss`, with AdamW and a
validation-loss scheduler. Training history is written to
`outputs/logs/training_history.csv`, loss curves to
`outputs/graphs/training_loss.png`, and per-epoch/best checkpoints to
`checkpoints/`. Resume with:

```bash
python train.py --config configs/default.yaml \
  --resume checkpoints/caval_epoch_005.pt
```

The default `pos_weight: auto` estimates class balance only from sampled
frame-level labels in the training-video split (including explicitly complete
interval annotations); it never uses video-level labels or validation/test
labels. A positive numeric weight can be configured if preferred.

## Evaluation and ablations

```bash
python evaluate.py --config configs/default.yaml \
  --checkpoint checkpoints/caval_best.pt
```

Supported outputs include frame ROC-AUC, average precision, precision, recall,
F1, and thresholded temporal-event precision/recall/F1 (segment IoU matching).
ROC-AUC is reported as unavailable for single-class evaluation sets; AP is
unavailable when there are no positive frames. Seven ablations are generated:
object, scene, motion, object+scene, object+motion, scene+motion, and full
CAVAL. `outputs/predictions/ablation_results.csv/.json`,
`evaluation_predictions.csv`, and `outputs/graphs/ablation.png` contain results
when both a checkpoint and annotated videos exist. Otherwise a `not_evaluated`
status with the missing prerequisite is saved; no scores are fabricated.
No external baseline or SOTA comparison is configured.

## Inference

```bash
python inference.py --video data/raw/sample.mp4 \
  --checkpoint checkpoints/caval_best.pt \
  --threshold 0.5
```

Outputs are saved under `outputs/predictions/`, `outputs/graphs/`, and
`outputs/videos/`: frame-index/timestamp/probability CSV, contextual evidence
JSON (branch scores, fusion weights, object boxes/confidence/attention, scene
and motion statistics), score graph, and annotated MP4. Threshold is adjustable
with `--threshold` or `inference.anomaly_threshold`.

If no checkpoint is passed, inference is allowed for pipeline inspection but
logs and records `untrained_random_initialization`; such probabilities and
timestamps are not anomaly predictions or research results.

### Object detector options

The default `features.detector.backend: foreground` runs without downloading
weights; output labels identify these as
`opencv_foreground_motion_proposals`. To require the semantic detector without
fallback, set `backend: torchvision` and `pretrained: true`. For offline
semantic detections, supply a compatible `weights_path`. To attempt loading
the pretrained COCO weights with a labelled fallback, use `backend: auto`.
An untrained
torchvision detector is rejected.

### DisMo motion option

The official repository README and `dismo/model.py` were inspected. The
standalone `motion_extractor_large` is loaded via the actual `torch.hub`
entrypoint and its `forward_sliding` method. The README specifies RGB input
`[B,T,H,W,C]` in `[-1,1]`, 256×256, a four-frame lookahead, and output length
`T-4`; the source defines 128-D motion vectors. CAVAL pads the unrepresented
tail with zeros to retain frame/timestamp alignment.

To opt in, install the versions required by the official repository in a
compatible environment, ensure you are permitted to use its weights, then set
`features.motion.backend: dismo`. DisMo weights are released under
**CC BY-NC 4.0** and are not bundled or downloaded by default. If integration
cannot load, a logged warning identifies the exception and inference switches
to `opencv_farneback_optical_flow`; outputs record the actual backend. Optical
flow is never labelled DisMo.

## Smoke test and tests

```bash
python smoke_test.py
python -m unittest discover -s tests -v
```

The smoke command creates `data/processed/synthetic_smoke_video.mp4` and runs
the complete untrained inference path. It makes no labels and performs no
training. Outputs under `outputs/` are explicitly marked as smoke diagnostics.
The validated run produced:

- `outputs/predictions/synthetic_smoke_video_frame_scores.csv`
- `outputs/predictions/synthetic_smoke_video_context_evidence.json`
- `outputs/graphs/synthetic_smoke_video_scores.png`
- `outputs/videos/synthetic_smoke_video_annotated.mp4`
- `outputs/predictions/ablation_results.csv` and
  `outputs/predictions/evaluation_metrics.csv` (both report `not_evaluated`
  because no trained checkpoint or labelled dataset is available)

The CSV and visualization identify their scores as untrained diagnostics; they
are not anomaly predictions or research results.

## Experimental results and current limitations

CUHK Avenue is user-provided and is not redistributed in this repository.
Dataset audit, training, and evaluation reports under
`outputs/reports/avenue_*.md` record only validated dataset properties and
actual completed runs. No fabricated SOTA comparison is reported.

Known limitations:

- The Avenue default foreground proposal backend is not a semantic object detector.
- The visual CNN is a compact trainable baseline, not pretrained ImageNet or
  DINOv2 features.
- DisMo inference requires optional dependencies and licensed pretrained
  weights; the default motion backend is Farneback flow.
- Interval labels must represent complete normal/abnormal timelines.
- CAVAL does not implement accident anticipation, diffusion denoising, or
  causal explanations.
- The local machine had Python 3.12 rather than the requested 3.11 runtime;
  Python 3.11 remains the documented target. CUDA execution is reported only
  if the installed PyTorch build detects the GPU.

## References

- CAVAL architecture and motivation: user-provided
  *CAVAL: Context-Aware Video Anomaly Localisation Framework* presentation.
- Ressler-Antal et al., *DisMo: Disentangled Motion Representations for
  Open-World Motion Transfer*, NeurIPS 2025. Official implementation:
  [CompVis/DisMo](https://github.com/CompVis/DisMo); paper:
  [arXiv:2511.23428](https://arxiv.org/abs/2511.23428).
- Liu et al., *Predict and Resist: Long-Term Accident Anticipation under
  Sensor Noise*, user-provided paper. Used only as a reference for temporal
  fusion/time-weighting ideas, not as the CAVAL architecture.

## Publish to your own GitHub repository

The project is prepared locally on branch `main`; no remote is configured and
nothing is pushed. After creating an empty GitHub repository, run these from
the project root (replace the URL with your own):

```bash
git status
git add .
git commit -m "Add CAVAL video anomaly localisation framework"
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u origin main
```

Datasets, model weights, virtual environments, and generated smoke-test videos
are excluded by `.gitignore`.
