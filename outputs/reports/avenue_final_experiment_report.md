# CUHK Avenue CAVAL experiment report

## Dataset and protocol

- Verified official normal training videos: 16 (12 training, 4 validation).
- Verified validation videos: 4 normal clips, split by video.
- Held-out test videos: 21.
- Test frames evaluated: 15324; positive frames: 3712.
- Official test pixel masks are used only for final evaluation.
- Dataset audit: `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\reports\avenue_dataset_audit.json`.

## Training

- Objective: normal-only next-frame scene/motion/object feature forecasting.
- Checkpoint: `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\checkpoints\avenue\normal_forecast_seed17_20270101_135021\best.pt`.
- Training report: `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\reports\avenue_training_report.json`.

## Frame-level results and inference ablations

| Ablation | ROC-AUC | Average precision | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| object_only | 0.6556190339289321 | 0.3703344616611219 | 0.5676 | 0.0226 | 0.0435 |
| scene_only | 0.6704858051309882 | 0.42282903277046735 | 0.3523 | 0.0084 | 0.0163 |
| motion_only | 0.5232062439866012 | 0.2961783864524728 | 0.6032 | 0.0504 | 0.0930 |
| object_scene | 0.6711427782236271 | 0.38903960958096895 | 0.7868 | 0.0288 | 0.0556 |
| object_motion | 0.6063603778827195 | 0.307604806079525 | 0.4330 | 0.0226 | 0.0430 |
| scene_motion | 0.6727927393035742 | 0.5003913708548714 | 1.0000 | 0.0032 | 0.0064 |
| full_caval | 0.6495544331369452 | 0.4076617342886263 | 1.0000 | 0.0202 | 0.0396 |

Spatial IoU accuracies at thresholds 0.2–0.8 are included in `avenue_evaluation_report.json` and `avenue_ablation_results.csv`.

## Interpretation and limitations

- Motion uses OpenCV Farneback optical flow; no DisMo embeddings were used.
- Objects are foreground motion proposals, not semantic detector categories.
- Spatial predictions rasterize proposal boxes and are not learned pixel-level anomaly maps.
- Ablations disable branches at inference on the shared full-model checkpoint; they are not independently trained.
- The supplied local Avenue archive was incomplete; the official archive recovery and integrity-checked extraction are recorded in the dataset audit.

The branch comparisons are inference ablations over the shared trained checkpoint, not independently trained ablation models. No baseline or state-of-the-art comparison is claimed.

## Reproduction commands

```powershell
.\.venv\Scripts\python.exe prepare_avenue.py --dataset-archive F:\cuhk_avenue\official_recovery\Avenue_Dataset.zip --ground-truth-archive F:\cuhk_avenue\official_recovery\ground_truth_demo.zip
.\.venv\Scripts\python.exe train_avenue.py --config configs/default.yaml
.\.venv\Scripts\python.exe evaluate_avenue.py --config configs/default.yaml --checkpoint <best-checkpoint-path>
```

## Generated artifacts

- `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\predictions\avenue_frame_scores.csv`
- `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\predictions\avenue_video_scores.csv`
- `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\predictions\avenue_localisation_predictions.json`
- `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\predictions\avenue_ablation_results.csv`
- `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\graphs\avenue_frame_roc.png`
- `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\graphs\avenue_precision_recall.png`
- `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\graphs\avenue_ablation_comparison.png`
- `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\graphs\avenue_training_loss.png`
- `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\graphs\avenue_01_temporal_scores.png`
- `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\videos\avenue\avenue_01_annotated.mp4`
- `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\reports\avenue_final_experiment_report.md`
