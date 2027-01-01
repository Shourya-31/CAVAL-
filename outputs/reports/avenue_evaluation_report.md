# CUHK Avenue evaluation report

- Checkpoint: `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\checkpoints\avenue\normal_forecast_seed17_20270101_135021\best.pt`
- Trained epochs: 10
- Split: 12 normal train, 4 normal validation, 21 held-out test videos
- Evaluated frames: 15324
- Positive frames from official pixel masks: 3712
- Training objective: normal-only next-frame scene/motion/object feature forecasting
- Test annotations are used only for final evaluation.

| Ablation | ROC-AUC | AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| object_only | 0.6556190339289321 | 0.3703344616611219 | 0.5676 | 0.0226 | 0.0435 |
| scene_only | 0.6704858051309882 | 0.42282903277046735 | 0.3523 | 0.0084 | 0.0163 |
| motion_only | 0.5232062439866012 | 0.2961783864524728 | 0.6032 | 0.0504 | 0.0930 |
| object_scene | 0.6711427782236271 | 0.38903960958096895 | 0.7868 | 0.0288 | 0.0556 |
| object_motion | 0.6063603778827195 | 0.307604806079525 | 0.4330 | 0.0226 | 0.0430 |
| scene_motion | 0.6727927393035742 | 0.5003913708548714 | 1.0000 | 0.0032 | 0.0064 |
| full_caval | 0.6495544331369452 | 0.4076617342886263 | 1.0000 | 0.0202 | 0.0396 |

Spatial scores are the official per-video fraction of frames whose predicted box-union mask IoU is strictly greater than the reported threshold.
Ablations mask branches during inference on the shared full-model checkpoint; they are not independently retrained.
