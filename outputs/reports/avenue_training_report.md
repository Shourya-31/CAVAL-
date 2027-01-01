# CUHK Avenue training report

- Status: trained
- Protocol: normal-only; held-out testing videos and masks excluded from training
- Objective: normal-only next-frame scene/motion/object feature forecasting
- Device: cuda
- Seed: 17
- Epochs completed: 10
- Best epoch: 10
- Best validation loss: 0.00351512
- Training duration (sum of epochs): 187.6 seconds
- Peak allocated GPU memory: 290010624 bytes
- Best checkpoint: `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\checkpoints\avenue\normal_forecast_seed17_20270101_135021\best.pt`
- Training history: `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\logs\normal_forecast_seed17_20270101_135021_training_history.csv`
- Dataset audit: `C:\Users\OMEN\.copilot\chats\cb06986f-4228-4350-a2e7-9ed84b413007\CAVAL\outputs\reports\avenue_dataset_audit.md`

Train and validation videos are normal-only clips from `training_videos`; test clips and annotations are excluded from optimization.
