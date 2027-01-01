# CUHK Avenue dataset audit

- Training videos: 16 (normal-only protocol)
- Held-out testing videos: 21
- Ground-truth videos: 21
- Frame alignment: True
- Spatial labels: MATLAB volLabel cell array of uint8 pixel masks

| Split | Video | FPS | Resolution | Decoded frames | GT frames | Frames with mask |
|---|---|---:|---:|---:|---:|---:|
| training_normal_only | 01.avi | 25.000 | 640x360 | 1364 | — | — |
| training_normal_only | 02.avi | 25.000 | 640x360 | 1511 | — | — |
| training_normal_only | 03.avi | 25.000 | 640x360 | 1487 | — | — |
| training_normal_only | 04.avi | 25.000 | 640x360 | 1511 | — | — |
| training_normal_only | 05.avi | 25.000 | 640x360 | 815 | — | — |
| training_normal_only | 06.avi | 25.000 | 640x360 | 1511 | — | — |
| training_normal_only | 07.avi | 25.000 | 640x360 | 1099 | — | — |
| training_normal_only | 08.avi | 25.000 | 640x360 | 1017 | — | — |
| training_normal_only | 09.avi | 25.000 | 640x360 | 1391 | — | — |
| training_normal_only | 10.avi | 25.000 | 640x360 | 1223 | — | — |
| training_normal_only | 11.avi | 25.000 | 640x360 | 781 | — | — |
| training_normal_only | 12.avi | 25.000 | 640x360 | 145 | — | — |
| training_normal_only | 13.avi | 25.000 | 640x360 | 366 | — | — |
| training_normal_only | 14.avi | 25.000 | 640x360 | 510 | — | — |
| training_normal_only | 15.avi | 25.000 | 640x360 | 353 | — | — |
| training_normal_only | 16.avi | 25.000 | 640x360 | 244 | — | — |
| held_out_test | 01.avi | 25.000 | 640x360 | 1439 | 1439 | 408 |
| held_out_test | 02.avi | 25.000 | 640x360 | 1211 | 1211 | 89 |
| held_out_test | 03.avi | 25.000 | 640x360 | 923 | 923 | 87 |
| held_out_test | 04.avi | 25.000 | 640x360 | 947 | 947 | 93 |
| held_out_test | 05.avi | 25.000 | 640x360 | 1007 | 1007 | 318 |
| held_out_test | 06.avi | 25.000 | 640x360 | 1283 | 1283 | 429 |
| held_out_test | 07.avi | 25.000 | 640x360 | 605 | 605 | 123 |
| held_out_test | 08.avi | 25.000 | 640x360 | 36 | 36 | 36 |
| held_out_test | 09.avi | 25.000 | 640x360 | 1175 | 1175 | 289 |
| held_out_test | 10.avi | 25.000 | 640x360 | 841 | 841 | 133 |
| held_out_test | 11.avi | 25.000 | 640x360 | 472 | 472 | 144 |
| held_out_test | 12.avi | 25.000 | 640x360 | 1271 | 1271 | 190 |
| held_out_test | 13.avi | 25.000 | 640x360 | 549 | 549 | 75 |
| held_out_test | 14.avi | 25.000 | 640x360 | 507 | 507 | 74 |
| held_out_test | 15.avi | 25.000 | 640x360 | 1001 | 1001 | 90 |
| held_out_test | 16.avi | 25.000 | 640x360 | 740 | 740 | 109 |
| held_out_test | 17.avi | 25.000 | 640x360 | 426 | 426 | 384 |
| held_out_test | 18.avi | 25.000 | 640x360 | 294 | 294 | 294 |
| held_out_test | 19.avi | 25.000 | 640x360 | 248 | 248 | 140 |
| held_out_test | 20.avi | 25.000 | 640x360 | 273 | 273 | 154 |
| held_out_test | 21.avi | 25.000 | 640x360 | 76 | 76 | 53 |

MAT variables, dimensions, and data types are recorded in the companion JSON.
Ground-truth labels were used only for held-out testing, never for model fitting.
