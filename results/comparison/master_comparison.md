| Owner | Run | Params | Test Macro-F1 | 95% CI | Test BalAcc | PR-AUC | Accuracy | ECE (Before -> After) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| Sadia Halima | `B1_MLP_patient_p0` | 3878 | 0.4849 | - | 0.4848 | - |  | - |
| Sadia Halima | `B1_MLP_patient_p1` | 3878 | 0.4905 | - | 0.4794 | - |  | - |
| Sadia Halima | `B1_MLP_patient_p2` | 3878 | 0.4531 | - | 0.4803 | - |  | - |
| Sadia Halima | `B2_PlainCNN_patient_p0` | 73350 | 0.4484 | - | 0.4823 | - |  | - |
| Sadia Halima | `B2_PlainCNN_patient_p1` | 73350 | 0.3937 | - | 0.4315 | - |  | - |
| Sadia Halima | `B2_PlainCNN_patient_p2` | 73350 | 0.4059 | - | 0.4706 | - |  | - |
| Sadia Halima | `B1_MLP_random_p0` | 3878 | 0.6823 | - | 0.6476 | - |  | - |
| Sadia Halima | `B1_MLP_random_p1` | 3878 | 0.6791 | - | 0.6477 | - |  | - |
| Sadia Halima | `B1_MLP_random_p2` | 3878 | 0.6902 | - | 0.6452 | - |  | - |
| Sadia Halima | `B2_PlainCNN_random_p0` | 73350 | 0.8188 | - | 0.8383 | - |  | - |
| Sadia Halima | `B2_PlainCNN_random_p1` | 73350 | 0.8823 | - | 0.8805 | - |  | - |
| Sadia Halima | `B2_PlainCNN_random_p2` | 73350 | 0.8333 | - | 0.8576 | - |  | - |
| Sadia Ahmad | `e1_vgg1d_ce` | 408998 | 0.4319 | [0.3501, 0.5114] | 0.4344 | 0.4537 | 0.7879 | 0.0893 -> 0.0734 |
| Sadia Ahmad | `e1_inception1d_ce` | 49518 | 0.4106 | [0.3263, 0.4710] | 0.4579 | 0.4599 | 0.7877 | 0.0877 -> 0.2123 |
| Sadia Ahmad | `e3_vgg1d_weighted_ce` | 408998 | 0.3897 | [0.3096, 0.4548] | 0.481 | 0.4485 | 0.6373 | 0.1466 -> 0.1343 |
| Sadia Ahmad | `e3_vgg1d_focal` | 408998 | 0.368 | [0.2789, 0.4309] | 0.4395 | 0.4707 | 0.6602 | 0.0534 -> 0.0538 |
