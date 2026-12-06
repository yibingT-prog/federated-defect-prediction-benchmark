FedDP Gaussian extension / 2026-11-24
Independent privacy-utility study; not homogeneous method-comparison results.
Six conditions, C=1, sigma=0/.1/.25/.5/1 plus true no-clip/no-noise baseline.
23 targets, 10 training seeds, 50 rounds: 1380 formal runs.
Preserve public project exclusion, LR, oversampling, LHA, original aggregation and distillation.
One perturbed client model is reused for both aggregation and teacher predictions.
LHA weights, counts and auxiliary training statistics are not protected. No formal DP claim.
Run with original FedDP dependencies: python -u run_study.py
Controller gates formal matrix on unit tests, 12 full pilots, baseline equivalence and resume equivalence.
Pilot outputs are separate; all formal tasks are newly executed.
Monitor study_status.json and conditions/<name>/status.json.
Stop the controller service to stop scheduling; avoid killing writes. Checkpoints resume at round boundaries.
Do not launch a second controller or remove locks while processes are running.
Check execution fingerprints before restart; preserve original result directories.
