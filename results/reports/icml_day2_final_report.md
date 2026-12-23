# ICML/TMLR Day-2 Final Consolidated Report

Generated (UTC): `2026-12-16T08:00:10.871051+00:00`

> Statistical note: All rate CIs are **95% Wilson score CIs**. All paired comparisons report **Paired Bootstrap 95% CIs** (`B=2000`), **Exact Two-Sided McNemar p-values** (exact scientific notation when `< 1e-4`, never `p=0`), and **Holm–Bonferroni family-adjusted p-values**.

## Section 1: Reproducibility Manifest, Episode Accounting & Forensic Audit

### Environment & Git Reproducibility Manifest

| Field | Value |
| --- | --- |
| GPU | `NVIDIA GeForce RTX 5090` (`sm_120`) |
| NVIDIA Driver / CUDA Runtime | `620.73.04` / `12.8` |
| Python / PyTorch | `3.12.16` / `2.11.0+cu128` |
| Transformers / LeRobot / LIBERO | `5.22.2` / `0.7.1` / `0.1.6` |
| Git Commit (Dirty) | `f4b6d99` (`dirty=True`) |

### Total Closed-Loop Episode Accounting (`13736` episodes across `30` completed runs)

| Experiment | Suite | Status | Episodes | Conditions | Tasks | Seeds |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `libero_goal_10tasks` | `libero_goal` | COMPLETED | 240 | 8 | 10 | 3 |
| `libero_goal_10tasks_10seeds` | `libero_goal` | COMPLETED | 900 | 9 | 10 | 10 |
| `libero_goal_10tasks_k16` | `libero_goal` | COMPLETED | 150 | 5 | 10 | 3 |
| `libero_goal_10tasks_k16_10seeds` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_10tasks_k32_scratch` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_10tasks_k8` | `libero_goal` | COMPLETED | 150 | 5 | 10 | 3 |
| `libero_goal_10tasks_k8_10seeds` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_ablation_para_geom_no_oracle` | `libero_goal` | COMPLETED | 400 | 4 | 10 | 10 |
| `libero_goal_ablation_para_only_ortho` | `libero_goal` | COMPLETED | 400 | 4 | 10 | 10 |
| `libero_goal_gen_v1` | `libero_goal` | COMPLETED | 600 | 6 | 10 | 10 |
| `libero_goal_gen_v1_k1` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_gen_v1_k2` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_gen_v1_k4` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_gen_v1_k8` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_gen_v1_layer18_only` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_gen_v1_layer36_only` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_gen_v1_mlp_pool` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_gen_v1_qwen4b` | `libero_goal` | COMPLETED | 700 | 7 | 10 | 10 |
| `libero_goal_gen_v1_refresh_curve` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_hybrid_router` | `libero_goal` | COMPLETED | 180 | 2 | 10 | 10 |
| `libero_goal_hybrid_router_mlp_pool` | `libero_goal` | COMPLETED | 180 | 2 | 10 | 10 |
| `libero_goal_pareto_4b_mlp_k4` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_pareto_4b_mlp_k4_earlyexit` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_pareto_8b_mlp_k4` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_pareto_8b_mlp_k4_earlyexit` | `libero_goal` | COMPLETED | 500 | 5 | 10 | 10 |
| `libero_goal_v4` | `libero_goal` | COMPLETED | 36 | 4 | 3 | 3 |
| `libero_multisuite_gen_v1` | `libero_goal` | COMPLETED | 600 | 6 | 10 | 10 |
| `libero_spatial_gen_v1_mlp_k4` | `libero_spatial` | COMPLETED | 400 | 4 | 10 | 10 |
| `libero_spatial_gen_v1_xattn` | `libero_spatial` | COMPLETED | 700 | 7 | 10 | 10 |
| `libero_zeroshot_v2` | `libero_goal` | COMPLETED | 600 | 6 | 10 | 10 |

### Forensic Audit of Prior Results

- **`libero_goal_gen_v1` `learned_null` audit:** Seen `2/80`, Held-out `1/20`.
  - Task `2` (seen_tasks), seed `8`, steps `278`
  - Task `4` (seen_tasks), seed `5`, steps `219`
  - Task `8` (held_out_tasks), seed `0`, steps `152`
  - Interpretation: Both seen learned_null successes (Task 2 seed 8 at 278 steps; Task 4 seed 5 at 219 steps) occur on cabinet-top placement tasks where the frozen SmolVLA visual prior occasionally places an object atop the cabinet without task-specific conditioning; 0/80 successes occur on drawer/stove/bowl/plate tasks, and 0/80 occur for MLP-Pool and Qwen3-VL-4B.
- **`text_comm` held-out `[8, 9]` reconciliation:** `libero_goal_10tasks_10seeds` = `9/20 (45.0%)` vs `libero_goal_gen_v1_refresh_curve` = `8/20 (40.0%)` (`3` discordant episodes):
  - Task `8` seed `2`: baseline=`True` (steps=96, t0=`place the bowl onto the plate`) vs refresh_curve=`False` (steps=300, t0=`place the bowl onto the plate`)
  - Task `8` seed `5`: baseline=`True` (steps=90, t0=`place the bowl onto the plate`) vs refresh_curve=`False` (steps=300, t0=`place the bowl onto the plate`)
  - Task `8` seed `9`: baseline=`False` (steps=300, t0=`place the bowl onto the plate`) vs refresh_curve=`True` (steps=85, t0=`place the bowl onto the plate`)
  - Interpretation: Both runs evaluated the same frozen Qwen3-VL-8B goal_aligned text_comm policy on held-out tasks [8, 9] with identical t=0 generated commands. The 1-episode net difference (9/20 vs 8/20; 3 discordant Task-8 seeds: +1/-2) comes from stochastic SmolVLA flow-matching noise sampling across independent runs.

## Section 2: Synchronized CUDA Event Latency, VRAM & Bridge Params/FLOPs (Track A)

Warmup: `20` discarded iterations; Timed: `200` steady-state iterations (`torch.cuda.Event` + `torch.cuda.synchronize()`; seq_len=`172`).

### Co-Resident Latency (`mean ± std / median (IQR) / P95 / P99` ms) & Memory

| Profile | Layers | `slow_prefill` (ms) | `bridge_proj` (ms) | `fast_chunk` (ms) | `text_comm` (ms) | Peak Alloc VRAM (MiB/GiB) | Peak Res VRAM (MiB/GiB) | Peak RAM (MiB) |
| --- | ---: | --- | --- | --- | --- | --- | --- | ---: |
| `qwen8b_full` | 36 | 35.61 ± 0.67 / 35.56 (IQR 0.66) / 36.84 / 38.19 | 0.35 ± 0.00 / 0.35 (IQR 0.01) / 0.36 / 0.36 | 94.01 ± 1.85 / 93.14 (IQR 0.95) / 98.35 / 99.20 | 88.22 ± 0.65 / 87.90 (IQR 0.66) / 89.33 / 90.88 | 17755.22 / 17.339 | 17808.0 / 17.391 | 18417.12 |
| `qwen8b_early_exit` | 18 | 21.46 ± 0.72 / 21.12 (IQR 0.11) / 22.92 / 23.84 | 0.20 ± 0.00 / 0.19 (IQR 0.00) / 0.20 / 0.21 | 94.49 ± 1.69 / 93.75 (IQR 0.81) / 98.73 / 100.19 | — | 9924.74 / 9.692 | 17664.0 / 17.25 | 18371.66 |
| `qwen4b_full` | 36 | 20.81 ± 0.45 / 20.81 (IQR 0.57) / 21.65 / 22.03 | 0.33 ± 0.01 / 0.33 (IQR 0.01) / 0.34 / 0.34 | 94.11 ± 1.32 / 93.74 (IQR 0.41) / 96.58 / 99.72 | 83.70 ± 1.28 / 83.20 (IQR 1.67) / 86.38 / 87.19 | 9463.12 / 9.241 | 9510.0 / 9.287 | 10161.1 |
| `qwen4b_early_exit` | 18 | 13.46 ± 0.12 / 13.44 (IQR 0.05) / 13.58 / 13.95 | 0.18 ± 0.00 / 0.17 (IQR 0.00) / 0.19 / 0.19 | 94.00 ± 0.24 / 93.97 (IQR 0.30) / 94.40 / 94.52 | — | 5988.4 / 5.848 | 9398.0 / 9.178 | 10160.43 |

### Physical Early-Exit Savings Summary

- **`qwen4b`:** Peak allocated VRAM `9463.12 MiB` -> `5988.4 MiB` (**-3474.72 MiB / -36.72%**); slow prefill speedup: **1.546x**.
- **`qwen8b`:** Peak allocated VRAM `17755.22 MiB` -> `9924.74 MiB` (**-7830.48 MiB / -44.1%**); slow prefill speedup: **1.66x**.

### Bridge-Only Compute, Params, FLOPs & Synchronized CUDA Latency

| Bridge Variant | Params (M) | MACs (GMACs) | FLOPs (GFLOPs) | Payload (KiB / SI KB) | Latency `mean±std / med (IQR) / P95 / P99` (ms) |
| --- | ---: | ---: | ---: | --- | --- |
| `mlp_pool_4b_k4_dual` | 14.696M (`14,696,195`) | 0.4629 | 0.9259 | 7.50 / 7.68 | 0.18 ± 0.00 / 0.18 (IQR 0.01) / 0.19 / 0.19 |
| `mlp_pool_4b_lmid_k4` | 14.696M (`14,696,195`) | 0.4629 | 0.9259 | 7.50 / 7.68 | 0.17 ± 0.00 / 0.17 (IQR 0.00) / 0.18 / 0.18 |
| `mlp_pool_8b_k32_dual` | 71.349M (`71,349,251`) | 0.7885 | 1.5771 | 60.00 / 61.44 | 0.35 ± 0.01 / 0.35 (IQR 0.01) / 0.36 / 0.36 |
| `mlp_pool_8b_k4_dual` | 16.272M (`16,272,131`) | 0.7335 | 1.4670 | 7.50 / 7.68 | 0.20 ± 0.00 / 0.20 (IQR 0.01) / 0.21 / 0.21 |
| `mlp_pool_8b_l18_k4` | 16.272M (`16,272,131`) | 0.7335 | 1.4670 | 7.50 / 7.68 | 0.19 ± 0.01 / 0.19 (IQR 0.00) / 0.20 / 0.20 |
| `xattn_4b_k32_dual` | 12.048M (`12,048,323`) | 1.0557 | 2.1113 | 60.00 / 61.44 | 0.33 ± 0.01 / 0.33 (IQR 0.01) / 0.34 / 0.34 |
| `xattn_8b_k32_dual` | 13.624M (`13,624,259`) | 1.3262 | 2.6524 | 60.00 / 61.44 | 0.35 ± 0.00 / 0.35 (IQR 0.00) / 0.35 / 0.36 |
| `xattn_8b_k4_dual` | 13.596M (`13,595,587`) | 1.1126 | 2.2253 | 7.50 / 7.68 | 0.30 ± 0.00 / 0.30 (IQR 0.00) / 0.31 / 0.32 |
| `xattn_8b_l18_k4` | 13.596M (`13,595,587`) | 1.1126 | 2.2253 | 7.50 / 7.68 | 0.29 ± 0.00 / 0.29 (IQR 0.00) / 0.30 / 0.30 |

## Section 3: Zero-Leakage Hybrid OOD Router Results (Track B)

- **Pure Latent (`gen_v1` 8B) reference:** Global `[0..9]` = 66.0% [56.3, 74.5] (Seen = 82.5% (66/80), Held-out = 0.0% (0/20))
- **Pure Text (`text_comm` 8B) reference:** Global `[0..9]` = 27.0% [19.3, 36.4] (Seen = 22.5% (18/80), Held-out = 45.0% (9/20))

| Variant | Status | Global `[0..9]` (95% CI) | Seen `[0..7]` | Held-out `[8,9]` | Paraphrase `[0..7]` | AUROC (Seen) | AUROC (Para) | TPR (Held->Text) | FPR (Seen->Text) | FPR (Para->Text) |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `libero_goal_hybrid_router` | COMPLETED | 60.0% [50.2, 69.1] | 75.0% (60/80) | 0.0% (0/20) | 73.8% (59/80) | 0.4650 | 0.4050 | 0.0% | 8.8% | 5.0% |

  - Global `[0..9]` vs Pure Latent: -6.0pp (95% Boot CI [-14.0,+1.0]), McNemar p=0.2101, Holm p=0.4202
  - Global `[0..9]` vs Pure Text: +33.0pp (95% Boot CI [+21.0,+45.0]), McNemar p=3.39e-06, Holm p=1.35e-05
  - Offline quantile sensitivity: `q_0.01` (tau=0.2367): TPR=0.0%, FPR_seen=1.2%, FPR_para=0.0%; `q_0.05` (tau=0.2901): TPR=0.0%, FPR_seen=8.8%, FPR_para=5.0%; `q_0.10` (tau=0.3201): TPR=5.0%, FPR_seen=12.5%, FPR_para=10.0%
| `libero_goal_hybrid_router_mlp_pool` | COMPLETED | 61.0% [51.2, 70.0] | 76.2% (61/80) | 0.0% (0/20) | 78.8% (63/80) | 0.4650 | 0.4050 | 0.0% | 8.8% | 5.0% |

  - Global `[0..9]` vs Pure Latent: -5.0pp (95% Boot CI [-13.0,+2.0]), McNemar p=0.3018, Holm p=0.4202
  - Global `[0..9]` vs Pure Text: +34.0pp (95% Boot CI [+21.0,+47.0]), McNemar p=3.39e-06, Holm p=1.35e-05
  - Offline quantile sensitivity: `q_0.01` (tau=0.2367): TPR=0.0%, FPR_seen=1.2%, FPR_para=0.0%; `q_0.05` (tau=0.2901): TPR=0.0%, FPR_seen=8.8%, FPR_para=5.0%; `q_0.10` (tau=0.3201): TPR=5.0%, FPR_seen=12.5%, FPR_para=10.0%

## Section 4: Pareto Frontier "Pareto 4B Early-Exit" Matrix (Track C)

| Variant | Status | Sender | Bridge | K | Layers | Payload (KiB) | Seen `[0..7]` (95% CI) | Paraphrase `[0..7]` (95% CI) | Swapped | Null | Seen vs `gen_v1` (Boot CI / McNemar / Holm) |
| --- | --- | --- | --- | ---: | --- | ---: | --- | --- | --- | --- | --- |
| 8B Cross-Attn K=32 Dual (ref) | COMPLETED | 8B | cross_attention | 32 | dual | 60.00 | 82.5% [72.7, 89.3] | 78.8% [68.6, 86.3] | 0.0% (0/80) | 2.5% (2/80) | — |
| 8B Cross-Attn K=4 Dual | COMPLETED | 8B | cross_attention | 4 | dual | 7.50 | 86.2% [77.0, 92.2] | 78.8% [68.6, 86.3] | 0.0% (0/80) | 0.0% (0/80) | +3.8pp (95% Boot CI [-3.8,+12.5]), McNemar p=0.5488, Holm p=1.0000 |
| 8B MLP-Pool K=32 Dual | COMPLETED | 8B | mlp_pool | 32 | dual | 60.00 | 85.0% [75.6, 91.2] | 83.8% [74.2, 90.2] | 0.0% (0/80) | 0.0% (0/80) | +2.5pp (95% Boot CI [-5.0,+11.2]), McNemar p=0.7539, Holm p=1.0000 |
| 8B MLP-Pool K=4 Dual | COMPLETED | 8B | mlp_pool | 4 | dual | 7.50 | 81.2% [71.3, 88.3] | 77.5% [67.2, 85.3] | 0.0% (0/80) | 1.2% (1/80) | -1.2pp (95% Boot CI [-10.0,+7.5]), McNemar p=1.0000, Holm p=1.0000 |
| 8B MLP-Pool K=4 Early-Exit (L18) | COMPLETED | 8B | mlp_pool | 4 | early_exit_L18 | 7.50 | 73.8% [63.2, 82.1] | 76.2% [65.9, 84.2] | 0.0% (0/80) | 0.0% (0/80) | -8.8pp (95% Boot CI [-18.8,+1.2]), McNemar p=0.1435, Holm p=0.8608 |
| 4B Cross-Attn K=32 Dual | COMPLETED | 4B | cross_attention | 32 | dual | 60.00 | 81.2% [71.3, 88.3] | 80.0% [70.0, 87.3] | 0.0% (0/80) | 0.0% (0/80) | -1.2pp (95% Boot CI [-8.8,+6.2]), McNemar p=1.0000, Holm p=1.0000 |
| 4B MLP-Pool K=4 Dual | COMPLETED | 4B | mlp_pool | 4 | dual | 7.50 | 73.8% [63.2, 82.1] | 73.8% [63.2, 82.1] | 0.0% (0/80) | 1.2% (1/80) | -8.8pp (95% Boot CI [-18.8,+0.0]), McNemar p=0.1185, Holm p=0.8293 |
| 4B MLP-Pool K=4 Early-Exit (L_mid) | COMPLETED | 4B | mlp_pool | 4 | early_exit_Lmid | 7.50 | 81.2% [71.3, 88.3] | 77.5% [67.2, 85.3] | 0.0% (0/80) | 1.2% (1/80) | -1.2pp (95% Boot CI [-7.5,+5.0]), McNemar p=1.0000, Holm p=1.0000 |

## Section 5: 2nd Complete Closed-Loop Suite — `LIBERO-Spatial` (Track D)

Status: Cross-Attention K=32 = `COMPLETED`, MLP-Pool K=4 = `COMPLETED`.

| Experiment | Condition | Seen `[0..7]` (95% CI) | Held-out `[8,9]` (95% CI) |
| --- | --- | --- | --- |
| `libero_spatial_gen_v1_xattn` | SmolVLA Ambiguous (no bridge) | 0.0% [0.0, 4.6] | 0.0% [0.0, 16.1] |
| `libero_spatial_gen_v1_xattn` | Learned Null (XAttn K=32) | 12.5% [6.9, 21.5] | 0.0% [0.0, 16.1] |
| `libero_spatial_gen_v1_xattn` | Swapped Latent (XAttn K=32) | 16.2% [9.8, 25.8] | 0.0% [0.0, 16.1] |
| `libero_spatial_gen_v1_xattn` | LatentBridge Correct (XAttn K=32) | 88.8% [80.0, 94.0] | 0.0% [0.0, 16.1] |
| `libero_spatial_gen_v1_xattn` | LatentBridge Paraphrase (XAttn K=32) | 85.0% [75.6, 91.2] | 0.0% [0.0, 16.1] |
| `libero_spatial_gen_v1_xattn` | Text-Comm goal_aligned (8B) | 13.8% [7.8, 23.0] | 0.0% [0.0, 16.1] |
| `libero_spatial_gen_v1_xattn` | SmolVLA Oracle Text | 86.2% [77.0, 92.2] | 80.0% [58.4, 91.9] |
| `libero_spatial_gen_v1_mlp_k4` | Learned Null (MLP-Pool K=4) | 10.0% [5.1, 18.5] | 10.0% [2.8, 30.1] |
| `libero_spatial_gen_v1_mlp_k4` | Swapped Latent (MLP-Pool K=4) | 10.0% [5.1, 18.5] | 0.0% [0.0, 16.1] |
| `libero_spatial_gen_v1_mlp_k4` | LatentBridge Correct (MLP-Pool K=4) | 82.5% [72.7, 89.3] | 0.0% [0.0, 16.1] |
| `libero_spatial_gen_v1_mlp_k4` | LatentBridge Paraphrase (MLP-Pool K=4) | 76.2% [65.9, 84.2] | 0.0% [0.0, 16.1] |

### `LIBERO-Spatial` Paired Exact McNemar, Holm–Bonferroni & Bootstrap Tests

- `xattn_correct_vs_learned_null_seen`: +76.2pp (95% Boot CI [+66.2,+85.0]), McNemar p=8.67e-19, Holm p=4.34e-18
- `xattn_correct_vs_swapped_seen`: +72.5pp (95% Boot CI [+62.5,+82.5]), McNemar p=6.94e-18, Holm p=2.78e-17
- `xattn_correct_vs_text_comm_seen`: +75.0pp (95% Boot CI [+65.0,+85.0]), McNemar p=2.73e-17, Holm p=8.20e-17
- `mlpk4_vs_xattn_seen`: -6.2pp (95% Boot CI [-15.0,+2.5]), McNemar p=0.2668, Holm p=0.3341
- `mlpk4_vs_xattn_para`: -8.8pp (95% Boot CI [-18.8,+1.2]), McNemar p=0.1671, Holm p=0.3341

## Section 6: Disentangling the 3 Ingredients of `gen_v1` (Track E)

| Variant | Status | Para Cache | `w_ortho` | `w_geom` | `w_oracle` | Seen `[0..7]` (95% CI) | Paraphrase `[0..7]` (95% CI) | Swapped | Null | Paraphrase vs Baseline (Boot CI / McNemar / Holm) |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| Baseline (Warmstart + Legacy Ortho, no para) | COMPLETED | No | 0.25 | 0.0 | 0.0 | 77.5% [67.2, 85.3] | 27.5% [18.9, 38.1] | 0.0% (0/80) | 0.0% (0/80) | — |
| Baseline Scratch (Legacy Ortho, no para) | COMPLETED | No | 0.25 | 0.0 | 0.0 | 80.0% [70.0, 87.3] | 30.0% [21.1, 40.8] | 0.0% (0/80) | 0.0% (0/80) | +2.5pp (95% Boot CI [-5.0,+10.0]), McNemar p=0.7539, Holm p=0.7539 |
| + Training Paraphrases ONLY (Legacy Ortho) | COMPLETED | Yes | 0.25 | 0.0 | 0.0 | 78.8% [68.6, 86.3] | 78.8% [68.6, 86.3] | 0.0% (0/80) | 0.0% (0/80) | +51.2pp (95% Boot CI [+40.0,+63.7]), McNemar p=5.89e-11, Holm p=2.36e-10 |
| + Paraphrases + Geometry Preserve (no Oracle) | COMPLETED | Yes | 0.0 | 0.5 | 0.0 | 75.0% [64.5, 83.2] | 70.0% [59.2, 78.9] | 0.0% (0/80) | 1.2% (1/80) | +42.5pp (95% Boot CI [+28.7,+57.5]), McNemar p=6.24e-07, Holm p=1.25e-06 |
| Full gen_v1 (+ Paraphrases + Geom + Oracle Distill) | COMPLETED | Yes | 0.0 | 0.5 | 1.0 | 82.5% [72.7, 89.3] | 78.8% [68.6, 86.3] | 0.0% (0/80) | 2.5% (2/80) | +51.2pp (95% Boot CI [+38.8,+63.7]), McNemar p=2.46e-10, Holm p=7.39e-10 |
