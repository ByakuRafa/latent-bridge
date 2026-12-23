# P0 Closure Sprint Consolidated Statistical Report

Generated (UTC): `2026-12-19T04:53:47.954792+00:00`

> Statistical protocol: **95% Wilson CIs**, **Paired Bootstrap 95% CIs** (`B=10000`, `seed=20261216`), **Exact Two-Sided McNemar** (scientific notation when `< 1e-4`, never `p=0`), **Holm–Bonferroni** family adjustment, and **Tango (1998)** paired non-inferiority (`margin = -10pp`).

## Section 1: Corrected Legacy Paraphrase & Track E Ablation (LIBERO-Goal)

| Variant | Status | Calibrated `[0..7]` | Fixed Paraphrase `[0..7]` | vs. Baseline (fixed para) | vs. Full `gen_v1` (para) |
| :--- | :--- | ---: | ---: | :--- | :--- |
| Baseline 10seeds (fixed para) | `COMPLETED` | 77.5% (62/80) [67.2, 85.3] | 61.3% (49/80) [50.3, 71.2] | — | -17.5pp (Boot 95% [-28.7,-6.2]), McNemar p=0.0094, Holm p=0.0374 |
| Baseline Scratch (fixed para) | `COMPLETED` | 80.0% (64/80) [70.0, 87.3] | 72.5% (58/80) [61.9, 81.1] | +11.2pp (Boot 95% [+0.0,+22.5]), McNemar p=0.0931, Holm p=0.1863 | -6.2pp (Boot 95% [-17.5,+5.0]), McNemar p=0.3833, Holm p=0.7666 |
| Para-only (ortho) | `COMPLETED` | 78.8% (63/80) [68.6, 86.3] | 78.8% (63/80) [68.6, 86.3] | +17.5pp (Boot 95% [+7.5,+27.5]), McNemar p=0.0026, Holm p=0.0103 | +0.0pp (Boot 95% [-10.0,+10.0]), McNemar p=1.0000, Holm p=1.0000 |
| Para+Geom (no Oracle) | `COMPLETED` | 75.0% (60/80) [64.5, 83.2] | 70.0% (56/80) [59.2, 78.9] | +8.8pp (Boot 95% [-3.8,+21.2]), McNemar p=0.2478, Holm p=0.2478 | -8.8pp (Boot 95% [-18.8,+0.0]), McNemar p=0.1185, Holm p=0.3554 |
| Full gen_v1 | `COMPLETED` | 82.5% (66/80) [72.7, 89.3] | 78.8% (63/80) [68.6, 86.3] | +17.5pp (Boot 95% [+6.2,+28.7]), McNemar p=0.0094, Holm p=0.0281 | — |

## Section 2: 3-Bit Discrete 8-Class Linear Router vs. `LatentBridge` vs. Oracle

| Suite | Status | Method | Calibrated `[0..7]` | Paraphrase `[0..7]` | Uncalibrated `[8, 9]` | Router Acc (Canon / Para / Offline Val) | Slow + Router (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| LIBERO-Goal (Qwen3-VL-8B) | `COMPLETED` | **Discrete Router (3-bit)** | 87.5% (70/80) [78.5, 93.1] | 87.5% (70/80) [78.5, 93.1] | 0.0% (0/20) [0.0, 16.1] | 100.0% / 100.0% / 100.0% | 43.138 + 0.401 = 43.539 |
| LIBERO-Goal (Qwen3-VL-8B) | `REF` | `LatentBridge` (`gen_v1`) | 82.5% (66/80) [72.7, 89.3] | 78.8% (63/80) [68.6, 86.3] | 0.0% (0/20) [0.0, 16.1] | — | — |
| LIBERO-Goal (Qwen3-VL-8B) | `REF` | `SmolVLA` Oracle Text | 90.0% (72/80) [81.5, 94.8] | — | 90.0% (18/20) [69.9, 97.2] | — | — |
| LIBERO-Spatial (Qwen3-VL-8B) | `COMPLETED` | **Discrete Router (3-bit)** | 90.0% (72/80) [81.5, 94.8] | 88.8% (71/80) [80.0, 94.0] | 0.0% (0/20) [0.0, 16.1] | 100.0% / 100.0% / 100.0% | 43.341 + 0.414 = 43.755 |
| LIBERO-Spatial (Qwen3-VL-8B) | `REF` | `LatentBridge` (`gen_v1`) | 88.8% (71/80) [80.0, 94.0] | 85.0% (68/80) [75.6, 91.2] | 0.0% (0/20) [0.0, 16.1] | — | — |
| LIBERO-Spatial (Qwen3-VL-8B) | `REF` | `SmolVLA` Oracle Text | 86.2% (69/80) [77.0, 92.2] | — | 80.0% (16/20) [58.4, 91.9] | — | — |

### Section 2 Paired Tests & Tango Non-Inferiority (Discrete Router − Reference)

| Suite | Comparison | Paired McNemar & Bootstrap 95% CI | Tango Paired Non-Inferiority |
| :--- | :--- | :--- | :--- |
| LIBERO-Goal (Qwen3-VL-8B) | Router vs. LatentBridge (Calibrated `[0..7]`) | +5.0pp (Boot 95% [-1.2,+12.5]), McNemar p=0.2891, Holm p=0.8672 | Tango 95% [-2.4,+13.4]pp; NI(-10pp) p=0.0005 (NI) |
| LIBERO-Goal (Qwen3-VL-8B) | Router vs. LatentBridge (Paraphrase `[0..7]`) | +8.8pp (Boot 95% [+1.2,+17.5]), McNemar p=0.0654, Holm p=0.2617 | Tango 95% [+0.7,+18.0]pp; NI(-10pp) p=9.20e-05 (NI) |
| LIBERO-Goal (Qwen3-VL-8B) | Router vs. Oracle Text (Calibrated `[0..7]`) | -2.5pp (Boot 95% [-8.8,+3.8]), McNemar p=0.6875, Holm p=1.0000 | Tango 95% [-10.1,+4.5]pp; NI(-10pp) p=0.0262 (NI) |
| LIBERO-Spatial (Qwen3-VL-8B) | Router vs. LatentBridge (Calibrated `[0..7]`) | +1.2pp (Boot 95% [-6.2,+8.8]), McNemar p=1.0000, Holm p=1.0000 | Tango 95% [-7.0,+9.7]pp; NI(-10pp) p=0.0060 (NI) |
| LIBERO-Spatial (Qwen3-VL-8B) | Router vs. LatentBridge (Paraphrase `[0..7]`) | +3.8pp (Boot 95% [-5.0,+12.5]), McNemar p=0.5811, Holm p=1.0000 | Tango 95% [-5.6,+13.5]pp; NI(-10pp) p=0.0033 (NI) |
| LIBERO-Spatial (Qwen3-VL-8B) | Router vs. Oracle Text (Calibrated `[0..7]`) | +3.8pp (Boot 95% [-3.8,+11.2]), McNemar p=0.5078, Holm p=1.0000 | Tango 95% [-4.2,+12.4]pp; NI(-10pp) p=0.0014 (NI) |

## Section 3: Fair `domain_fewshot` Text vs. Zero-Shot `goal_aligned` Text vs. `LatentBridge`

| Setting | Status | Method | Calibrated `[0..7]` | Paraphrase `[0..7]` | Uncalibrated `[8, 9]` | Unique Strings (Top %) | Latency ms (Mean/P50/P95/P99) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| LIBERO-Goal (Qwen3-VL-8B) | `COMPLETED` | **`domain_fewshot` Text** | 87.5% (70/80) [78.5, 93.1] | 88.8% (71/80) [80.0, 94.0] | 90.0% (18/20) [69.9, 97.2] | 10 (10%) | 154.6 / 147.1 / 172.9 / 173.2 |
| LIBERO-Goal (Qwen3-VL-8B) | `REF` | Zero-shot `goal_aligned` Text | 22.5% (18/80) [14.7, 32.8] | — | 45.0% (9/20) [25.8, 65.8] | 17 (10%) | — |
| LIBERO-Goal (Qwen3-VL-8B) | `REF` | `LatentBridge` (`gen_v1`) | 82.5% (66/80) [72.7, 89.3] | 78.8% (63/80) [68.6, 86.3] | 0.0% (0/20) [0.0, 16.1] | — | — |
| LIBERO-Goal (Qwen3-VL-4B) | `COMPLETED` | **`domain_fewshot` Text** | 88.8% (71/80) [80.0, 94.0] | 87.5% (70/80) [78.5, 93.1] | 90.0% (18/20) [69.9, 97.2] | 10 (10%) | 101.0 / 95.3 / 112.7 / 114.7 |
| LIBERO-Goal (Qwen3-VL-4B) | `REF` | Zero-shot `goal_aligned` Text | 1.2% (1/80) [0.2, 6.8] | — | 45.0% (9/20) [25.8, 65.8] | 23 (10%) | — |
| LIBERO-Goal (Qwen3-VL-4B) | `REF` | `LatentBridge` (`gen_v1`) | 81.2% (65/80) [71.3, 88.3] | 80.0% (64/80) [70.0, 87.3] | 0.0% (0/20) [0.0, 16.1] | — | — |
| LIBERO-Spatial (Qwen3-VL-8B) | `COMPLETED` | **`domain_fewshot` Text** | 88.8% (71/80) [80.0, 94.0] | 71.2% (57/80) [60.5, 80.0] | 85.0% (17/20) [64.0, 94.8] | 10 (10%) | 260.0 / 260.0 / 299.9 / 300.5 |
| LIBERO-Spatial (Qwen3-VL-8B) | `REF` | Zero-shot `goal_aligned` Text | 13.8% (11/80) [7.8, 23.0] | — | 0.0% (0/20) [0.0, 16.1] | 13 (36%) | — |
| LIBERO-Spatial (Qwen3-VL-8B) | `REF` | `LatentBridge` (`gen_v1`) | 88.8% (71/80) [80.0, 94.0] | 85.0% (68/80) [75.6, 91.2] | 0.0% (0/20) [0.0, 16.1] | — | — |

### Section 3 Paired Tests (`domain_fewshot` − Reference)

| Setting | Comparison | Paired McNemar, Bootstrap 95% CI & Holm |
| :--- | :--- | :--- |
| LIBERO-Goal (Qwen3-VL-8B) | `domain_fewshot` vs. Zero-Shot Text (`[0..7]`) | +65.0pp (Boot 95% [+53.8,+76.2]), McNemar p=4.43e-14, Holm p=4.43e-14 |
| LIBERO-Goal (Qwen3-VL-8B) | `domain_fewshot` vs. `LatentBridge` (`[0..7]`) | +5.0pp (Boot 95% [-2.5,+12.5]), McNemar p=0.3437, Holm p=0.6875 |
| LIBERO-Goal (Qwen3-VL-8B) | `domain_fewshot` vs. `LatentBridge` (Paraphrase `[0..7]`) | +10.0pp (Boot 95% [+2.5,+17.5]), McNemar p=0.0215, Holm p=0.1289 |
| LIBERO-Goal (Qwen3-VL-4B) | `domain_fewshot` vs. Zero-Shot Text (`[0..7]`) | +87.5pp (Boot 95% [+80.0,+93.8]), McNemar p=1.69e-21, Holm p=5.08e-21 |
| LIBERO-Goal (Qwen3-VL-4B) | `domain_fewshot` vs. `LatentBridge` (`[0..7]`) | +7.5pp (Boot 95% [+1.2,+15.0]), McNemar p=0.0703, Holm p=0.3516 |
| LIBERO-Goal (Qwen3-VL-4B) | `domain_fewshot` vs. `LatentBridge` (Paraphrase `[0..7]`) | +7.5pp (Boot 95% [-1.2,+16.2]), McNemar p=0.1460, Holm p=0.4380 |
| LIBERO-Spatial (Qwen3-VL-8B) | `domain_fewshot` vs. Zero-Shot Text (`[0..7]`) | +75.0pp (Boot 95% [+63.7,+85.0]), McNemar p=2.73e-17, Holm p=5.46e-17 |
| LIBERO-Spatial (Qwen3-VL-8B) | `domain_fewshot` vs. `LatentBridge` (`[0..7]`) | +0.0pp (Boot 95% [-8.8,+8.8]), McNemar p=1.0000, Holm p=1.0000 |
| LIBERO-Spatial (Qwen3-VL-8B) | `domain_fewshot` vs. `LatentBridge` (Paraphrase `[0..7]`) | -13.8pp (Boot 95% [-26.2,+0.0]), McNemar p=0.0708, Holm p=0.3516 |

## Section 4: Pre-Truncated 18-Layer Early-Exit VRAM Audit (`COMPLETED`)

| Model | Mode | Peak Allocated (GiB) | Peak Reserved (GiB) | Host VmHWM (MiB) | Slow Prefill Mean / P95 (ms) | Parity `max_abs_diff` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL-4B + SmolVLA | Post-load pruned L18 (baseline) | 5.848 | 9.178 | 10160.43 | 13.46 / 13.58 | ref |
| Qwen3-VL-4B + SmolVLA | **Pre-truncated L18** | **5.847** | **5.881** | 6692.39 | 13.91 / 15.12 | 0.00e+00 (PASS) |
| Qwen3-VL-8B + SmolVLA | Post-load pruned L18 (baseline) | 9.692 | 17.25 | 18371.66 | 21.46 / 22.92 | ref |
| Qwen3-VL-8B + SmolVLA | **Pre-truncated L18** | **10.718** | **10.775** | 11739.33 | 21.49 / 21.92 | 0.00e+00 (PASS) |
