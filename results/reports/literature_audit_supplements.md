# Literature Audit Supplements (Offline, CPU-Only)

Generated (UTC): `2026-12-16T21:49:40.155686+00:00` | Elapsed: `55.08s` | Device: `cpu`

---

## 1. Swapped Control Behavioral Override Rate

| Run | Suite | Target Success (Seen / Held) | Probe Cov. | `swapped_bddl` T/F/None | Interacted Override (`sw in {0,5,7}`) | Strict Physical Override (`sw in {0,5,7}`) | Extended Override (`sw in {0,1,3,5,7}`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `libero_goal_10tasks_10seeds` | `libero_goal` | 0/80 (0.0%) / 0/20 | 100% (100/100) | 0/100/0 | 30/30 (100.0%) | 30/30 (100.0%) | 50/50 (100.0%) |
| `libero_goal_gen_v1` | `libero_goal` | 0/80 (0.0%) / 0/20 | 100% (100/100) | 0/100/0 | 30/30 (100.0%) | 30/30 (100.0%) | 49/50 (98.0%) |
| `libero_goal_gen_v1_mlp_pool` | `libero_goal` | 0/80 (0.0%) / 0/20 | 100% (100/100) | 0/100/0 | 30/30 (100.0%) | 30/30 (100.0%) | 50/50 (100.0%) |
| `libero_goal_gen_v1_k4` | `libero_goal` | 0/80 (0.0%) / 0/20 | 100% (100/100) | 0/100/0 | 30/30 (100.0%) | 30/30 (100.0%) | 48/50 (96.0%) |
| `libero_goal_gen_v1_qwen4b` | `libero_goal` | 0/80 (0.0%) / 0/20 | 100% (100/100) | 0/100/0 | 30/30 (100.0%) | 30/30 (100.0%) | 50/50 (100.0%) |
| `libero_goal_pareto_4b_mlp_k4_earlyexit` | `libero_goal` | 0/80 (0.0%) / 0/20 | 100% (100/100) | 0/100/0 | 30/30 (100.0%) | 30/30 (100.0%) | 50/50 (100.0%) |
| `libero_spatial_gen_v1_xattn` | `libero_spatial` | 13/80 (16.2%) / 0/20 | 100% (100/100) | 0/100/0 | n/a (0/100) | n/a | n/a |
| `libero_spatial_gen_v1_mlp_k4` | `libero_spatial` | 8/80 (10.0%) / 0/20 | 100% (100/100) | 0/100/0 | n/a (0/100) | n/a | n/a |

**Notes:** On all 6 LIBERO-Goal runs, `interacted_with_swapped_target` is evaluated on the 30 episodes targeting `{0, 5, 7}` (`task9->0` cabinet middle drawer, `task4->5` plate push, `task6->7` stove turn-on) and triggers **30/30 (100.0%)** using strict physical displacement/joint deltas (vs. **0/30** under `learned_null`). On `task2->3` (top drawer) and `task0->1` (bowl to stove), Goal runs also show physical override (vs. `0/50` `learned_null`). On LIBERO-Spatial, Goal-specific cabinet/plate/stove BDDL predicates do not apply (`interacted_with_swapped_target` = `None` for 100/100); Spatial swapped successes (`13/80` XAttn, `8/80` MLP-K4) concentrate on visual-prior Tasks 0 and 3 (matching `learned_null` at `10/80` and `8/80`).

## 2. Post-Token-0 Residual Sink & PC1 Variance Audit

| Sender Model | Layer | Samples / Tokens | Norm Med | Norm P95 | Norm P99 | Norm Max | `Max/Med` | Idx0 Med (`>5x`) | Centered PC1 | Centered Top-3 | Uncentered PC1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-VL-8B-Instruct` | `L18` | 200 / 34,475 | 81.90 | 100.53 | 126.50 | 146.60 | 1.79x | 99.1 (0 tok) | 11.00% | 21.97% | 52.95% |
| `Qwen3-VL-8B-Instruct` | `L36` | 200 / 34,475 | 160.92 | 238.31 | 245.33 | 253.21 | 1.57x | 140.0 (0 tok) | 47.23% | 55.29% | 52.94% |
| `Qwen3-VL-4B-Instruct` | `L18` | 200 / 34,475 | 49.92 | 63.63 | 99.81 | 13269.01 | 265.82x | 13269.0 (235 tok) | 99.71% | 99.89% | 99.60% |
| `Qwen3-VL-4B-Instruct` | `L36` | 200 / 34,475 | 162.72 | 193.06 | 197.96 | 206.24 | 1.27x | 40.4 (0 tok) | 26.78% | 40.74% | 38.66% |

## 3. Effective Rank of Latent Vectors `Z` & Track E Geometry Shift

Evaluated on `100` balanced seen-val samples (8B) and `100` seen-val samples (4B).

| Bridge Variant | Type | K | Layer Mode | Within-Packet eRank (`mean ± std`) | Util (`eRank/K`) | Across-Task eRank (Centroids / Sample-C) | Inter-Task Cos (Sample / Centroid) | Intra-Task Cos |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| gen_v1 XAttn K=32 (Full) | `cross_attention` | 32 | `dual` | 16.12 ± 0.81 | 50.4% | 3.51 / 24.25 | +0.9556 / +0.9591 | +0.9959 |
| gen_v1 XAttn K=8 | `cross_attention` | 8 | `dual` | 6.81 ± 0.11 | 85.1% | 3.33 / 43.01 | +0.9618 / +0.9685 | +0.9924 |
| gen_v1 XAttn K=4 | `cross_attention` | 4 | `dual` | 3.74 ± 0.05 | 93.5% | 3.49 / 49.96 | +0.9539 / +0.9642 | +0.9884 |
| gen_v1 XAttn K=2 | `cross_attention` | 2 | `dual` | 1.98 ± 0.01 | 99.2% | 3.94 / 43.84 | +0.9328 / +0.9457 | +0.9850 |
| gen_v1 XAttn K=1 | `cross_attention` | 1 | `dual` | 1.00 ± 0.00 | 100.0% | 4.84 / 38.37 | +0.8668 / +0.8908 | +0.9706 |
| gen_v1 MLP-Pool K=32 | `mlp_pool` | 32 | `dual` | 31.64 ± 0.02 | 98.9% | 2.11 / 76.99 | +0.9868 / +0.9942 | +0.9919 |
| Pareto 8B MLP-Pool K=4 Dual | `mlp_pool` | 4 | `dual` | 3.98 ± 0.01 | 99.5% | 3.17 / 60.15 | +0.9621 / +0.9737 | +0.9871 |
| Pareto 8B MLP-Pool K=4 Early-Exit (L18) | `mlp_pool` | 4 | `layer0_only` | 3.98 ± 0.01 | 99.5% | 3.20 / 55.47 | +0.9618 / +0.9730 | +0.9876 |
| gen_v1 4B XAttn K=32 | `cross_attention` | 32 | `dual` | 19.83 ± 0.48 | 62.0% | 3.49 / 31.97 | +0.9572 / +0.9619 | +0.9947 |
| Pareto 4B MLP-Pool K=4 Dual | `mlp_pool` | 4 | `dual` | 3.98 ± 0.00 | 99.6% | 3.27 / 58.55 | +0.9585 / +0.9703 | +0.9868 |
| Pareto 4B MLP-Pool K=4 Early-Exit (L18) | `mlp_pool` | 4 | `layer0_only` | 3.99 ± 0.00 | 99.8% | 3.59 / 44.45 | +0.9483 / +0.9602 | +0.9866 |
| Track E: Baseline Warmstart (w_ortho=0.25) | `cross_attention` | 32 | `dual` | 9.30 ± 0.84 | 29.1% | 6.85 / 9.50 | -0.0787 / -0.0803 | +0.9816 |
| Track E: Baseline Scratch (w_ortho=0.25) | `cross_attention` | 32 | `dual` | 9.17 ± 1.28 | 28.7% | 7.35 / 11.46 | -0.0881 / -0.0912 | +0.9659 |
| Track E: Para-only (w_ortho=0.25) | `cross_attention` | 32 | `dual` | 12.49 ± 1.37 | 39.0% | 7.26 / 12.27 | -0.1037 / -0.1066 | +0.9738 |
| Track E: Para+Geom (no Oracle, w_geom=0.5) | `cross_attention` | 32 | `dual` | 18.06 ± 0.53 | 56.4% | 3.31 / 31.94 | +0.9640 / +0.9676 | +0.9958 |

## 4. Task-Stratified & Task-Cluster Bootstrap 95% CIs (`B=10,000`, `seed=20261216`)

| Comparison | Delta (pp) | McNemar `p` | Episode-Level 95% CI | Task-Stratified 95% CI | Task-Cluster 95% CI | Two-Stage Cluster 95% CI | Conclusion Match (Strat / Clust) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| gen_v1 vs Baseline (Paraphrase) | +51.2 | 2.46e-10 | [+38.8, +63.7] | [+43.8, +58.8] | [+20.0, +80.0] | [+18.8, +81.2] | YES / YES |
| gen_v1 vs Baseline (Seen) | +5.0 | 0.4240 | [-3.8, +13.8] | [-3.8, +12.5] | [-6.2, +20.0] | [-8.8, +22.5] | YES / YES |
| Track E: Para-only (ortho) vs Baseline (Paraphrase) | +51.2 | 5.89e-11 | [+38.8, +62.5] | [+45.0, +57.5] | [+20.0, +82.5] | [+18.8, +82.5] | YES / YES |
| Track E: Para-only (ortho) vs Baseline (Seen) | +1.2 | 1.0000 | [-6.3, +10.0] | [-6.2, +10.0] | [-2.5, +5.0] | [-7.5, +11.2] | YES / YES |
| Track E: Full gen_v1 vs Para+Geom no-Oracle (Paraphrase) | +8.8 | 0.1185 | [+0.0, +18.8] | [+0.0, +17.5] | [-2.5, +21.2] | [-5.0, +23.8] | YES / YES |
| Track E: Full gen_v1 vs Para+Geom no-Oracle (Seen) | +7.5 | 0.1460 | [-1.2, +16.2] | [-0.0, +16.2] | [+0.0, +15.0] | [-2.5, +18.8] | YES / YES |
| K=8 vs K=32 (Seen) | +0.0 | 1.0000 | [-6.2, +7.5] | [-6.2, +6.2] | [-7.5, +7.5] | [-10.0, +10.0] | YES / YES |
| K=4 vs K=32 (Seen) | +3.8 | 0.5488 | [-3.8, +11.2] | [-3.8, +11.2] | [-2.5, +10.0] | [-6.2, +13.8] | YES / YES |
| K=4 vs K=32 (Paraphrase) | +0.0 | 1.0000 | [-10.0, +10.0] | [-10.0, +10.0] | [-6.2, +7.5] | [-12.5, +12.5] | YES / YES |
| K=2 vs K=32 (Seen) | -11.2 | 0.0225 | [-20.0, -2.5] | [-18.8, -3.8] | [-21.2, -3.8] | [-23.8, +0.0] | YES / YES |
| K=2 vs K=32 (Paraphrase) | -10.0 | 0.0768 | [-20.0, +0.0] | [-18.8, -1.2] | [-18.8, +0.0] | [-23.8, +3.8] | FLIP / YES |
| K=1 vs K=32 (Seen) | -16.2 | 0.0044 | [-26.2, -6.2] | [-23.8, -8.8] | [-38.8, +0.0] | [-38.8, +2.5] | YES / FLIP |
| K=1 vs K=32 (Paraphrase) | -18.8 | 0.0015 | [-30.0, -8.8] | [-27.5, -10.0] | [-35.0, -6.2] | [-37.5, -2.5] | YES / YES |
| 4B MLP-Pool K=4 Early-Exit vs 8B XAttn K=32 Dual (Seen) | -1.2 | 1.0000 | [-7.5, +5.0] | [-6.2, +5.0] | [-13.8, +6.3] | [-15.0, +8.8] | YES / YES |
| 4B MLP-Pool K=4 Early-Exit vs 8B XAttn K=32 Dual (Paraphrase) | -1.2 | 1.0000 | [-10.0, +8.8] | [-10.0, +7.5] | [-7.5, +6.2] | [-12.5, +11.2] | YES / YES |
| Spatial: XAttn K=32 vs Text-Comm (Seen) | +75.0 | 2.73e-17 | [+65.0, +85.0] | [+66.2, +83.8] | [+58.8, +88.8] | [+55.0, +91.2] | YES / YES |
| Spatial: XAttn K=32 vs Learned Null (Seen) | +76.2 | 8.67e-19 | [+66.2, +85.0] | [+68.8, +83.8] | [+55.0, +90.0] | [+53.8, +92.5] | YES / YES |
| Spatial: XAttn K=32 vs Swapped (Seen) | +72.5 | 6.94e-18 | [+62.5, +81.2] | [+65.0, +80.0] | [+48.8, +88.8] | [+47.5, +91.2] | YES / YES |
| Spatial: MLP-Pool K=4 vs XAttn K=32 (Seen) | -6.2 | 0.2668 | [-15.0, +2.5] | [-15.0, +1.2] | [-15.0, +2.5] | [-18.8, +5.0] | YES / YES |
| Spatial: MLP-Pool K=4 vs XAttn K=32 (Paraphrase) | -8.8 | 0.1671 | [-18.8, +1.2] | [-18.8, +1.2] | [-20.0, +5.0] | [-23.8, +7.5] | YES / YES |

- **Task-stratified vs Episode-level significance flips:** `1` / `20` (['K=2 vs K=32 (Paraphrase)'])
- **Task-cluster vs Episode-level significance flips:** `1` / `20` (['K=1 vs K=32 (Seen)'])
