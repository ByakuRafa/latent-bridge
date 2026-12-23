# FACTS AND SPECS — Fonte Única Verificada (LatentBridge / LIBERO)

- **Gerado em (UTC):** `2026-12-18T21:12:33.029377+00:00`
- **Script auditor:** `scripts/audit_paper_facts.py` (CPU-only, somente leitura sobre `src/`, `configs/`, `checkpoints/`, `cache/`, `outputs/`)
- **Repositório (branch local):** `ff6542b` | **Artefatos RTX 5090 (manifesto):** commit `f4b6d99` (GPU `NVIDIA GeForce RTX 5090`)

> **Nota de proveniência de código (transparência de auditoria):** A branch local `new-core` contém integralmente `src/latent_a2a/` da base Sprint-3 (`LatentBridge` Cross-Attention, `SmolVLALatentWrapper` com `dual_pass`/`fused_single_pass`, `Qwen3VLSender`, `flow_calibration.py` com `L_FM`/`L_sep_margin`/`L_sep_floor`/`L_ortho`/`L_l16_anchor`, `libero.py` com sondas `robosuite`), bem como **todos** os checkpoints (`checkpoints/`), caches (`cache/`), resultados brutos (`outputs/*/results/closed_loop_results.json`), manifestos e logs da campanha RTX 5090. As extensões executadas no host RTX 5090 (`MLPPoolBridge`, `L_geom`, `L_oracle`, `text_comm` estilo `goal_aligned` e YAMLs `gen_v1`) são verificadas diretamente via `state_dict` (`strict=True` em `scripts/run_literature_audit_supplements.py`), manifestos de treino/avaliação, shards do cache e JSONs brutos; onde a linha de código Python exata dessas extensões não está mesclada em `src/`, a proveniência é indicada explicitamente abaixo.

## 1. Arquitetura, Injeção no SmolVLA e Valores Calibrados de $\alpha$

- **Receptor (VLA congelado):** `lerobot/smolvla_libero` (`HuggingFaceTB/SmolVLM2-500M-Video-Instruct (reduced to 16 VLM layers, d_vlm=960)`; `chunk_size=50`, `n_action_steps=10`, `action_dim=7`, `state_dim=8`, `0` parâmetros treináveis validado por `assert_receiver_frozen`).
- **Escala dos latentes na entrada do VLM:** `scale_latents_by_sqrt_d = True` ($Z \leftarrow Z \cdot \sqrt{960} \approx 30{,}98 \cdot Z$), com `position_ids` imediatamente após os tokens VL válidos (`smolvla_wrapper.py` L471–476).
- **Pontos exatos de injeção no SmolVLA:**
  1. **Camadas VLM (todas as 16 camadas, `smolvla_wrapper.py` L494–559):** All 16 VLM layers: VL tokens attend strictly to VL (unmodified); latent tokens Z attend to [k_vl, k_z] and cache z_kv_per_layer[layer_idx]; proprioceptive state tokens blend (1 - alpha) * att_st_nat + alpha * att_st_with_z (smolvla_wrapper.py L494-559).
  2. **Camadas de atenção cruzada do Action Expert (`_scoped_gated_expert_cross_attn`, `smolvla_wrapper.py` L572–722):** Every Action Expert cross-attention layer hooked via _scoped_gated_expert_cross_attn (smolvla_wrapper.py L572-722): default gating_mode='dual_pass' computes native orig_fn and _compute_expert_with_z_attn over [key_nat, k_z] and blends (1 - alpha) * att_expert_nat + alpha * att_expert_with_z; experimental 'fused_single_pass' skips orig_fn when alpha > 0 and inputs_embeds[0] is None.
- **Divergência `dual_pass` vs `fused_single_pass`:** em `alpha = 0,35` (benchmark dedicado em `docs/TECHNICAL_CHECKPOINT.md`), `max_abs_diff = 1,2025` na saída final de velocidade (`dual_pass = 95,86 ± 0,51 ms` vs `fused_single_pass = 77,40 ± 0,73 ms`). A equação de acoplamento de partição em camada única ilustra o desalinhamento local de atenção cuja composição não linear ao longo das camadas produz essa discrepância na velocidade final.

### 1.1 Especificação Completa das Pontes (`XAttn` vs `MLP-Pool`)

- **Cross-Attention (`LatentBridge`, `src/latent_a2a/bridges/hierarchical.py`):**
  - Mistura de camadas: $w = \mathrm{softmax}(\text{layer\_logits}) \in \Delta^{L-1}$ (ou camada única em `layer0_only`/`layer1_only`); entrada `[B, L, S, d_in]` $\to$ `LayerNorm(d_in)` $\to$ `Linear(d_in, 1024)` (`d_bottleneck=1024`).
  - $K$ *queries* aprendíveis `[1, K, 1024]` (`N(0, 0.02)`), `LayerNorm(1024)` em Q e KV, `MultiheadAttention(embed_dim=1024, num_heads=8, dropout=0.1)` com `key_padding_mask`, conexão residual.
  - Bloco FFN pré-norma: `LayerNorm(1024)` $\to$ `Linear(1024, 2048)` $\to$ `GELU` $\to$ `Dropout(0.1)` $\to$ `Linear(2048, 1024)` + residual.
  - Projeção de saída: `LayerNorm(1024)` $\to$ `Linear(1024, 960)` $\to$ normalização $L_2$ por token (`eps=1e-6`) $\times \gamma$ escalar aprendível (`init=1.0`).
  - Parâmetros exatos (verificados via `state_dict`): `13.624.259` (8B `K=32`), `13.595.587` (8B `K=4`), `12.048.323` (4B `K=32`).
- **MLP-Pool (`MLPPoolBridge`, verificado com `strict=True` em `scripts/run_literature_audit_supplements.py` L120–173 e `state_dict` dos checkpoints):**
  - Mesma mistura de camadas + `LayerNorm(d_in)` $\to$ `Linear(d_in, 1024)`.
  - *Pooling* mascarado sobre tokens válidos: concatenação `[mean_pool(h), max_pool(h)]` de dimensão `2 * d_bottleneck = 2048`.
  - `pool_mlp`: `LayerNorm(2048)` $\to$ `Linear(2048, 2048)` $\to$ `GELU` $\to$ `Dropout(0.1)` $\to$ `Linear(2048, K * 960)` $\to$ reshape `[B, K, 960]` $\to$ normalização $L_2$ por token (`eps=1e-6`) $\times \gamma$.
  - Parâmetros exatos (verificados via `state_dict`): `71.349.251` (8B `K=32`), `16.272.131` (8B `K=4`), `14.696.195` (4B `K=4`).

### 1.2 Tabela Verificada de Checkpoints, $\alpha$ Calibrado, $\gamma$ e Pesos de Camada

| Checkpoint | Tipo | Emissor | $d_{\text{in}}$ | $K$ | Camadas | Parâm. | $\alpha$ calibrado | $\gamma$ | Pesos camada (softmax) | Melhor época / passo |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| `libero_goal_10tasks` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 32 | `dual` | 13,624,259 | `0.5088` | `3.6428` | `[0.5279, 0.4721]` | ep 36 / step 1620 |
| `libero_goal_10tasks_k32_scratch` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 32 | `dual` | 13,624,259 | `0.5571` | `1.0431` | `[0.5054, 0.4946]` | ep 40 / step 1800 |
| `libero_goal_gen_v1` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 32 | `dual` | 13,624,259 | `0.6126` | `1.0767` | `[0.5132, 0.4868]` | ep 40 / step 5400 |
| `libero_goal_gen_v1_k8` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 8 | `dual` | 13,599,683 | `0.6593` | `1.0966` | `[0.5117, 0.4883]` | ep 38 / step 5130 |
| `libero_goal_gen_v1_k4` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 4 | `dual` | 13,595,587 | `0.6878` | `1.1082` | `[0.5099, 0.4901]` | ep 38 / step 5130 |
| `libero_goal_gen_v1_k2` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 2 | `dual` | 13,593,539 | `0.7370` | `1.1301` | `[0.5117, 0.4883]` | ep 32 / step 4320 |
| `libero_goal_gen_v1_k1` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 1 | `dual` | 13,592,515 | `0.7939` | `1.1482` | `[0.5138, 0.4862]` | ep 36 / step 4860 |
| `libero_goal_gen_v1_mlp_pool` | `mlp_pool` | `Qwen3-VL-8B-Instruct` | 4096 | 32 | `dual` | 71,349,251 | `0.5087` | `1.0506` | `[0.5013, 0.4987]` | ep 40 / step 5400 |
| `libero_goal_gen_v1_layer18_only` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 32 | `layer0_only` | 13,624,259 | `0.5918` | `1.0872` | `[0.5, 0.5]` | ep 40 / step 5400 |
| `libero_goal_gen_v1_layer36_only` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 32 | `layer1_only` | 13,624,259 | `0.5861` | `1.0653` | `[0.5, 0.5]` | ep 38 / step 5130 |
| `libero_goal_gen_v1_qwen4b` | `cross_attention` | `Qwen3-VL-4B-Instruct` | 2560 | 32 | `dual` | 12,048,323 | `0.5716` | `1.0905` | `[0.5063, 0.4937]` | ep 36 / step 4860 |
| `libero_goal_pareto_8b_mlp_k4` | `mlp_pool` | `Qwen3-VL-8B-Instruct` | 4096 | 4 | `dual` | 16,272,131 | `0.6588` | `1.0888` | `[0.5004, 0.4996]` | ep 38 / step 5130 |
| `libero_goal_pareto_8b_mlp_k4_earlyexit` | `mlp_pool` | `Qwen3-VL-8B-Instruct` | 4096 | 4 | `layer0_only` | 16,272,131 | `0.6799` | `1.0902` | `[0.5, 0.5]` | ep 40 / step 5400 |
| `libero_goal_pareto_4b_mlp_k4` | `mlp_pool` | `Qwen3-VL-4B-Instruct` | 2560 | 4 | `dual` | 14,696,195 | `0.6744` | `1.0950` | `[0.4878, 0.5122]` | ep 36 / step 4860 |
| `libero_goal_pareto_4b_mlp_k4_earlyexit` | `mlp_pool` | `Qwen3-VL-4B-Instruct` | 2560 | 4 | `layer0_only` | 14,696,195 | `0.6705` | `1.1131` | `[0.5, 0.5]` | ep 40 / step 5400 |
| `libero_goal_ablation_para_only_ortho` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 32 | `dual` | 13,624,259 | `0.6653` | `1.1183` | `[0.5156, 0.4844]` | ep 40 / step 5400 |
| `libero_goal_ablation_para_geom_no_oracle` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 32 | `dual` | 13,624,259 | `0.5794` | `1.0760` | `[0.51, 0.49]` | ep 40 / step 5400 |
| `libero_spatial_gen_v1_xattn` | `cross_attention` | `Qwen3-VL-8B-Instruct` | 4096 | 32 | `dual` | 13,624,259 | `0.6613` | `1.0836` | `[0.5016, 0.4984]` | ep 38 / step 5130 |
| `libero_spatial_gen_v1_mlp_k4` | `mlp_pool` | `Qwen3-VL-8B-Instruct` | 4096 | 4 | `dual` | 16,272,131 | `0.7039` | `1.1017` | `[0.4905, 0.5095]` | ep 40 / step 5400 |

## 2. Backbones Emissores (`Qwen3-VL-8B` vs `4B`) e Protocolo `text_comm`

- **Profundidade e dimensões exatas (verificadas em `cache/*/sender_cache/manifest.json` e `cuda_profiling_summary.json`):**
  - `Qwen/Qwen3-VL-8B-Instruct`: **36 camadas** decoder no total, `d_in = 4096`, extração dual `extracted_layers = [18, 36]`, `L_mid = 18`, *early-exit* físico truncado em **18 camadas** (`qwen8b_early_exit: num_layers = 18`).
  - `Qwen/Qwen3-VL-4B-Instruct`: **36 camadas** decoder no total, `d_in = 2560`, extração dual `extracted_layers = [18, 36]`, `L_mid = 18`, *early-exit* físico truncado em **18 camadas** (`qwen4b_early_exit: num_layers = 18`).
  - Política de Token-0: `token0_policy = "drop_first_valid_token"`, `dtype = bfloat16`, `attn_implementation = "sdpa"`, `image_size = 256`, `max_seq_len = 640`, comprimento médio perfilado `seq_len = 172` (pós-remoção do Token-0 no cache: `171` tokens).
- **Prompt de sistema do emissor (`DEFAULT_LIBERO_SYSTEM_PROMPT`, `src/latent_a2a/agents/qwen3_sender.py` L16–21):**
  > `You are a System-2 Embodied Robotics Planner supervising a 7-DoF Franka robot arm on a tabletop kitchen scene. Analyze the current agentview camera frame and manipulation goal to encode the exact target object, spatial affordance, manipulation phase, and corrective motor intent.`
- **Decodificação `text_comm` em `src/latent_a2a/agents/qwen3_sender.py` L492–536:**
  - Parâmetros de decodificação: `do_sample = False` (decodificação gulosa / determinística; sem amostragem por `temperature` ou `top_p`), `max_new_tokens = 20`, truncagem pós-decodificação para `max_words = 12` palavras.
  - Template `subtask` em `src/latent_a2a/agents/qwen3_sender.py`: `Global Manipulation Task: {task_goal} / Visual Stream: Current camera observation. / [VLA->VLM Structured Feedback]: ... / Output ONLY a concise <= 12-word verb-led immediate subtask instruction for the low-level robot arm.`
  - **Regime justo `goal_aligned` (usado nos resultados de 10 sementes em `outputs/`, template verbatim em `outputs/debug_audit/granular_audit.md` L44–49):**
    > `Global Manipulation Goal: <CANONICAL_TASK_GOAL>` / `Inspect the camera observation and the global manipulation goal above.` / `Output ONLY a single concise lowercase imperative tabletop goal command (<= 12 words, no trailing period, no reasoning, no micro-level gripper/joint decomposition) suitable for a goal-conditioned VLA policy.`
  - Exemplos literais gravados em `closed_loop_results.json` (`t=0`, decodificação gulosa `do_sample=False`, `0` parâmetros treinados):
    - Goal 8B Tarefa 0 (`9/10`): `"open middle drawer of cabinet"`
    - Goal 8B Tarefa 1 (`6/10`): `"place the bowl on the stove"`
    - Goal 8B Tarefa 2 (`2/10`): `"place wine bottle on top of the cabinet"`
    - Goal 8B Tarefa 7 (`0/10`): `"press the stove knob to turn on the stove"`
    - Goal 8B Tarefa 8 (`9/10`): `"place the bowl onto the plate"`
    - Goal 8B Tarefa 9 (`0/10`): `"place wine bottle on wooden rack"`
    - Goal 4B Tarefa 0 (`1/10`): `"grab cabinet handle and pull middle drawer open"` (total 4B visto: 1/80 = 1,2%)

## 3. Equações de Perda, Hiperparâmetros e Seleção de Checkpoint (Zero Vazamento)

### 3.1 Equações literais em `src/latent_a2a/training/flow_calibration.py` (L135–189)

1. **Flow Matching balanceado por tarefa ($\mathcal{L}_{\text{FM}}$):**
   $$\mathcal{L}_{\text{FM}} = \frac{1}{T} \sum_{t=0}^{T-1} \overline{\ell}_{\text{FM}}^{(t)}(\text{matched})$$
2. **Margem pareada e piso de separação ($\mathcal{L}_{\text{margin}}, \mathcal{L}_{\text{floor}}$):**
   $$\mathcal{L}_{\text{margin}} = \mathbb{E}\big[\max\big(0,\; m_{\text{target}} - (\ell_{\text{FM}}^{\text{swap}} - \ell_{\text{FM}}^{\text{match}})\big)\big], \quad \mathcal{L}_{\text{floor}} = \mathbb{E}\big[\max\big(0,\; (\ell_{\text{FM}}^{\text{floor}} + m_{\text{floor}}) - \ell_{\text{FM}}^{\text{swap}}\big)\big]$$
   onde $\ell_{\text{FM}}^{\text{floor}}$ é calculado com $\alpha=0$ (`torch.no_grad()`), `margin_target = 0.35`, `floor_margin = 0.05`.
3. **Ortogonalidade legada ($\mathcal{L}_{\text{ortho}}$):**
   $$\mathcal{L}_{\text{ortho}} = \max\big(0,\; \overline{\cos}(Z_{\text{match}}, Z_{\text{swap}})\big) + 0{,}5\,\max\big(0,\; \overline{\cos}(\bar{z}_{\text{match}}, \bar{z}_{\text{swap}})\big)$$
   onde $\bar{z} = \mathrm{normalize}(\frac{1}{K}\sum_{k=1}^K Z_k, \ell_2)$ e `swap_idx` é um *derangement* cíclico entre tarefas no microbatch.
4. **Âncora L16 ($\mathcal{L}_{\text{L16}}$):** $\mathcal{L}_{\text{L16}} = \mathrm{MSE}(\hat{h}_{16}, h_{16}^{\text{target}})$ (quando `l16_probe` está ativo; `weight_l16_anchor = 0.05`).
5. **Objetivo total (base Sprint-3 em `src/`):**
   $$\mathcal{L}_{\text{base}} = \mathcal{L}_{\text{FM}} + w_{\text{margin}}(\mathcal{L}_{\text{margin}} + w_{\text{floor}}\mathcal{L}_{\text{floor}}) + w_{\text{ortho}}\mathcal{L}_{\text{ortho}} + w_{\text{L16}}\mathcal{L}_{\text{L16}}$$
6. **Extensões da calibração revisada (`gen_v1` e ablações de componentes, verificadas via `train_bridge_run_manifest.json` e `icml_day2_final_report.json`):**
   - **Substituição de $\mathcal{L}_{\text{ortho}}$ ($w_{\text{ortho}}: 0{,}25 \to 0{,}0$) por Preservação Geométrica ($\mathcal{L}_{\text{geom}}$, $w_{\text{geom}}=0{,}5$):** reportado nos manifestos como `tr_geometry_preserve` (`0,0010–0,0019` no final do treino); desloca o cosseno inter-tarefa médio de `-0,08` (forçado por `w_ortho=0,25`) para `+0,956` (`eRank` entre tarefas `3,51`, `literature_audit_supplements.md`).
   - **Destilação de velocidade do oráculo textual ($\mathcal{L}_{\text{oracle}}$, $w_{\text{oracle}}=1{,}0$):** reportado nos manifestos como `tr_oracle_distill_mse` (`0,0133–0,0203`) e `val_oracle_distill_mse` (`0,0445–0,0864`) — MSE entre o campo de velocidade do receptor condicionado no latente $Z$ e o campo de velocidade do mesmo receptor congelado condicionado no texto oráculo.
   - **Cache de paráfrases de treino (`paraphrases_per_sample = 2`, `num_samples = 2520`, 40 shards):** amplia o conjunto de calibração exclusivamente nas tarefas `[0..7]`. *(Observação de auditoria: as linhas Python exatas de `tr_geometry_preserve` e `tr_oracle_distill_mse` residem no commit RTX 5090 `f4b6d99` ainda não mesclado em `src/`; no texto, descrever sua forma conceitual/MSE com base nos manifestos sem inventar hiperparâmetros internos não presentes em `src/`.)*

### 3.2 Hiperparâmetros de Treinamento e Matriz de Ablação de Componentes

- **Otimizador e agendador (`flow_calibration.py` L269–280):** `AdamW`, `bridge_lr = 8e-05`, `alpha_lr = 0.002`, `weight_decay = 0.01`, `grad_clip_norm = 1.0`, agendador cosseno com aquecimento linear (`warmup_ratio = 0.1`, `min_warmup_steps = 5`), `grad_accum_steps = 1`, `seed = 42`.
- **Gate $\alpha$ (`AlphaGate`):** `alpha_min = 0.15`, `alpha_max = 0.85`, `alpha_init = 0.35` via parametrização sigmoidal $\alpha = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min})\sigma(\ell_\alpha)$.
- **Microbatches balanceados (`flow_calibration.py` L192–211):** `pairs_per_mb = 2` por tarefa $\times$ 8 tarefas = `16` amostras/microbatch; avaliação de validação a cada `eval_every_epochs = 2` épocas. Nos treinos revisados (`gen_v1`, 40 épocas), `global_step = 5400` (`135` passos/época $\times$ 40 épocas; `18` episódios/tarefa $\times$ `5` keyframes `[0.0, 0.2, 0.4, 0.6, 0.8]` $\times$ `3` variantes textuais [1 canônica + 2 paráfrases] = `270` amostras/tarefa $\div 2 = 135$ microbatches/época). No baseline sem paráfrases (`10tasks_k32_scratch`), `global_step = 1800` (`45` microbatches/época $\times$ 40 épocas).
- **Critério de seleção de checkpoint (`flow_calibration.py` L417–424):**
  `val_score = val_fm_matched + 0.5 * max(0.0, 0.25 - val_fm_margin) + 0.1 * max(0.0, val_z_cos_pool - 0.10)` (exigindo `alpha >= alpha_min`), avaliado **estritamente** sobre `val_records` das tarefas calibradas `[0..7]`.

| Variante (Ablação dos componentes de calibração) | Cache paráf. | $w_{\text{ortho}}$ | $w_{\text{geom}}$ | $w_{\text{oracle}}$ | Passos / Melhor ep. | $\alpha$ | Calibradas `[0..7]` | Paráfrase `[0..7]` |
| --- | :---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| Baseline (Warmstart + Legacy Ortho, no para) | Não | 0,25 | 0,0 | 0,0 | 1620 / ep 36 | 0,5088 | 77.5% (62/80) | 27.5% (22/80) |
| Baseline Scratch (Legacy Ortho, no para) | Não | 0,25 | 0,0 | 0,0 | 1800 / ep 40 | 0,5571 | 80.0% (64/80) | 30.0% (24/80) |
| + Training Paraphrases ONLY (Legacy Ortho) | Sim | 0,25 | 0,0 | 0,0 | 5400 / ep 40 | 0,6653 | 78.8% (63/80) | 78.8% (63/80) |
| + Paraphrases + Geometry Preserve (no Oracle) | Sim | 0,0 | 0,5 | 0,0 | 5400 / ep 40 | 0,5794 | 75.0% (60/80) | 70.0% (56/80) |
| Full gen_v1 (+ Paraphrases + Geom + Oracle Distill) | Sim | 0,0 | 0,5 | 1,0 | 5400 / ep 40 | 0,6126 | 82.5% (66/80) | 78.8% (63/80) |

## 4. Auditoria de Vazamento (`[8, 9]`), Paráfrases (Treino vs Avaliação) e Sondas `robosuite`

- **Auditoria direta nos `40` shards de `cache/libero_goal_gen_v1/sender_cache`:**
  - `train` task IDs: `[0, 1, 2, 3, 4, 5, 6, 7]` (contagens: `{0: 270, 1: 270, 2: 270, 3: 270, 4: 270, 5: 270, 6: 270, 7: 270}`)
  - `val` task IDs: `[0, 1, 2, 3, 4, 5, 6, 7]` (contagens: `{0: 20, 1: 20, 2: 20, 3: 20, 4: 20, 5: 20, 6: 20, 7: 20}`)
  - `eval` task IDs: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` (contagens: `{0: 20, 1: 20, 2: 20, 3: 20, 4: 20, 5: 20, 6: 20, 7: 20, 8: 20, 9: 20}`)
  - **Zero vazamento das tarefas `[8, 9]` em `train` ou `val`:** `True` (`split_fingerprint = 9dca1986c5862278`).
  - Contagem canônico vs paráfrase por split: `{'eval': {'False': 200}, 'train': {'False': 720, 'True': 1440}, 'val': {'False': 160}}`.

### 4.1 Paráfrases Exatas: Treino (`sender_cache`) vs Avaliação (`configs/experiments/libero_goal_10tasks.yaml`)

| Tarefa | Texto canônico (LIBERO-Goal) | Paráfrases de treino no cache (`is_paraphrase=True`) | Paráfrase inédita de avaliação (YAML) |
| ---: | --- | --- | --- |
| 0 | `open the middle drawer of the cabinet` | `grasp and open the cabinet's middle drawer`; `open up the center drawer of the wooden cabinet`; `pull out the middle drawer`; `slide open the second drawer of the cabinet`; `unlatch and pull open the middle drawer` | `pull open the middle cabinet drawer` |
| 1 | `put the bowl on the stove` | `move the bowl onto the burner stove`; `pick up the bowl and put it on the stove`; `rest the bowl on the flat stove`; `set the bowl on top of the stove`; `transfer the bowl onto the cooking stove` | `place the bowl onto the top of the cabinet` |
| 2 | `put the wine bottle on top of the cabinet` | `lift the wine bottle and rest it on top of the cabinet`; `move the bottle of wine onto the top of the wooden cabinet`; `pick up the wine bottle and put it on the cabinet top`; `place the wine bottle on the upper surface of the cabinet`; `put the bottle onto the cabinet's top` | `move the wine bottle onto the rack` |
| 3 | `open the top drawer and put the bowl inside` | `open the cabinet's top drawer and drop the bowl in`; `open the uppermost drawer and set the bowl inside it`; `pull out the top drawer and place the bowl into it`; `slide open the top cabinet drawer and put the bowl inside`; `unlatch the top drawer then put the bowl inside` | `set the wine bottle atop the cabinet` |
| 4 | `put the bowl on top of the cabinet` | `lift the bowl and place it on top of the cabinet`; `move the bowl onto the top of the cabinet`; `pick up the bowl and put it on the cabinet top`; `rest the bowl atop the cabinet`; `set the bowl on the upper surface of the cabinet` | `slide open the top drawer of the cabinet` |
| 5 | `push the plate to the front of the stove` | `move the plate forward in front of the stove`; `nudge the plate up to the front of the stove`; `push the dinner plate in front of the stove`; `shove the plate closer to the stove's front`; `slide the plate over to the front side of the stove` | `put the bowl onto the plate` |
| 6 | `put the cream cheese in the bowl` | `move the cream cheese into the bowl`; `pick up the cream cheese and drop it in the bowl`; `place the cream cheese box into the bowl`; `put the block of cream cheese into the bowl`; `set the cream cheese inside the bowl` | `put the cream cheese inside the bowl` |
| 7 | `turn on the stove` | `activate the stove burner`; `flip on the cooking stove`; `power on the tabletop stove`; `turn the stove knob to switch it on`; `twist the knob to turn on the stove` | `switch on the stovetop burner` |
| 8 | `put the bowl on the plate` | — (não calibrada) | `push the plate toward the front of the stove` |
| 9 | `put the wine bottle on the rack` | — (não calibrada) | `place the wine bottle onto the plate` |

- **Sobreposição entre paráfrases de treino e avaliação:** `0` / `10` (o cache de treino contém exatamente `5` paráfrases distintas por tarefa `[0..7]`, amostradas com `paraphrases_per_sample=2` por quadro).

> **ACHADO FORENSE CRÍTICO — Confundimento no mapa `paraphrase_prompts` da Tabela IV / Track E:** Nos arquivos YAML legados (`configs/experiments/libero_goal_10tasks*.yaml`, confirmados literalmente em `outputs/debug_audit/granular_audit.md` L17–28), o dicionário `paraphrase_prompts` estava **desalinhado nas tarefas `1, 2, 3, 4, 5, 8, 9`** (p. ex., Tarefa 1 *"put the bowl on the stove"* recebeu *"place the bowl onto the top of the cabinet"*; Tarefa 4 *"put the bowl on top of the cabinet"* recebeu *"slide open the top drawer of the cabinet"*; Tarefa 5 *"push the plate to the front of the stove"* recebeu *"put the bowl onto the plate"*). As sondas físicas `robosuite` nos JSONs brutos comprovam o confundimento:
> - `libero_goal_10tasks_10seeds`: T0–T7 paráfrase = `[8, 0, 0, 0, 0, 0, 4, 10]` (`22/80`, alinhadas `{0,6,7}` = **`22/30 = 73.3%`**) | sondas físicas: T1 `min_stv=0.383m`, T4 `drawer_delta=0.142m` (abriu gaveta!), T5 `plate_disp=0.000m`.
> - `libero_goal_10tasks_k32_scratch`: T0–T7 paráfrase = `[9, 0, 4, 0, 0, 0, 2, 9]` (`24/80`, alinhadas `{0,6,7}` = **`20/30 = 66.7%`**) | sondas físicas: T1 `min_stv=0.379m`, T4 `drawer_delta=0.144m` (abriu gaveta!), T5 `plate_disp=0.000m`.
> - `libero_goal_ablation_para_only_ortho`: T0–T7 paráfrase = `[10, 9, 9, 2, 10, 10, 5, 8]` (`63/80`, alinhadas `{0,6,7}` = **`23/30 = 76.7%`**) | sondas físicas: T1 `min_stv=0.190m`, T4 `drawer_delta=0.000m` (gaveta intacta), T5 `plate_disp=0.231m`.
> - `libero_goal_ablation_para_geom_no_oracle`: T0–T7 paráfrase = `[10, 10, 8, 5, 10, 6, 3, 4]` (`56/80`, alinhadas `{0,6,7}` = **`17/30 = 56.7%`**) | sondas físicas: T1 `min_stv=0.195m`, T4 `drawer_delta=0.000m` (gaveta intacta), T5 `plate_disp=0.204m`.
> - `libero_goal_gen_v1`: T0–T7 paráfrase = `[10, 10, 10, 6, 8, 8, 3, 8]` (`63/80`, alinhadas `{0,6,7}` = **`21/30 = 70.0%`**) | sondas físicas: T1 `min_stv=0.199m`, T4 `drawer_delta=0.000m` (gaveta intacta), T5 `plate_disp=0.218m`.
> **Consequência obrigatória para o artigo:** O salto aparente de `27,5% -> 78,8% (+51,2 pp)` entre `Baseline (10tasks_10seeds / k32_scratch)` e `gen_v1 / para_only_ortho` **está confundido pela correção do mapa de paráfrases de avaliação entre as rodadas** — nas 3 tarefas cujas paráfrases estavam alinhadas em ambos (`T0, T6, T7`), o baseline sem paráfrases de treino já obtinha `22/30 (73,3%)` vs `23/30 (76,7%)` (`+Para-only`) e `21/30 (70,0%)` (`gen_v1`). Portanto, o manuscrito **NÃO deve atribuir `+51,2 pp` ao augmentation de paráfrases** (e deve reportar a comparação limpa entre as variantes pós-correção `para_only_ortho`, `para_geom_no_oracle` e `gen_v1`, ou reavaliar o baseline com o mapa alinhado caso rode nova avaliação em GPU no futuro).

### 4.2 Definições Exatas das Sondas Físicas `robosuite` (`src/latent_a2a/evaluation/libero.py` L80–210)

- **Corpos monitorados (distância euclidiana 3D ao efetuador `eef_pos`):** `wooden_cabinet`, `plate_1`, `flat_stove`.
- **Juntas monitoradas (`data.qpos` delta absoluto máximo em relação a `t=0`):** nomes contendo `cabinet`, `drawer`, `stove`, `button` ou `knob`.
- **Limiares exatos de `interacted_with_swapped_target` (usados em 30 episódios alvo `sw in {0, 5, 7}`):**
  - `swapped_task_id == 0` (gaveta do meio): `max_drawer_joint_delta > 0.03` OU `min_dist_cabinet_m < 0.25`.
  - `swapped_task_id == 5` (empurrar prato): `plate_displacement_m > 0.04` OU `min_dist_plate_m < 0.16`.
  - `swapped_task_id == 7` (ligar fogão): `max_stove_joint_delta > 0.05` OU `min_dist_stove_m < 0.22`.
- **Predicados BDDL de conclusão completa do alvo trocado (`check_swapped_bddl_goal`):** `sw=0` $\to$ `wooden_cabinet_1_middle_region.check_open()`; `sw=7` $\to$ `flat_stove_1.check_turnon()`; `sw=5` $\to$ `None` (sem predicado BDDL direto). Resultado observado em todos os ensaios: **`0/100` conclusões BDDL completas** vs **`30/30` (100%) / `48–50/50` (96–100%)** de redirecionamento físico direcional (`literature_audit_supplements.md`).

## 5. Resolução de Anomalias nos JSONs Brutos (Tabelas I, III e IV)

### 5.1 Identidade de `MLP-Pool K=4` e Auditoria da Duplicação `6/7` (LIBERO-Goal)

- **Identidade confirmada em `scripts/generate_paper_figures.py` L492/L499:** na Tabela mestre (Tabela I), a linha `LatentBridge Compacto (MLP-Pool K=4)` em LIBERO-Goal refere-se a **`libero_goal_pareto_8b_mlp_k4` (8B MLP-Pool K=4 Dual)** — e **não** ao modelo 4B EE.
- **Auditoria do `6/7` em `mlpk4_vs_xattn_seen` vs `mlpk4_vs_xattn_para` (coincidência real nos JSONs brutos, NÃO erro de cópia):**
  - **Calibradas (canônico):** `8B MLP-Pool K=4` = `65/80 (81.2%)` vs `8B XAttn K=32` = `66/80 (82.5%)` $\Rightarrow \Delta = -1.2$ pp, `n+/n- = 6/7`, McNemar `p = 1.0000`.
    - 6 corrigidos (`n+`): `[(2, 1), (3, 0), (5, 1), (6, 9), (7, 2), (7, 7)]`
    - 7 quebrados (`n-`): `[(2, 3), (2, 7), (3, 3), (3, 4), (3, 7), (5, 0), (6, 7)]`
  - **Paráfrase:** `8B MLP-Pool K=4` = `62/80 (77.5%)` vs `8B XAttn K=32` = `63/80 (78.8%)` $\Rightarrow \Delta = -1.2$ pp, `n+/n- = 6/7`, McNemar `p = 1.0000`.
    - 6 corrigidos (`n+`): `[(4, 6), (4, 8), (5, 1), (6, 9), (7, 2), (7, 7)]`
    - 7 quebrados (`n-`): `[(2, 2), (2, 3), (3, 3), (3, 4), (3, 7), (3, 9), (6, 7)]`
  - **Veredito:** Os conjuntos de pares discordantes `(task_id, seed)` são **completamente distintos**, mas ambos os experimentos têm exatamente `n+=6` e `n-=7` (`65/80` vs `66/80` no canônico; `62/80` vs `63/80` em paráfrase). O valor de paráfrase de `8B MLP-Pool K=4` é **`77,5%` (62/80)**.
- **Comparação explícita com `4B MLP-Pool K=4 EE` (`libero_goal_pareto_4b_mlp_k4_earlyexit`):**
  - Canônico: `65/80 (81.2%)` vs `66/80 (82.5%)`, $\Delta = -1.2$ pp, `n+/n- = 3/4`, IC 95% boot `[-7.5, 5.0]`.
  - Paráfrase: `62/80 (77.5%)` vs `63/80 (78.8%)`, $\Delta = -1.2$ pp, `n+/n- = 7/8`, IC 95% boot `[-11.25, 7.5]`.

### 5.2 Quarto Controle Negativo: `norm_matched_noise` (Todos os Ensaios)

| Experimento | Calibradas `[0..7]` | IC 95% Wilson | Não calibradas `[8, 9]` | Total | Cobertura sonda |
| --- | --- | --- | --- | --- | :---: |
| `libero_goal_10tasks` | `0/24` (0.0%) | `[0.0, 13.8]` | `0/6` (0.0%) | `0/30` | `30/30` |
| `libero_goal_10tasks_10seeds` | `0/80` (0.0%) | `[0.0, 4.58]` | `0/20` (0.0%) | `0/100` | `100/100` |

### 5.3 Reconciliação de `R=50`: `83,8%` (`refresh_curve`) vs `82,5%` (`gen_v1` principal)

- `libero_goal_gen_v1` (`latent_bridge_correct`, `R=50`): **`66/80 (82.5%)`**.
- `libero_goal_gen_v1_refresh_curve` (`latent_bridge_r50`, `R=50`): **`67/80 (83.8%)`**.
- Diferença pareada: **`+1.25` pp** (`n+/n- = 7/6`, McNemar `p = 1.0000`, IC 95% boot `[-7.5, 10.0]`).
- **Causa verificada nos episódios brutos:** mesmo checkpoint (`libero_goal_gen_v1`), mesma cadência `R=50`, ruído estocástico independente de *flow matching* no SmolVLA entre duas execuções de avaliação. Episódios discordantes exatos:
  - Tarefa `0`, semente `6`: `gen_v1`=`True` (135 passos) vs `refresh_curve R=50`=`False` (300 passos)
  - Tarefa `1`, semente `7`: `gen_v1`=`True` (83 passos) vs `refresh_curve R=50`=`False` (300 passos)
  - Tarefa `2`, semente `1`: `gen_v1`=`False` (300 passos) vs `refresh_curve R=50`=`True` (98 passos)
  - Tarefa `3`, semente `2`: `gen_v1`=`True` (178 passos) vs `refresh_curve R=50`=`False` (300 passos)
  - Tarefa `5`, semente `1`: `gen_v1`=`False` (300 passos) vs `refresh_curve R=50`=`True` (124 passos)
  - Tarefa `5`, semente `3`: `gen_v1`=`False` (300 passos) vs `refresh_curve R=50`=`True` (145 passos)
  - Tarefa `6`, semente `0`: `gen_v1`=`False` (300 passos) vs `refresh_curve R=50`=`True` (194 passos)
  - Tarefa `6`, semente `5`: `gen_v1`=`False` (300 passos) vs `refresh_curve R=50`=`True` (248 passos)
  - Tarefa `6`, semente `7`: `gen_v1`=`True` (77 passos) vs `refresh_curve R=50`=`False` (300 passos)
  - Tarefa `7`, semente `2`: `gen_v1`=`False` (300 passos) vs `refresh_curve R=50`=`True` (74 passos)
  - Tarefa `7`, semente `5`: `gen_v1`=`True` (77 passos) vs `refresh_curve R=50`=`False` (300 passos)
  - Tarefa `7`, semente `7`: `gen_v1`=`False` (300 passos) vs `refresh_curve R=50`=`True` (83 passos)
  - Tarefa `7`, semente `9`: `gen_v1`=`True` (146 passos) vs `refresh_curve R=50`=`False` (300 passos)

### 5.4 Anomalias Internas das Tabelas III (Pareto Dual vs EE) e IV (Componentes de Calibração)

- **Pareto 4B Dual vs 4B EE (Tabela III):** `4B MLP-Pool K=4 Dual` (`59/80 = 73,8%`) vs `4B MLP-Pool K=4 EE` (`65/80 = 81,2%`), $\Delta = +7.5$ pp (`n+/n- = 9/3`, McNemar `p = 0.1460`). O ganho não significativo de EE sobre Dual no 4B concentra-se nas tarefas com diferença: `{2: {'ref_k': 8, 'cand_k': 10, 'n': 10}, 3: {'ref_k': 5, 'cand_k': 4, 'n': 10}, 4: {'ref_k': 9, 'cand_k': 10, 'n': 10}, 5: {'ref_k': 5, 'cand_k': 9, 'n': 10}}` (em particular, `Qwen3-VL-4B L18` exibe residual sink pós-Token-0 de `265,82x`, `literature_audit_supplements.md`, mas a projeção MLP-Pool com `LayerNorm` em `L18` sozinho evita ruído de `L36`).
- **Pareto 8B Dual vs 8B EE (Tabela III):** `8B MLP-Pool K=4 Dual` (`65/80 = 81,2%`) vs `8B MLP-Pool K=4 EE` (`59/80 = 73,8%`), $\Delta = -7.5$ pp (`n+/n- = 2/8`, McNemar `p = 0.1094`). Diferenças por tarefa: `{2: {'ref_k': 8, 'cand_k': 10, 'n': 10}, 3: {'ref_k': 6, 'cand_k': 2, 'n': 10}, 4: {'ref_k': 10, 'cand_k': 9, 'n': 10}, 5: {'ref_k': 8, 'cand_k': 5, 'n': 10}}`. Ambos os contrastes Dual vs EE têm McNemar `p > 0,10` (variação compatível com ruído de semente de treino/avaliação sob $N=80$).
- **Ablação de componentes (Tabela IV) — queda transitória sem Oráculo e confundimento com Baseline:** entre as variantes avaliadas sob o mapa de paráfrases corrigido, substituir `w_ortho=0,25` por `w_geom=0,5` sem destilação do oráculo (`+Par.+Geom sem Oráculo`) altera paráfrase de `63/80 (78,8%)` para `56/80 (70,0%)` ($\Delta = -8.8$ pp, `n+/n- = 6/13`, McNemar `p = 0.1671`), variação recuperada ao adicionar `w_oracle=1,0` (`gen_v1 completo`: `63/80 = 78,8%` paráfrase, `66/80 = 82,5%` canônico; $\Delta_{\text{para}} = +8.8$ pp, McNemar `p = 0.1185`). Já o salto aparente de `27,5% -> 78,8% (+51,2 pp)` contra o Baseline legado (`libero_goal_10tasks_10seeds` / `k32_scratch`) **está confundido pelo desalinhamento de `paraphrase_prompts` nas tarefas 1–5 do YAML legado** (ver Seção 4.1); portanto, **nunca** atribuir `+51,2 pp` (ou "100% do salto") ao *augmentation* de paráfrases sem separar esse confundimento.

## 6. Latência Ponta a Ponta (`R=50`), Simulador 20 Hz e VRAM (Carregamento vs Alocada)

Perfilamento via `torch.cuda.Event` + `torch.cuda.synchronize()` em `NVIDIA GeForce RTX 5090` (`20` warmup + `200` iterações medidas; `seq_len=172`; `R=50` passos, `n_action_steps=10` $\Rightarrow$ 5 chunks rápidos + 1 ciclo lento por janela de 50 passos de ambiente).

| Configuração | Camadas | Estágio lento (ms) | Ponte (ms) | Chunk rápido (ms) | Janela 50 passos GPU (ms) | GPU efetiva (Hz) | VRAM alocada pico (GiB) | VRAM reservada/carreg. (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen8b_full_xattn_k32` | 36 | 35.61 (P99 38.19) | 0.35 | 94.01 | 506.00 | 98.8 | **17.34** (17755 MiB) | **17.39** (17808 MiB) |
| `qwen8b_full_xattn_k4` | 36 | 35.61 (P99 38.19) | 0.30 | 94.01 | 505.96 | 98.8 | **17.34** (17755 MiB) | **17.39** (17808 MiB) |
| `qwen8b_full_mlp_k4` | 36 | 35.61 (P99 38.19) | 0.20 | 94.01 | 505.86 | 98.8 | **17.34** (17755 MiB) | **17.39** (17808 MiB) |
| `qwen8b_ee_mlp_k4` | 18 | 21.46 (P99 23.84) | 0.19 | 94.49 | 494.08 | 101.2 | **9.69** (9925 MiB) | **17.25** (17664 MiB) |
| `qwen4b_full_xattn_k32` | 36 | 20.81 (P99 22.03) | 0.33 | 94.11 | 491.66 | 101.7 | **9.24** (9463 MiB) | **9.29** (9510 MiB) |
| `qwen4b_full_mlp_k4` | 36 | 20.81 (P99 22.03) | 0.18 | 94.11 | 491.52 | 101.7 | **9.24** (9463 MiB) | **9.29** (9510 MiB) |
| `qwen4b_ee_mlp_k4` | 18 | 13.46 (P99 13.95) | 0.17 | 94.00 | 483.63 | 103.4 | **5.85** (5988 MiB) | **9.18** (9398 MiB) |
| `text_comm_8b` | 36 | 88.22 (P99 90.88) | 0.00 | 94.01 | 558.26 | 89.6 | **17.34** (17755 MiB) | **17.39** (17808 MiB) |
| `text_comm_4b` | 36 | 83.70 (P99 87.19) | 0.00 | 94.11 | 554.23 | 90.2 | **9.24** (9463 MiB) | **9.29** (9510 MiB) |

- **Ganhos ponta a ponta (E2E) vs estágio lento sob `R=50`:**
  - `8B XAttn K=32` vs `Text-Comm 8B`: estágio lento **`2.45x`** mais rápido (`88,22` vs `35,96 ms`); **ganho ponta a ponta em throughput GPU = `1.103x` (`+10.3%`)** (`558,27` vs `506,01 ms` por 50 passos).
  - `4B MLP-Pool K=4 EE` vs `Text-Comm 8B`: estágio lento **`6.47x`** (`88,22` vs `13,63 ms`); **ganho ponta a ponta = `1.154x` (`+15.4%`)** (`558,27` vs `483,63 ms` por 50 passos).
  - `4B MLP-Pool K=4 EE` vs `Text-Comm 4B`: estágio lento **`6.14x`** (`83,70` vs `13,63 ms`); **ganho ponta a ponta = `1.146x` (`+14.6%`)** (`554,25` vs `483,63 ms`).
  - `4B MLP-Pool K=4 EE` vs `8B XAttn K=32`: estágio lento **`2.64x`**; **ganho ponta a ponta = `1.046x` (`+4.6%`)** porque 5 chunks rápidos do SmolVLA (`5 × 94 ms ≈ 470 ms`) dominam o ciclo de 50 passos.
  - **Teto do simulador LIBERO:** o ambiente opera em malha fechada a **20 Hz fixos** (`50 ms/passo`), enquanto o throughput efetivo em GPU varia de `89,6 Hz` (`Text-Comm 8B`) a `103,4 Hz` (`4B MLP-Pool K=4 EE`).
- **VRAM alocada pós-poda vs VRAM reservada de carregamento:**
  - `Qwen3-VL-4B EE`: alocada cai `-36,7%` (`9,24` $\to$ `5,85 GiB`), mas a **VRAM reservada de pico no carregamento permanece `9,18 GiB`** porque o modelo completo é carregado antes do truncamento em memória; para reduzir a VRAM de pico no carregamento em produção, é necessário serializar um checkpoint pré-truncado nas 18 primeiras camadas.
  - `Qwen3-VL-8B EE`: alocada cai `-44,1%` (`17,34` $\to$ `9,69 GiB`), mas a **VRAM reservada de pico no carregamento permanece `17,25 GiB`** pelo mesmo motivo.

## 7. Testes Pareados de Não-Inferioridade (TOST / Tango & Bootstrap) e Poder Estatístico ($N=80$)

Para todas as comparações pareadas em $N=80$ episódios calibrados (`8 tarefas × 10 sementes`), relatamos: diferença pareada $\hat{\Delta}$, pares discordantes `n+/n-`, McNemar exato bicaudal, IC 95% e IC 90% por bootstrap pareado (`B=10.000`), e a **margem mínima de não-inferioridade $\Delta_{\min,\text{NI}}$** (e de equivalência simétrica TOST $\Delta_{\min,\text{TOST}}$) suportada a $\alpha = 0{,}05$ pelo teste escore pareado de Tango (1998) e pelo limite inferior do IC 90% bootstrap.

| Comparação ($N=80$) | Cand. vs Ref. | $\Delta$ (pp) | `n+/n-` | McNemar $p$ | IC 95% boot (pp) | IC 90% boot (pp) | $\Delta_{\min,\text{NI}}$ Tango (pp) | $\Delta_{\min,\text{NI}}$ Boot (pp) | $\Delta_{\min,\text{TOST}}$ Tango (pp) | Passa NI @10pp / @15pp |
| --- | --- | ---: | :---: | ---: | --- | --- | ---: | ---: | ---: | :---: |
| Goal: K=4 vs K=32 (Calibradas) | 86.2% vs 82.5% | +3.8 | 7/4 | 0.5488 | [-3.8, +12.5] | [-2.5, +11.2] | **3.4** | 2.5 | 11.2 | Sim / Sim |
| Goal: K=4 vs K=32 (Paráfrase) | 78.8% vs 78.8% | +0.0 | 9/9 | 1.0000 | [-10.0, +10.0] | [-8.8, +8.8] | **9.1** | 8.8 | 9.1 | Sim / Sim |
| Goal: K=8 vs K=32 (Calibradas) | 82.5% vs 82.5% | +0.0 | 4/4 | 1.0000 | [-7.5, +7.5] | [-6.2, +6.2] | **6.5** | 6.2 | 6.5 | Sim / Sim |
| Goal: K=2 vs K=32 (Calibradas) | 71.2% vs 82.5% | -11.2 | 2/11 | 0.0225 | [-20.0, -2.5] | [-18.8, -3.8] | **19.2** | 18.8 | 19.2 | Não / Não |
| Goal: K=1 vs K=32 (Calibradas) | 66.2% vs 82.5% | -16.2 | 3/16 | 0.0044 | [-26.2, -6.2] | [-25.0, -7.5] | **25.3** | 25.0 | 25.3 | Não / Não |
| Goal: 4B MLP-Pool K=4 EE vs 8B XAttn K=32 (Calibradas) | 81.2% vs 82.5% | -1.2 | 3/4 | 1.0000 | [-7.5, +5.0] | [-6.2, +3.8] | **7.5** | 6.2 | 7.5 | Sim / Sim |
| Goal: 4B MLP-Pool K=4 EE vs 8B XAttn K=32 (Paráfrase) | 77.5% vs 78.8% | -1.2 | 7/8 | 1.0000 | [-11.2, +8.8] | [-8.8, +6.2] | **9.7** | 8.8 | 9.7 | Sim / Sim |
| Goal: 4B XAttn K=32 vs 8B XAttn K=32 (Calibradas) | 81.2% vs 82.5% | -1.2 | 4/5 | 1.0000 | [-8.8, +6.2] | [-7.5, +5.0] | **8.1** | 7.5 | 8.1 | Sim / Sim |
| Goal: 4B XAttn K=32 vs 8B XAttn K=32 (Paráfrase) | 80.0% vs 78.8% | +1.2 | 7/6 | 1.0000 | [-7.5, +10.0] | [-6.2, +8.8] | **6.6** | 6.2 | 9.2 | Sim / Sim |
| Goal: 8B MLP-Pool K=4 Dual vs 8B XAttn K=32 (Calibradas) | 81.2% vs 82.5% | -1.2 | 6/7 | 1.0000 | [-10.0, +7.5] | [-8.8, +6.2] | **9.2** | 8.8 | 9.2 | Sim / Sim |
| Goal: 8B MLP-Pool K=4 Dual vs 8B XAttn K=32 (Paráfrase) | 77.5% vs 78.8% | -1.2 | 6/7 | 1.0000 | [-10.0, +7.5] | [-8.8, +6.2] | **9.2** | 8.8 | 9.2 | Sim / Sim |
| Spatial: MLP-Pool K=4 vs XAttn K=32 (Calibradas) | 82.5% vs 88.8% | -6.2 | 4/9 | 0.2668 | [-15.0, +2.5] | [-13.8, +1.2] | **14.3** | 13.8 | 14.3 | Não / Sim |
| Spatial: MLP-Pool K=4 vs XAttn K=32 (Paráfrase) | 76.2% vs 85.0% | -8.8 | 6/13 | 0.1671 | [-18.8, +1.2] | [-17.5, +0.0] | **18.0** | 17.5 | 18.0 | Não / Não |

### 7.1 Análise de Poder Estatístico Exato de McNemar para $N=80$ ($\alpha = 0{,}05$ bicaudal)

| Taxa de pares discordantes $p_{\text{disc}}$ | Poder para $\Delta=5$ pp | Poder para $\Delta=10$ pp | Poder para $\Delta=15$ pp | Poder para $\Delta=20$ pp | MDE (80% poder) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 17.2% | 82.3% | n/a | n/a | **9.8 pp** |
| 0.15 | 13.4% | 56.4% | 98.6% | n/a | **12.2 pp** |
| 0.20 | 11.5% | 43.7% | 85.5% | 99.9% | **14.2 pp** |
| 0.25 | 9.9% | 35.4% | 73.7% | 96.8% | **15.9 pp** |

- **Implicação estatística direta:** sob $N=80$ e discordância típica observada ($p_{\text{disc}} \in [0{,}10; 0{,}25]$), o teste exato de McNemar possui poder reduzido (`9.9%–17.2%`) para detectar diferenças de `5 pp` e poder moderado a alto (`35.4%–82.3%`) para `10 pp`, exigindo `MDE = 9.8–15.9 pp` para atingir `80%` de poder. Por isso, $p \ge 0{,}05$ **nunca** autoriza declarar equivalência exata ou compressão sem perda; deve-se reportar a margem mínima de não-inferioridade suportada a $\alpha=0{,}05$ (teste escore de Tango): `K=4 vs K=32` suporta $\Delta_{\min,\text{NI}} = 3.4$ pp (canônico) e `9.1` pp (paráfrase); `4B MLP-Pool K=4 EE vs 8B XAttn K=32` suporta `7.5` pp (canônico) e `9.7` pp (paráfrase); já `Spatial MLP-Pool K=4 vs XAttn K=32` exige `14.3` pp (canônico) e `18.0` pp (paráfrase).

## 8. Sonda Linear Discreta de 8 Classes em CPU (`t=0` em `cache/libero_goal_gen_v1/sender_cache`)

Executada em CPU em `15.24 s` (`StandardScaler` + `LogisticRegression(C=1.0, max_iter=1000)` treinada **estritamente** nos shards `train` das tarefas `[0..7]` e avaliada nos shards `val` de `[0..7]`). Contagens de amostras por bucket: `{'train_canon': 720, 'train_canon_t0': 144, 'train_para': 1440, 'train_para_t0': 288, 'val_canon': 160, 'val_canon_t0': 32, 'val_para': 0, 'val_para_t0': 0}`.

| Configuração da sonda linear (8 classes) | Amostras treino | Dim. | Val canônico (`k/n`, acc, IC 95%, F1) | Transferência para paráfrases inéditas (`k/n`, acc, IC 95%, F1) |
| --- | ---: | ---: | --- | --- |
| `t0_train_canon_plus_para_L18` | 432 | 4096 | 32/32 (**100.0%**, IC [89.28, 100.0], F1=1.000) | — |
| `t0_train_canon_plus_para_L36` | 432 | 4096 | 32/32 (**100.0%**, IC [89.28, 100.0], F1=1.000) | — |
| `t0_train_canon_plus_para_L18_L36` | 432 | 8192 | 32/32 (**100.0%**, IC [89.28, 100.0], F1=1.000) | — |
| `t0_train_canon_only_L18` | 144 | 4096 | 32/32 (**100.0%**, IC [89.28, 100.0], F1=1.000) | 284/288 (**98.6%**, IC [96.48, 99.46], F1=0.986) |
| `t0_train_canon_only_L36` | 144 | 4096 | 32/32 (**100.0%**, IC [89.28, 100.0], F1=1.000) | 288/288 (**100.0%**, IC [98.68, 100.0], F1=1.000) |
| `t0_train_canon_only_L18_L36` | 144 | 8192 | 32/32 (**100.0%**, IC [89.28, 100.0], F1=1.000) | 287/288 (**99.7%**, IC [98.06, 99.94], F1=0.997) |
| `all_kf_train_canon_plus_para_L18` | 2160 | 4096 | 160/160 (**100.0%**, IC [97.66, 100.0], F1=1.000) | — |
| `all_kf_train_canon_plus_para_L18_L36` | 2160 | 8192 | 160/160 (**100.0%**, IC [97.66, 100.0], F1=1.000) | — |
| `all_kf_train_canon_only_L18_L36` | 720 | 8192 | 160/160 (**100.0%**, IC [97.66, 100.0], F1=1.000) | 1416/1440 (**98.3%**, IC [97.53, 98.88], F1=0.983) |

- **Leitura honesta para a Discussão (baseline discreto de 3 bits / roteador de 8 classes):** uma sonda linear simples sobre a média dos estados de `Qwen3-VL-8B` em `t=0` separa as 8 tarefas calibradas com acurácia elevada (ver tabela acima), o que confirma que, em um domínio fechado de 8 tarefas estáticas, a informação de identidade de tarefa já é linearmente separável no emissor — reforçando o enquadramento honesto deste trabalho como calibração de interface latente em domínio fechado e motivando a comparação direta contra um roteador discreto de 3 bits como trabalho futuro / limitação metodológica explícita.

## 9. Síntese de Postos Efetivos (`eRank`) e Evidência Mecanicista (`K=4` $\leftrightarrow$ `3,51`)

Extraído de `outputs/icml_day2/literature_audit_supplements.json` (`100` amostras balanceadas de validação):

| Variante | $K$ | Within-Packet eRank | Utilização (`eRank/K`) | Across-Task eRank (Centróides) | Cos Inter-Tarefa (Amostra / Centróide) | Cos Intra-Tarefa |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gen_v1 XAttn K=32 (Full) | 32 | 16.12 ± 0.81 | 50.4% | **3.51** | +0.9556 / +0.9591 | +0.9959 |
| gen_v1 XAttn K=8 | 8 | 6.81 ± 0.11 | 85.1% | **3.33** | +0.9618 / +0.9685 | +0.9924 |
| gen_v1 XAttn K=4 | 4 | 3.74 ± 0.05 | 93.5% | **3.49** | +0.9539 / +0.9642 | +0.9884 |
| gen_v1 XAttn K=2 | 2 | 1.98 ± 0.01 | 99.2% | **3.94** | +0.9328 / +0.9457 | +0.9850 |
| gen_v1 XAttn K=1 | 1 | 1.00 ± 0.00 | 100.0% | **4.84** | +0.8668 / +0.8908 | +0.9706 |
| gen_v1 MLP-Pool K=32 | 32 | 31.64 ± 0.02 | 98.9% | **2.11** | +0.9868 / +0.9942 | +0.9919 |
| Pareto 8B MLP-Pool K=4 Dual | 4 | 3.98 ± 0.01 | 99.5% | **3.17** | +0.9621 / +0.9737 | +0.9871 |
| Pareto 8B MLP-Pool K=4 Early-Exit (L18) | 4 | 3.98 ± 0.01 | 99.5% | **3.20** | +0.9618 / +0.9730 | +0.9876 |
| gen_v1 4B XAttn K=32 | 32 | 19.83 ± 0.48 | 62.0% | **3.49** | +0.9572 / +0.9619 | +0.9947 |
| Pareto 4B MLP-Pool K=4 Dual | 4 | 3.98 ± 0.00 | 99.6% | **3.27** | +0.9585 / +0.9703 | +0.9868 |
| Pareto 4B MLP-Pool K=4 Early-Exit (L18) | 4 | 3.99 ± 0.00 | 99.8% | **3.59** | +0.9483 / +0.9602 | +0.9866 |
| Track E: Baseline Warmstart (w_ortho=0.25) | 32 | 9.30 ± 0.84 | 29.1% | **6.85** | -0.0787 / -0.0803 | +0.9816 |
| Track E: Baseline Scratch (w_ortho=0.25) | 32 | 9.17 ± 1.28 | 28.7% | **7.35** | -0.0881 / -0.0912 | +0.9659 |
| Track E: Para-only (w_ortho=0.25) | 32 | 12.49 ± 1.37 | 39.0% | **7.26** | -0.1037 / -0.1066 | +0.9738 |
| Track E: Para+Geom (no Oracle, w_geom=0.5) | 32 | 18.06 ± 0.53 | 56.4% | **3.31** | +0.9640 / +0.9676 | +0.9958 |
