# Resultados Auditados, Figuras e Tradutor de Experimentos (`results/`)

Esta pasta reúne os relatórios finais consolidados, resumos JSON auditados e 8 figuras em português da campanha experimental executada na **NVIDIA GeForce RTX 5090 (`sm_120`)** — tudo leve (`< 2 MB`) e legível diretamente no GitHub ou via terminal com `python examples/02_explore_metrics.py`.

- **Escopo verificado:** **14.836 episódios** em malha fechada (MuJoCo / LIBERO) ao longo de **37 execuções** — **13.736 episódios (30 execuções)** na campanha principal ([`reports/icml_day2_final_report.md`](reports/icml_day2_final_report.md)) e **1.100 episódios (7 execuções)** na rodada complementar de protocolos e paráfrases corrigidas ([`reports/p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md)).
- **Fonte única auditada:** [`docs/paper/FACTS_AND_SPECS.md`](../docs/paper/FACTS_AND_SPECS.md) e [`docs/paper/audit_facts.json`](../docs/paper/audit_facts.json).
- **Protocolo estatístico:** ICs de 95% de Wilson, *bootstrap* pareado (`B = 10.000`), McNemar exato bicaudal com ajuste de Holm–Bonferroni e testes pareados de não-inferioridade de **Tango (1998)** ($\Delta_{\min,\text{NI}}$, $\alpha = 0{,}05$). *Sob $N=80$, $p \ge 0{,}05$ nunca é interpretado como equivalência exata.*

---

## Tradutor de Proveniência 1:1 (YAML Temático ↔ ID Legado da Campanha RTX 5090)

Para facilitar a leitura de orientadores, colegas e revisores, todos os arquivos de configuração foram renomeados para nomes temáticos claros em `benchmarks/configs/experiments/`. A tabela abaixo mantém rastreabilidade exata 1:1 para os nomes internos gravados nos relatórios JSON/Markdown originais:

| Pasta & YAML temático (`benchmarks/configs/experiments/`) | ID legado da execução RTX 5090 | Relatório e seção | Resultado principal verificado |
| :--- | :--- | :--- | :--- |
| [`01_protocols/goal_latent_xattn_k32.yaml`](../benchmarks/configs/experiments/01_protocols/goal_latent_xattn_k32.yaml) | `libero_goal_gen_v1` | [`icml_day2_final_report.md`](reports/icml_day2_final_report.md) §1, §4 | `82,5%` (66/80) canônico, `78,8%` (63/80) paráfrase, `0,0%` `[8,9]` |
| [`01_protocols/goal_text_zeroshot_8b.yaml`](../benchmarks/configs/experiments/01_protocols/goal_text_zeroshot_8b.yaml) | `libero_goal_10tasks_10seeds` | [`icml_day2_final_report.md`](reports/icml_day2_final_report.md) §1, §3 | Texto 8B *zero-shot*: `22,5%` (18/80) `[0..7]`, `45,0%` (9/20) `[8,9]`; Oráculo `90,0%` |
| [`01_protocols/goal_text_fewshot_8b.yaml`](../benchmarks/configs/experiments/01_protocols/goal_text_fewshot_8b.yaml) | `p0_sprint_text_fewshot_goal_8b` | [`p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md) §3 | `87,5%` `[0..7]`, `88,8%` paráfrase, `90,0%` `[8,9]` (`154,6 ms`) |
| [`01_protocols/goal_text_fewshot_4b.yaml`](../benchmarks/configs/experiments/01_protocols/goal_text_fewshot_4b.yaml) | `p0_sprint_text_fewshot_goal_4b` | [`p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md) §3 | `88,8%` `[0..7]`, `87,5%` paráfrase, `90,0%` `[8,9]` (`101,0 ms`) |
| [`01_protocols/goal_discrete_router_8b.yaml`](../benchmarks/configs/experiments/01_protocols/goal_discrete_router_8b.yaml) | `p0_sprint_discrete_router_goal_8b` | [`p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md) §2 | `87,5%` `[0..7]`, `87,5%` paráfrase, `0,0%` `[8,9]` (`43,54 ms`) |
| [`02_compression/goal_xattn_k8.yaml`](../benchmarks/configs/experiments/02_compression/goal_xattn_k8.yaml) | `libero_goal_gen_v1_k8` | [`FACTS_AND_SPECS.md`](../docs/paper/FACTS_AND_SPECS.md) §7, §9 | `82,5%` (66/80), `eRank = 3,33`, Tango $\Delta_{\min,\text{NI}} = 6{,}5\text{ pp}$ |
| [`02_compression/goal_xattn_k4.yaml`](../benchmarks/configs/experiments/02_compression/goal_xattn_k4.yaml) | `libero_goal_gen_v1_k4` | [`FACTS_AND_SPECS.md`](../docs/paper/FACTS_AND_SPECS.md) §7, §9 | `86,2%` (69/80), `78,8%` paráfrase, `7,50 KiB`, $\Delta_{\min,\text{NI}} = 3{,}4 / 9{,}1\text{ pp}$ |
| [`02_compression/goal_xattn_k2.yaml`](../benchmarks/configs/experiments/02_compression/goal_xattn_k2.yaml) | `libero_goal_gen_v1_k2` | [`FACTS_AND_SPECS.md`](../docs/paper/FACTS_AND_SPECS.md) §7, §9 | `71,2%` (57/80), falha NI (`p = 0,0225`, $\Delta_{\min,\text{NI}} = 19{,}2\text{ pp}$) |
| [`02_compression/goal_xattn_k1.yaml`](../benchmarks/configs/experiments/02_compression/goal_xattn_k1.yaml) | `libero_goal_gen_v1_k1` | [`FACTS_AND_SPECS.md`](../docs/paper/FACTS_AND_SPECS.md) §7, §9 | `66,2%` (53/80), falha NI (`p = 0,0044`, $\Delta_{\min,\text{NI}} = 25{,}3\text{ pp}$) |
| [`03_edge_pareto/goal_8b_mlp_pool_k32.yaml`](../benchmarks/configs/experiments/03_edge_pareto/goal_8b_mlp_pool_k32.yaml) | `libero_goal_gen_v1_mlp_pool` | [`icml_day2_final_report.md`](reports/icml_day2_final_report.md) §4 | `85,0%` `[0..7]`, `83,8%` paráfrase (`71,35M` parâm., `0,35 ms`) |
| [`03_edge_pareto/goal_8b_mlp_pool_k4_dual.yaml`](../benchmarks/configs/experiments/03_edge_pareto/goal_8b_mlp_pool_k4_dual.yaml) | `libero_goal_pareto_8b_mlp_k4` | [`icml_day2_final_report.md`](reports/icml_day2_final_report.md) §4 | `81,2%` `[0..7]`, `77,5%` paráfrase (`16,27M` parâm., `0,20 ms`) |
| [`03_edge_pareto/goal_8b_mlp_pool_k4_early_exit_l18.yaml`](../benchmarks/configs/experiments/03_edge_pareto/goal_8b_mlp_pool_k4_early_exit_l18.yaml) | `libero_goal_pareto_8b_mlp_k4_earlyexit` | [`icml_day2_final_report.md`](reports/icml_day2_final_report.md) §4; [`p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md) §4 | `73,8%` `[0..7]`, `76,2%` paráfrase (`21,65 ms` lento, `10,78 GiB` pré-truncada) |
| [`03_edge_pareto/goal_4b_xattn_k32.yaml`](../benchmarks/configs/experiments/03_edge_pareto/goal_4b_xattn_k32.yaml) | `libero_goal_gen_v1_qwen4b` | [`icml_day2_final_report.md`](reports/icml_day2_final_report.md) §4 | Ponte `81,2%` `[0..7]` / `80,0%` paráfrase vs. Texto 4B *zero-shot* `1,2%` (1/80) |
| [`03_edge_pareto/goal_4b_mlp_pool_k4_dual.yaml`](../benchmarks/configs/experiments/03_edge_pareto/goal_4b_mlp_pool_k4_dual.yaml) | `libero_goal_pareto_4b_mlp_k4` | [`icml_day2_final_report.md`](reports/icml_day2_final_report.md) §4 | `73,8%` `[0..7]`, `73,8%` paráfrase (`14,70M` parâm., `0,18 ms`) |
| [`03_edge_pareto/goal_4b_mlp_pool_k4_early_exit_l18.yaml`](../benchmarks/configs/experiments/03_edge_pareto/goal_4b_mlp_pool_k4_early_exit_l18.yaml) | `libero_goal_pareto_4b_mlp_k4_earlyexit` | [`icml_day2_final_report.md`](reports/icml_day2_final_report.md) §4; [`p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md) §4 | `81,2%` `[0..7]`, `77,5%` paráfrase (`13,63 ms` lento, `5,88 GiB` pré-truncada, Tango NI @`10 pp`) |
| [`04_spatial/spatial_latent_xattn_k32.yaml`](../benchmarks/configs/experiments/04_spatial/spatial_latent_xattn_k32.yaml) | `libero_spatial_gen_v1_xattn` | [`icml_day2_final_report.md`](reports/icml_day2_final_report.md) §5 | `88,8%` `[0..7]`, `85,0%` paráfrase, `0,0%` `[8,9]` vs. Texto *zero-shot* `13,8%` |
| [`04_spatial/spatial_latent_mlp_pool_k4.yaml`](../benchmarks/configs/experiments/04_spatial/spatial_latent_mlp_pool_k4.yaml) | `libero_spatial_gen_v1_mlp_k4` | [`icml_day2_final_report.md`](reports/icml_day2_final_report.md) §5 | `82,5%` `[0..7]`, `76,2%` paráfrase, `0,0%` `[8,9]` ($\Delta_{\min,\text{NI}} = 14{,}3 / 18{,}0\text{ pp}$) |
| [`04_spatial/spatial_text_fewshot_8b.yaml`](../benchmarks/configs/experiments/04_spatial/spatial_text_fewshot_8b.yaml) | `p0_sprint_text_fewshot_spatial_8b` | [`p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md) §3 | `88,8%` `[0..7]`, `71,2%` paráfrase, `85,0%` `[8,9]` (`260,0 ms`) |
| [`04_spatial/spatial_discrete_router_8b.yaml`](../benchmarks/configs/experiments/04_spatial/spatial_discrete_router_8b.yaml) | `p0_sprint_discrete_router_spatial_8b` | [`p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md) §2 | `90,0%` `[0..7]`, `88,8%` paráfrase, `0,0%` `[8,9]` (`43,76 ms`) |
| [`05_ablations/goal_ablation_warmstart_ortho.yaml`](../benchmarks/configs/experiments/05_ablations/goal_ablation_warmstart_ortho.yaml) | `p0_sprint_baseline_10seeds_para_fixed` | [`p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md) §1 | `77,5%` canônico, `61,3%` (49/80) paráfrase corrigida |
| [`05_ablations/goal_ablation_scratch_ortho.yaml`](../benchmarks/configs/experiments/05_ablations/goal_ablation_scratch_ortho.yaml) | `p0_sprint_k32_scratch_para_fixed` | [`p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md) §1 | `80,0%` canônico, `72,5%` (58/80) paráfrase corrigida |
| [`05_ablations/goal_ablation_paraphrase_only_ortho.yaml`](../benchmarks/configs/experiments/05_ablations/goal_ablation_paraphrase_only_ortho.yaml) | `libero_goal_ablation_para_only_ortho` | [`p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md) §1 | `78,8%` canônico, `78,8%` paráfrase (`+17,5 pp` vs. baseline, `p_Holm = 0,0103`) |
| [`05_ablations/goal_ablation_paraphrase_geom_no_oracle.yaml`](../benchmarks/configs/experiments/05_ablations/goal_ablation_paraphrase_geom_no_oracle.yaml) | `libero_goal_ablation_para_geom_no_oracle` | [`p0_closure_sprint_report.md`](reports/p0_closure_sprint_report.md) §1 | `75,0%` canônico, `70,0%` paráfrase (migra cosseno inter-tarefa para `+0,964`) |
| [`05_ablations/goal_ablation_layer18_only.yaml`](../benchmarks/configs/experiments/05_ablations/goal_ablation_layer18_only.yaml) | `libero_goal_gen_v1_layer18_only` | [`FACTS_AND_SPECS.md`](../docs/paper/FACTS_AND_SPECS.md) §1.2 | Apenas camada intermediária `L18` (`layer0_only`, `alpha = 0,5918`) |
| [`05_ablations/goal_ablation_layer36_only.yaml`](../benchmarks/configs/experiments/05_ablations/goal_ablation_layer36_only.yaml) | `libero_goal_gen_v1_layer36_only` | [`FACTS_AND_SPECS.md`](../docs/paper/FACTS_AND_SPECS.md) §1.2 | Apenas camada final `L36` (`layer1_only`, `alpha = 0,5861`) |
| [`05_ablations/goal_ablation_refresh_cadence.yaml`](../benchmarks/configs/experiments/05_ablations/goal_ablation_refresh_cadence.yaml) | `libero_goal_gen_v1_refresh_curve` | [`FACTS_AND_SPECS.md`](../docs/paper/FACTS_AND_SPECS.md) §5.3 | Curva de cadência `R in {10, 20, 50, static_t0}` (`R=50`: `83,8%` vs. `82,5%`, `p = 1,0`) |
| [`05_ablations/goal_ablation_ood_router_xattn.yaml`](../benchmarks/configs/experiments/05_ablations/goal_ablation_ood_router_xattn.yaml) / [`goal_ablation_ood_router_mlp_pool.yaml`](../benchmarks/configs/experiments/05_ablations/goal_ablation_ood_router_mlp_pool.yaml) | `libero_goal_hybrid_router` / `_mlp_pool` | [`icml_day2_final_report.md`](reports/icml_day2_final_report.md) §3 | Resultado negativo honesto: roteador OOD em `t=0` obtém `AUROC = 0,465`, `TPR = 0,0%` |
| [`05_ablations/so100_offline_eval.yaml`](../benchmarks/configs/experiments/05_ablations/so100_offline_eval.yaml) | `so100_v3b_offline` | [`docs/TECHNICAL_CHECKPOINT.md`](../docs/TECHNICAL_CHECKPOINT.md) | Avaliação offline isolada (`lerobot/svla_so100_pickplace` + `stacking`) |

### Outros Arquivos Auditados em `results/reports/`

- [`reports/cuda_profiling_summary.json`](reports/cuda_profiling_summary.json) — Latências sincronizadas (`torch.cuda.Event`), P95/P99 e VRAM alocada/reservada por perfil.
- [`reports/reproducibility_manifest.json`](reports/reproducibility_manifest.json) — Versões exatas (`RTX 5090`, CUDA `12.8`, PyTorch `2.11.0`, Transformers `5.22.2`, LeRobot `0.7.1`, LIBERO `0.1.6`) e contabilidade das 30 execuções principais.
- [`reports/forensic_audit.json`](reports/forensic_audit.json) — Auditoria episódio a episódio de `learned_null` (`2/80`) e da variação estocástica de `text_comm` em `[8, 9]` (`9/20` vs. `8/20`).
- [`reports/literature_audit_supplements.md`](reports/literature_audit_supplements.md) — Taxa de redirecionamento físico sob latente trocado (`30/30`), auditoria de *attention sink* pós-Token-0, `eRank` e *bootstrap* estratificado/em *clusters* de tarefa.

---

## Galeria de Figuras

### 1. Arquitetura Hierárquica e Injeção Protegida `dual_pass`
![Arquitetura hierárquica com modelos congelados, ponte latente e injeção dual_pass](figures/fig00_architecture.png)
*Fluxo ponta a ponta entre Qwen3-VL congelado (`L18`/`L36` sem Token 0), a ponte leve (`XAttn` ou `MLP-Pool`) e o `ProtectedSmolVLALatentWrapper` sobre o SmolVLA congelado. Em $\alpha = 0$, a saída motora é bit-idêntica ao modelo original (`max_abs_diff = 0.000e+00`).*

### 2. Comparação Mestre em LIBERO-Goal e LIBERO-Spatial
![Comparação mestre em malha fechada nas duas suítes](figures/fig01_master_dual_suite_comparison.png)
*Taxas de sucesso em 10 sementes (IC 95% de Wilson) para controles causais, texto zero-shot, pontes latentes (`XAttn K=32` e `MLP-Pool K=4`) e Oráculo em tarefas calibradas `[0..7]` e não calibradas `[8, 9]`.*

### 3. Curva Taxa–Distorção de Compressão (`K=32 → 1`)
![Curva taxa-distorção de compressão do gargalo latente](figures/fig03_rate_distortion_compression.png)
*Sucesso em LIBERO-Goal `[0..7]` conforme `K` reduz de `32` (`60,00 KiB`) até `1` (`1,88 KiB`). O joelho em `K=4` (`7,50 KiB`, 8×) reflete o posto efetivo entre tarefas (`eRank = 3,51`).*

### 4. Fronteira de Pareto: Latência, Acurácia e VRAM
![Fronteira de Pareto latência-acurácia-VRAM](figures/fig04_pareto_latency_accuracy_vram.png)
*Relação entre latência do estágio lento, taxa de sucesso e VRAM em LIBERO-Goal comparando escalas `8B` vs. `4B`, `XAttn` vs. `MLP-Pool` e saída antecipada física (`L18`).*

### 5. Ablação de Calibração e Geometria Latente
![Ablação dos ingredientes de calibração e geometria](figures/fig06_calibration_ablation_and_geometry.png)
*Efeito de paráfrases de treino, preservação geométrica (`w_geom = 0,5`) e destilação do oráculo (`w_oracle = 1,0`) sob o mapa de paráfrases corrigido, deslocando o cosseno inter-tarefa de `-0,107` para `+0,959` (`eRank = 3,51`).*

### 6. Distribuição de Latência CUDA e Cauda P99
![Distribuições de latência CUDA e caudas P99](figures/fig05_cuda_latency_distributions_and_tails.png)
*Distribuições medidas com eventos CUDA sincronizados (`torch.cuda.Event`), contrastando o *prefill* de passe único com a cauda autorregressiva da decodificação textual.*

### 7. Sondas Físicas `robosuite` e Diagnóstico de Falhas
![Sondas físicas robosuite e diagnóstico de falhas](figures/fig09_physical_probes_and_failure_diagnostics.png)
*Evidência física direta no simulador: sob latente trocado em LIBERO-Goal, `30/30` episódios nos alvos `{0, 5, 7}` exibem redirecionamento físico direcional (`0/100` conclusões BDDL completas).*

### 8. Limites Estruturais: Tarefas Não Calibradas e Roteamento OOD
![Limites estruturais em tarefas não calibradas e roteamento OOD](figures/fig10_structural_limits_zeroshot_and_ood.png)
*As duas fronteiras negativas centrais: `0/20` das pontes latentes nas tarefas fora da calibração `[8, 9]` e falha do roteador OOD ingênuo em `t=0` (`AUROC = 0,465`).*
