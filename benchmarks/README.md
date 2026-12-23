# Benchmarks, Configurações Temáticas e Scripts (`benchmarks/`)

A pasta **`benchmarks/`** concentra toda a infraestrutura de avaliação em malha fechada (`LIBERO-Goal` e `LIBERO-Spatial`), avaliação offline (`SO-100`), sondas físicas `robosuite`, profiling CUDA sincronizado e geração de figuras — mantendo dependência unidirecional sobre [`engine/latent_bridge/`](../engine/README.md).

---

## Organização das Configurações Temáticas (`benchmarks/configs/experiments/`)

Os 29 arquivos YAML foram organizados em **5 pastas temáticas** sem jargão interno de sprint (`gen_v1`, `p0_sprint`, `Track E`), todos usando o **mapa de paráfrases corrigido** e preservando o identificador original da campanha RTX 5090 no cabeçalho (`# Provenance`):

| Pasta temática | Pergunta experimental coberta | Exemplos de arquivos YAML |
| :--- | :--- | :--- |
| [`01_protocols/`](configs/experiments/01_protocols/) | Comparação dos 4 protocolos em LIBERO-Goal (`LatentBridge`, texto *zero-shot*, texto `domain_fewshot` 8B/4B e roteador discreto 3-bit) | `goal_latent_xattn_k32.yaml`, `goal_text_zeroshot_8b.yaml`, `goal_text_fewshot_8b.yaml`, `goal_discrete_router_8b.yaml` |
| [`02_compression/`](configs/experiments/02_compression/) | Curva taxa–distorção `K=32 → 8 → 4 → 2 → 1` (alinhada ao `eRank = 3,51`) | `goal_xattn_k8.yaml`, `goal_xattn_k4.yaml`, `goal_xattn_k2.yaml`, `goal_xattn_k1.yaml` |
| [`03_edge_pareto/`](configs/experiments/03_edge_pareto/) | Fronteira de Pareto: escala `8B` vs. `4B`, `Cross-Attention` vs. `MLP-Pool` e poda física *Early-Exit* (`L18`) | `goal_8b_mlp_pool_k4_dual.yaml`, `goal_4b_xattn_k32.yaml`, `goal_4b_mlp_pool_k4_early_exit_l18.yaml` |
| [`04_spatial/`](configs/experiments/04_spatial/) | Segunda suíte completa em malha fechada (`LIBERO-Spatial`, 10 sementes) | `spatial_latent_xattn_k32.yaml`, `spatial_latent_mlp_pool_k4.yaml`, `spatial_text_fewshot_8b.yaml`, `spatial_discrete_router_8b.yaml` |
| [`05_ablations/`](configs/experiments/05_ablations/) | Ablações de calibração (`w_ortho`, `w_geom`, `w_oracle`), camada única (`L18`/`L36`), cadência `R`, roteador OOD em `t=0` e avaliação offline `SO-100` | `goal_ablation_paraphrase_only_ortho.yaml`, `goal_ablation_refresh_cadence.yaml`, `goal_ablation_ood_router_xattn.yaml`, `so100_offline_eval.yaml` |

O mapeamento 1:1 completo entre cada YAML temático e o ID legado da campanha RTX 5090 está documentado em [`results/README.md`](../results/README.md).

---

## Reprodução em 3 Estágios (GPU NVIDIA)

### 1. Instalar dependências de GPU/simulador

Em GPU Blackwell (RTX 5090, `sm_120`):

```bash
bash benchmarks/scripts/setup_rtx5090.sh
```

Em cluster Slurm V100 (`sm_70`): veja [`benchmarks/scripts/setup_v100.sh`](scripts/setup_v100.sh) e [`benchmarks/scripts/slurm_v100_eval.sbatch`](scripts/slurm_v100_eval.sbatch). Para pré-carregar pesos/datasets offline em nó de login, execute `python benchmarks/scripts/stage_hf_offline.py`.

### 2. Checar ambiente e validar qualquer YAML em CPU (`--dry-run`)

```bash
latent-bridge-check --profile dev_local
latent-bridge-eval \
  --experiment benchmarks/configs/experiments/01_protocols/goal_latent_xattn_k32.yaml \
  --hardware dev_local \
  --dry-run --offline
```

### 3. Executar os 3 estágios em GPU (`cache_sender` → `train_bridge` → `eval_libero`)

```bash
EXP=benchmarks/configs/experiments/01_protocols/goal_latent_xattn_k32.yaml
HW=rtx5090_coresident

latent-bridge-cache --experiment "$EXP" --hardware "$HW" --offline
latent-bridge-train --experiment "$EXP" --hardware "$HW" --offline
latent-bridge-eval  --experiment "$EXP" --hardware "$HW" --offline
```

---

## Scripts de Profiling, Auditoria e Figuras (`benchmarks/scripts/`)

| Script | Uso principal |
| :--- | :--- |
| [`audit_paper_facts.py`](scripts/audit_paper_facts.py) | Gera `docs/paper/FACTS_AND_SPECS.md` e `audit_facts.json` em CPU a partir de `outputs/`, `checkpoints/` e `cache/`. |
| [`generate_paper_figures.py`](scripts/generate_paper_figures.py) | Gera figuras PDF/PNG (PT-BR e EN) e tabelas IEEEtran a partir dos JSONs de episódios. |
| [`generate_architecture_figure.py`](scripts/generate_architecture_figure.py) | Renderiza `fig00_architecture.png` / `.pdf` em CPU sem dados externos. |
| [`run_literature_audit_supplements.py`](scripts/run_literature_audit_supplements.py) | Calcula taxa de redirecionamento físico, auditoria de *sink* pós-Token-0, `eRank` e *bootstrap* estratificado/em *clusters*. |
| [`profile_cuda_and_audit.py`](scripts/profile_cuda_and_audit.py) | Profiling sincronizado com `torch.cuda.Event` (20 *warmup* + 200 iterações) para emissor, ponte e *chunk* motor. |
| [`audit_pretruncated_early_exit_vram.py`](scripts/audit_pretruncated_early_exit_vram.py) | Audita pico de VRAM reservada em checkpoints pré-truncados de 18 camadas (`5,88 GiB` em 4B / `10,78 GiB` em 8B, paridade `0,00e+00`). |
| [`summarize_icml_day2.py`](scripts/summarize_icml_day2.py) / [`summarize_p0_closure_sprint.py`](scripts/summarize_p0_closure_sprint.py) | Consolidadores estatísticos (Wilson 95%, McNemar exato, Holm–Bonferroni e Tango pareado). |

Para detalhes de hardware, perfis (`dev_local`, `rtx5090_coresident`, `a100_coresident`, `v100_cluster`, `t4_cached`) e `dual_pass` vs. `fused_single_pass`, consulte [`docs/TECHNICAL_CHECKPOINT.md`](../docs/TECHNICAL_CHECKPOINT.md).
