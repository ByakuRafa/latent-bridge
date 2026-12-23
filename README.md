# `latent-bridge` — Comunicação Latente Contínua entre Qwen3-VL e SmolVLA Congelados

Este repositório implementa, testa e audita uma interface latente contínua em domínio fechado que conecta um planejador multimodal lento (**System 2**: `Qwen3-VL-8B` / `4B` congelado) a uma política visomotora rápida (**System 1**: `SmolVLA` congelado), evitando a decodificação textual autorregressiva. Em vez de alterar pesos dos modelos fundacionais, uma ponte leve (`12,05M–16,27M` parâmetros) comprime estados ocultos intermediários em poucos tokens contínuos e os injeta com garantia exata de não-regressão em $\alpha = 0$ (`max_abs_diff = 0.000e+00`). Os resultados experimentais foram auditados em **14.836 episódios em malha fechada** (37 execuções) na `NVIDIA GeForce RTX 5090` sobre `LIBERO-Goal` e `LIBERO-Spatial`.

```mermaid
flowchart TB
    subgraph T["Fluxo tradicional por texto"]
        direction LR
        T1["Qwen3-VL<br/>(congelado)"] -->|"decodificação<br/>token a token"| T2["Subtarefa em<br/>texto discreto"] -->|"re-tokenização"| T3["SmolVLA<br/>(congelado)"]
    end
    subgraph L["Fluxo via LatentBridge (este projeto)"]
        direction LR
        L1["Qwen3-VL (36 ou 18 cam.)<br/>prefill único, sem Token 0"] --> L2["LatentBridge<br/>K=4 tokens (7,50 KiB)"] -->|"injeção protegida<br/>dual_pass (α)"| L3["SmolVLA<br/>(congelado)"]
    end
```

---

## Teste em 60 Segundos (Apenas CPU — Sem GPU, Sem MuJoCo, Sem Downloads)

Você pode instalar o núcleo do projeto e testar a ponte ao vivo em qualquer notebook comum em menos de um minuto:

```bash
git clone <URL_DO_REPOSITORIO> latent-bridge
cd latent-bridge
make setup      # instala engine/ + benchmarks/ em modo editável com extras [dev]
make demo       # executa Cross-Attention vs. MLP-Pool, K=32->4, contratos e prova α=0 (0.000e+00)
make test       # executa toda a suíte unitária offline em CPU (110+ testes)
```

O comando `make demo` roda [`examples/01_bridge_quickstart.py`](examples/01_bridge_quickstart.py) (comparando `Cross-Attention` e `MLP-Pool`, compressão `K=32 → 4`, validações `fail-closed` do `LatentMessage`, invariância exata em $\alpha = 0$ no `ProtectedSmolVLALatentWrapper` e um ciclo de controle de dupla taxa) seguido por [`examples/02_explore_metrics.py`](examples/02_explore_metrics.py) (que exibe as tabelas auditadas da campanha RTX 5090 direto no terminal).

---

## Principais Resultados (Síntese Honesta dos 4 Protocolos)

Avaliação em malha fechada em **10 sementes por tarefa** (ICs de 95% de Wilson, McNemar exato com Holm–Bonferroni e testes pareados de não-inferioridade de Tango em [`results/README.md`](results/README.md) e [`docs/paper/FACTS_AND_SPECS.md`](docs/paper/FACTS_AND_SPECS.md)). As tarefas `[0..7]` são **calibradas**; `[8, 9]` permanecem **fora da calibração** (zero vazamento verificado) para medir generalização *zero-shot*.

| Protocolo (emissor `8B`, salvo indicação) | Goal `[0..7]` | Goal `[8, 9]` | Spatial `[0..7]` | Spatial `[8, 9]` | Estágio lento (médio / P99) | VRAM de pico (reservada) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot Text** (`goal_aligned`, 0 parâm.) | `22,5%` (18/80) | **`45,0%`** (9/20) | `13,8%` (11/80) | `0,0%` (0/20) | `88,22 / 90,88 ms` | `17,39 GiB` |
| **Domain-Fewshot Text** (0 parâm. treinados) | `87,5%` (70/80) | **`90,0%`** (18/20) | `88,8%` (71/80) | **`85,0%`** (17/20) | `154,6 / 173,2 ms` *(Goal)*<br/>`260,0 / 300,5 ms` *(Spatial)* | `17,39 GiB` |
| **Roteador Discreto 3-bit** (linear, 8 classes) | `87,5%` (70/80) | `0,0%` (0/20) | **`90,0%`** (72/80) | `0,0%` (0/20) | `43,54 ms` *(Goal)*<br/>`43,76 ms` *(Spatial)* | `17,39 GiB` |
| **`LatentBridge` `8B` XAttn `K=32`** (`60,00 KiB`) | `82,5%` (66/80) | `0,0%` (0/20) | `88,8%` (71/80) | `0,0%` (0/20) | `35,96 / 38,19 ms` | `17,39 GiB` |
| **`LatentBridge` `8B` XAttn `K=4`** (`7,50 KiB`) | `86,2%` (69/80) | `0,0%` (0/20) | — *(`8B` MLP-Pool `K=4`: `82,5%`)* | `0,0%` (0/20) | `35,91 / 38,19 ms` | `17,39 GiB` |
| **`LatentBridge` `4B` MLP-Pool `K=4` Early-Exit (`L18`)** | `81,2%` (65/80) | `0,0%` (0/20) | — | — | **`13,63 / 13,95 ms`** | **`5,88 GiB`** *(pré-truncada; `8B`: `10,78 GiB`)* |
| *Oráculo Textual `SmolVLA` ($\alpha = 0$)* | *`90,0%` (72/80)* | *`90,0%` (18/20)* | *`86,2%` (69/80)* | *`80,0%` (16/20)* | — | *Apenas SmolVLA* |

**O que os dados mostram com transparência:**

- **Fronteira clara entre domínio fechado e vocabulário aberto:** a comunicação latente **não** substitui texto em tarefas nunca calibradas. Nas tarefas fora da calibração `[8, 9]`, todas as pontes latentes e o roteador discreto 3-bit ficam em **`0,0% (0/20)`**, enquanto o texto `domain_fewshot` generaliza (`90,0%` Goal, `85,0%` Spatial) ao custo de decodificação autorregressiva muito mais lenta (`154,6–260,0 ms` vs. `13,63 ms` no `4B MLP-Pool K=4 Early-Exit (L18)`). Em `Qwen3-VL-4B` *zero-shot*, o texto colapsa para `1,2% (1/80)`, enquanto a ponte `4B` mantém `81,2%`.
- **Causalidade, compressão (`eRank = 3,51`) e não-inferioridade rigorosa:** 4 controles negativos comprovam transferência causal (`0/80` em ambíguo, ruído `norm_matched` e latente trocado em Goal; **`30/30`** episódios com redirecionamento físico direcional nas sondas `robosuite` vs. `0/100` conclusões BDDL completas). Como $N=80$ não autoriza inferir equivalência a partir de $p \ge 0{,}05$, avaliamos não-inferioridade pareada pelo teste escore de Tango ($\alpha = 0{,}05$, margem `10 pp`): `K=4` ($\Delta_{\min,\text{NI}} = 3{,}4\text{ pp}$ canônico / `9,1 pp` paráfrase) e `4B MLP-Pool K=4 Early-Exit (L18)` ($\Delta_{\min,\text{NI}} = 7{,}5\text{ pp}$ / `9,7 pp`) passam a margem em LIBERO-Goal, enquanto `K=2` (`71,2%`) e `K=1` (`66,2%`) degradam significativamente abaixo do posto efetivo entre tarefas (`eRank = 3,51`).
- **Teto ponta a ponta e honestidade de VRAM:** a aceleração de **`6,47×`** (`88,22 → 13,63 ms`) ocorre no **estágio lento**. Em malha fechada sob `R=50`, o ganho ponta a ponta em throughput GPU é de **`1,154×` (`+15,4%`)** (`89,6 → 103,4 Hz`), porque 5 *chunks* motores do SmolVLA (`5 × ~94 ms` em `dual_pass`) dominam o ciclo e o simulador opera a **20 Hz** fixos. Para `Early-Exit (L18)`, a redução efetiva do pico de VRAM reservada (`9,18 → 5,88 GiB` em 4B; `17,25 → 10,78 GiB` em 8B) exige serialização pré-truncada nas 18 primeiras camadas (paridade exata `0,00e+00`).

![Comparação mestre em LIBERO-Goal e LIBERO-Spatial](results/figures/fig01_master_dual_suite_comparison.png)

![Fronteira de Pareto: latência, acurácia e VRAM](results/figures/fig04_pareto_latency_accuracy_vram.png)

### Vídeos de Demonstração (Simulador MuJoCo)

Para manter o repositório Git leve (`< 6 MB`), os **5 vídeos MP4 anotados** são distribuídos como anexos da GitHub Release `v1.0-results`:

| Tarefa | Arquivo (Release `v1.0-results`) | O que o vídeo demonstra |
| :--- | :--- | :--- |
| **Task 0** *(calibrada)* | `demo_seen_task0_2x2.mp4` | Comparação 2×2 abrindo a gaveta do meio sob controles negativos e ponte latente. |
| **Task 3** *(calibrada)* | `debug_task3_two_stage_1x2.mp4` | Tarefa em dois estágios (*abrir gaveta superior e colocar tigela dentro*). |
| **Task 6** *(calibrada)* | `debug_task6_cream_cheese_1x3.mp4` | Diagnóstico comparativo (1×3) colocando o *cream cheese* na tigela. |
| **Task 8** *(não calibrada)* | `demo_complementarity_task8_1x3.mp4` | Complementaridade/fronteira negativa: texto *zero-shot* acerta (`9/10`), ponte latente falha (`0/10`). |
| **Task 9** *(não calibrada)* | `debug_task9_wine_rack_1x3.mp4` | Diagnóstico (1×3) na tarefa não calibrada da garrafa de vinho no suporte. |

---

## Arquitetura em 3 Pilares

```text
latent-bridge/
├── README.md                  # Porta de entrada, síntese dos 4 protocolos e quickstart
├── Makefile                   # Atalhos de DX: setup, demo, test, lint, figures, audit
├── pyproject.toml             # Empacotamento duplo (latent_bridge + latent_bridge_bench)
├── examples/                  # Pilar 1: demonstração interativa 100% CPU (< 5 s)
│   ├── 01_bridge_quickstart.py
│   └── 02_explore_metrics.py
├── results/                   # Pilar 1: relatórios auditados, figuras PT-BR e tradutor 1:1
│   ├── README.md
│   ├── figures/               # 8 figuras PNG prontas para visualização no GitHub
│   └── reports/               # Relatórios consolidados e resumos JSON leves
├── engine/                    # Pilar 2: biblioteca central desacoplada de LIBERO/MuJoCo
│   ├── README.md
│   └── latent_bridge/         # bridges, agents, controllers, training, core, data, runtime
├── benchmarks/                # Pilar 3: pipelines LIBERO/SO-100, YAMLs temáticos e scripts
│   ├── README.md
│   ├── latent_bridge_bench/   # data, evaluation, pipelines, runtime/mujoco, cli
│   ├── configs/               # paths.yaml, hardware/ e experiments/{01..05}/
│   └── scripts/               # setup GPU/Slurm, profiling CUDA, auditoria e figuras
├── docs/                      # HOW_IT_WORKS.md, TECHNICAL_CHECKPOINT.md e docs/paper/
└── tests/                     # Pilar 3: suíte unitária CPU (tests/unit/) + GPU (tests/gpu/)
```

### Para onde ir agora?

- **Entender os 5 mecanismos técnicos no código:** [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md)
- **Usar apenas a biblioteca central (`latent_bridge`):** [`engine/README.md`](engine/README.md)
- **Explorar figuras, relatórios e o tradutor de experimentos:** [`results/README.md`](results/README.md)
- **Reproduzir os 3 estágios em GPU (LIBERO-Goal / Spatial / Slurm):** [`benchmarks/README.md`](benchmarks/README.md)
- **Consultar a fonte única de verdade e o manuscrito PT-BR:** [`docs/paper/FACTS_AND_SPECS.md`](docs/paper/FACTS_AND_SPECS.md) e [`docs/paper/manuscript_pt.md`](docs/paper/manuscript_pt.md)
