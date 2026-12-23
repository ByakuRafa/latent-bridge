# Checkpoint Científico e Técnico — Comunicação Latente Cross-Family VLM $\rightarrow$ VLA (`latent-bridge`)

**Data do Checkpoint:** 13 de dezembro de 2026  
**Plataforma de Referência:** Workstation NVIDIA RTX 5090 (Blackwell `sm_120`, 32 GB VRAM, `coresident_bf16`, CUDA 12.8 / PyTorch `2.11.0+cu128`)  
**Repositório / Pacote:** `latent-bridge` (`engine/latent_bridge/`)

---

## 1. Resumo Executivo e Tese Central

Arquiteturas hierárquicas de controle corporificado (*Vision-Language-Action*, VLA) dividem a cognição robótica em um planejador multimodal lento (**System 2**) e uma política sensório-motora rápida (**System 1**). Na abordagem convencional baseada em linguagem natural (*text communication*, `text_comm`), o System 2 decodifica autoregressivamente subtarefas em texto discreto, que precisam ser retokenizadas e reprocessadas pelo System 1. Esse gargalo introduz latência sequencial de geração, perda de densidade representacional e sensibilidade severa à discrepância de vocabulário entre modelos pré-treinados de famílias distintas.

Este checkpoint consolida os resultados experimentais verificados na GPU **RTX 5090 (`sm_120`)** acoplando dois modelos fundacionais **100% congelados** de famílias heterogêneas:

- **Sender (System 2, congelado, `bfloat16`):** `Qwen/Qwen3-VL-8B-Instruct` ($d_{\text{in}} = 4096$, 36 camadas).
- **Adaptador Treinável (`float32`):** `LatentBridge` (`13.624.259` parâmetros na configuração padrão $K=32$, `13.607.875` em $K=16$ e `13.599.683` em $K=8$).
- **Receiver (System 1, congelado, `bfloat16`):** `lerobot/smolvla_libero` ($d_{\text{vlm}} = 960$, `0` parâmetros treináveis), encapsulado por `ProtectedSmolVLALatentWrapper`.

### Tese Central: Superioridade Condicional da Comunicação Latente

Os experimentos controlados em malha fechada no simulador físico MuJoCo (`LIBERO-Goal`, 10 tarefas, **900 episódios** no benchmark principal de 10 *seeds* + **450 episódios** nas ablações de largura de banda) sustentam uma **tese de superioridade condicional**, com fronteiras empíricas claras e honestas:

1. **Nas tarefas calibradas (`Seen [0..7]`, 80 episódios/condição):** o canal latente (`latent_bridge_correct`, $K=32$) atinge **`77,5%` (62/80)** de sucesso (`86,1%` do teto oráculo textual `vla_oracle_text = 90,0%`), superando em **`+55,0` pontos percentuais** a comunicação textual justa alinhada ao objetivo (`text_comm` estilo `goal_aligned` = **`22,5%`**, 18/80), enquanto todos os 4 controles negativos (`vla_alone_ambiguous`, `learned_null`, `norm_matched_noise` e `latent_bridge_swapped`) registram **`0,0%` (0/400)** com `100%` de cobertura das sondas físicas de cena.
2. **Eficiência temporal e de banda:** a substituição da geração autoregressiva de texto por um único *prefill* sem decodificação (`use_cache=False`) reduz o ciclo lento de `118,621 ms` para `37,593 ms` (**`3,16×` de aceleração**), sustentando uma taxa efetiva de **`105,88 Hz`** em malha fechada. Além disso, a compressão extrema de largura de banda até **`K=8`** (**`15,36 KB`** por ciclo em `bfloat16`) preserva integralmente os **`83,3%` (20/24)** nas tarefas vistas obtido por $K=32$ (`61,44 KB`), mesmo treinando do zero (*from scratch*).
3. **Fronteira complementar (generalização *zero-shot* em tarefas inéditas `[8, 9]`):** em tarefas cujas trajetórias e estados nunca integraram o conjunto de calibração da ponte, o canal textual `goal_aligned` atinge **`45,0%` (9/20)** (`90%` na Tarefa 8) enquanto o `LatentBridge` permanece em **`0,0%` (0/20)** — demonstrando que a comunicação latente aprende um mapeamento altamente eficiente específico ao *manifold* calibrado do receptor, ao passo que a linguagem discreta preserva composição simbólica *zero-shot* fora da distribuição de calibração.

---

## 2. Arquitetura Técnica e Contratos de Tensor

### 2.1 System 2 Sender (`Qwen3VLSender`)

Implementado em [`engine/latent_bridge/agents/qwen3_sender.py`](../engine/latent_bridge/agents/qwen3_sender.py), o módulo `Qwen3VLSender` opera em `torch.bfloat16` (`requires_grad_(False)` e verificação fail-closed contra quantização 4-bit/8-bit/AWQ/GPTQ):

- **Entrada multimodal:** imagem atual da câmera `agentview` (`256×256` RGB) + *prompt* de sistema (`DEFAULT_LIBERO_SYSTEM_PROMPT`) + *prompt* formatado por `format_libero_slow_prompt(task_goal)`.
- **Extração de camadas duplas e remoção de *Token-0*:** realiza um único passo *forward* sem KV-cache (`output_hidden_states=True, use_cache=False` no modo `hidden_states`, ou via `forward_hooks` em módulos `layers[idx - 1]` / `final_norm` para menor pico de VRAM). Extraem-se as camadas **`[18, 36]`** ($d_{\text{in}} = 4096$). Como o token de índice 0 (`<|im_start|>`) atua como *attention sink* com norma atípica extrema, aplica-se `token0_policy="drop_first_valid_token"`, descartando o primeiro token válido (`[1:, :]`) antes do empacotamento.
- **Contrato de saída:** `Qwen3ExtractionResult` com tensor `sender_states` de forma `[B, 2, S, 4096]` (truncado em `max_seq_len = 640`) e máscara booleana `sender_valid_mask` `[B, S]`. Para o cache em disco (`ShardedSenderCacheWriter`), os estados por amostra `[2, S_i, 4096]` são armazenados em *shards* `.pt` (`bfloat16`) protegidos por `SenderCacheManifest`.

### 2.2 Gargalo Treinável (`LatentBridge`)

Definido em [`engine/latent_bridge/bridges/hierarchical.py`](../engine/latent_bridge/bridges/hierarchical.py), o módulo `LatentBridge` executa integralmente em **`torch.float32`** com **`state_dict` estrito de 25 chaves** (`EXPECTED_BRIDGE_STATE_DICT_KEYS`):

1. **Misturador convexo de camadas:** `layer_logits` ($\ell \in \mathbb{R}^2$) gera pesos normalizados $w = \text{softmax}(\ell)$, produzindo $X = w_0 H^{(18)} + w_1 H^{(36)} \in \mathbb{R}^{B \times S \times 4096}$.
2. **Projeção de entrada:** `LayerNorm(4096)` $\rightarrow$ `Linear(4096, 1024)` gera as chaves/valores $KV \in \mathbb{R}^{B \times S \times 1024}$.
3. **Compressor por *Cross-Attention* Pre-LN:** $K$ *queries* aprendidas $Q_0 \in \mathbb{R}^{1 \times K \times 1024}$ (`nn.Parameter` inicializado $\mathcal{N}(0, 0{,}02^2)$) atendem a $KV$ via `nn.MultiheadAttention(embed_dim=1024, num_heads=8, dropout=0.1)` respeitando `key_padding_mask = ~sender_valid_mask`, seguido de bloco FFN residual (`LayerNorm(1024)` $\rightarrow$ `Linear(1024, 2048)` $\rightarrow$ `GELU` $\rightarrow$ `Dropout(0.1)` $\rightarrow$ `Linear(2048, 1024)`).
4. **Projeção e alinhamento de norma $L_2$:** `LayerNorm(1024)` $\rightarrow$ `Linear(1024, 960)` $\rightarrow$ normalização unitária $L_2$ (`eps=1e-6`) multiplicada pelo escalar aprendível `gamma`:
   $$Z = \gamma \cdot \frac{Z_{\text{raw}}}{\max(\|Z_{\text{raw}}\|_2,\, 10^{-6})} \in \mathbb{R}^{B \times K \times 960}$$

| Variante ($K$) | Parâmetros (`float32`) | Payload em `bfloat16` | Redução vs. $K=32$ |
| :--- | ---: | ---: | ---: |
| `K = 32` (padrão) | `13.624.259` | `61,44 KB` (`61.440 B`) | `1,0×` |
| `K = 16` | `13.607.875` | `30,72 KB` (`30.720 B`) | `2,0×` |
| `K = 8` | `13.599.683` | `15,36 KB` (`15.360 B`) | `4,0×` |
| `K = 4` (planejado) | `13.595.587` | `7,68 KB` (`7.680 B`) | `8,0×` |
| `K = 2` (planejado) | `13.593.539` | `3,84 KB` (`3.840 B`) | `16,0×` |
| `K = 1` (planejado) | `13.592.515` | `1,92 KB` (`1.920 B`) | `32,0×` |

### 2.3 System 1 Receiver (`ProtectedSmolVLALatentWrapper`)

Implementado em [`engine/latent_bridge/agents/smolvla_wrapper.py`](../engine/latent_bridge/agents/smolvla_wrapper.py), o invólucro congela integralmente `lerobot/smolvla_libero` (`0` parâmetros treináveis, `d_vlm = 960`, `chunk_size = 50`, `action_dim = 7`, `state_dim = 8`, `tokenizer_max_length` do processador):

- **Contrato de entrada latente (`prepare_latent_payload`):** valida rank 3 `[B, K, 960]`, finitude (`torch.isfinite`) e converte para o dispositivo/dtype do receptor (`bfloat16`), aplicando escala $\sqrt{d_{\text{vlm}}} = \sqrt{960} \approx 30{,}9839$ antes da injeção nas camadas `0..15` do tronco VLM.
- **Pré-processamento visual (`flip_images=True`):** validado funcionalmente via `verify_flip_images_behavior`, garantindo rotação de $180^\circ$ consistente com as convenções de câmera da política pré-treinada `lerobot/smolvla_libero`.
- **Proteção contra *API drift* (`verify_cross_attn_signature`):** inspeciona dinamicamente a assinatura de `vlm_with_expert.forward_cross_attn_layer` antes do *monkey-patch* escopado em `_scoped_gated_expert_cross_attn`.

### 2.4 Contratos de Integridade e Manifestos *Fail-Closed*

Todos os artefatos pesados persistidos em disco (`ShardedSenderCacheWriter` e `save_checkpoint_atomic`) gravam manifestos versionados (`schema_version = "1.0.0"` em [`engine/latent_bridge/core/manifests.py`](../engine/latent_bridge/core/manifests.py)). O carregamento recusa automaticamente (*fail-closed*) qualquer incompatibilidade entre `sender_dtype` / `receiver_dtype` (`fp16` vs. `bf16`), `extracted_layers`, `drop_token0`, `token0_policy`, IDs/revisões de modelos, `split_fingerprint` (hash SHA-256 de 16 caracteres hexadecimais determinístico dos episódios) ou `gpu_arch` (em comparações de latência).

---

## 3. Formulação Matemática

### 3.1 Isolamento Assimétrico 2D e Portão Anti-Diluição $\alpha$

Seja $\text{VL}$ o conjunto de tokens visuais e do *prompt* local (`"\n"` na condição ambígua), $\text{st}$ o token de estado proprioceptivo e $Z$ os $K$ tokens latentes escalados por $\sqrt{d_{\text{vlm}}}$. Em cada camada $\ell \in \{0, \dots, 15\}$ do tronco VLM do receptor:

1. **Invariância estrita dos tokens $\text{VL}$:** a máscara 2D bloqueia qualquer atenção de $\text{VL}$ para $\text{st}$ ou $Z$ ($M_{\text{VL} \rightarrow Z} = 0$). Assim, as projeções $(K_{\text{VL}}^{(\ell)}, V_{\text{VL}}^{(\ell)})$ permanecem **bit-idênticas** às do `SmolVLA` não modificado ($\max |\Delta KV_{\text{VL}}| = 0{,}0$) e independentes de $Z$ e $\alpha$, permitindo pré-computar `vl_cache` uma única vez na calibração (`precompute_frozen_vl_prefix`).
2. **Atualização dos tokens latentes $Z$:** $Z$ atende a $[\text{VL}, Z]$ com máscara `z_att_mask` (respeitando preenchimento de $\text{VL}$), gerando pares $(K_Z^{(\ell)}, V_Z^{(\ell)})$ por camada.
3. **Mistura convexa *Dual-Pass* no estado $\text{st}$ e no *Action Expert*:** definindo $\alpha \in [\alpha_{\min}, \alpha_{\max}]$ (parametrizado via `AlphaGate`: $\alpha = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min})\,\sigma(\text{logit}_\alpha)$), a atenção nos tokens de estado $\text{st}$ e em cada bloco de *cross-attention* do *Action Expert* durante a integração de Euler (10 passos) combina duas saídas de atenção independentes:
   $$A_{\text{st}}^{\text{final}} = (1 - \alpha)\, \text{Attn}\!\big(Q_{\text{st}}, [K_{\text{nat}}, V_{\text{nat}}]\big) + \alpha\, \text{Attn}\!\big(Q_{\text{st}}, [K_{\text{nat}} \Vert K_Z,\, V_{\text{nat}} \Vert V_Z]\big)$$
   $$A_{\text{exp}}^{\text{final}} = (1 - \alpha)\, A_{\text{exp}}^{\text{nat}} + \alpha\, A_{\text{exp}}^{+Z}$$
   onde $K_{\text{nat}} = [K_{\text{VL}} \Vert K_{\text{st}}]$.

**Propriedade exata de não-regressão ($\alpha = 0$):** quando $\alpha = 0{,}0$, o termo multiplicado por $\alpha$ anula-se exatamente (com retorno antecipado no bloco *expert* quando `alpha_scalar == 0.0` e sem gradiente), garantindo desvio máximo absoluto `max_abs_diff = 0.0` em relação ao `SmolVLA` original.

### 3.2 Por que `dual_pass` é o Padrão Científico (`dual_pass` vs. `fused_single_pass`)

Investigou-se a otimização `fused_single_pass` (`inputs_embeds[0] is None` e $\alpha > 0$), que calcula apenas a passagem concatenada $\text{Attn}(Q_{\text{exp}}, [K_{\text{nat}} \Vert K_Z], [V_{\text{nat}} \Vert V_Z])$ evitando a segunda chamada `orig_fn` no *Action Expert*. Embora fisicamente plausível à primeira vista, **a passagem única concatenada não é algebricamente equivalente à combinação convexa de dois *softmax* para $\alpha > 0$**:
$$(1 - \alpha)\,\text{softmax}\!\left(\frac{Q K_{\text{nat}}^\top}{\sqrt{d_h}}\right) V_{\text{nat}} + \alpha\,\text{softmax}\!\left(\frac{Q [K_{\text{nat}} \Vert K_Z]^\top}{\sqrt{d_h}}\right)\begin{bmatrix} V_{\text{nat}} \\ V_Z \end{bmatrix} \neq \text{softmax}\!\left(\frac{Q [K_{\text{nat}} \Vert K_Z]^\top}{\sqrt{d_h}}\right)\begin{bmatrix} V_{\text{nat}} \\ V_Z \end{bmatrix}$$

Isso foi quantificado empiricamente na **RTX 5090 (`sm_120`, `bfloat16`)** por `run_gating_benchmark`:

| $\alpha$ | `dual_pass` (ms) | `fused_single_pass` (ms) | *Speedup* | `max_abs_diff` | `mean_abs_diff` | VRAM Pico (MB) | Paridade |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `0.00` | `76.01 ± 0.19` | `76.27 ± 0.16` | `1.00×` | `0.0000` | `0.0000` | `925.23` | **PASS** (exato vs. `vla_alone`) |
| `0.35` | `95.86 ± 0.51` | `77.40 ± 0.73` | `1.24×` | `1.2025` | `0.2085` | `925.23` | **FAIL** (divergência algébrica) |

**Decisão de engenharia:** manter `"dual_pass"` como padrão obrigatório em `SmolVLAWrapperConfig`, preservando rigor matemático e consistência entre calibração e inferência.

### 3.3 Função Objetivo de Calibração por *Flow Matching* e `learned_null_z`

Em [`engine/latent_bridge/training/flow_calibration.py`](../engine/latent_bridge/training/flow_calibration.py), para cada microbatch balanceado por tarefa (com permutação *derangement* `swap_idx` garantindo troca estrita entre tarefas distintas), computa-se o erro de *flow matching* sob o mesmo par $(\epsilon, t)$ para o latente pareado ($\mathcal{L}_{\text{FM}}^{\text{matched}}$), latente trocado ($\mathcal{L}_{\text{FM}}^{\text{swapped}}$) e piso sem latente com $\alpha = 0$ ($\mathcal{L}_{\text{FM}}^{\text{floor}}$):

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{FM}}^{\text{matched}} + \lambda_{\text{margin}}\Big(\mathcal{L}_{\text{sep\_margin}} + \lambda_{\text{floor}}\,\mathcal{L}_{\text{sep\_floor}}\Big) + \lambda_{\text{ortho}}\,\mathcal{L}_{\text{ortho}} + \lambda_{\text{L16}}\,\mathcal{L}_{\text{L16}}$$

onde:
- **Margem contrastiva e piso:** $\mathcal{L}_{\text{sep\_margin}} = \text{ReLU}\big(m_{\text{target}} - (\mathcal{L}_{\text{FM}}^{\text{swapped}} - \mathcal{L}_{\text{FM}}^{\text{matched}})\big)$ com $m_{\text{target}} = 0{,}35$, $\lambda_{\text{margin}} = 1{,}0$; $\mathcal{L}_{\text{sep\_floor}} = \text{ReLU}\big((\mathcal{L}_{\text{FM}}^{\text{floor}} + 0{,}05) - \mathcal{L}_{\text{FM}}^{\text{swapped}}\big)$ com $\lambda_{\text{floor}} = 0{,}5$.
- **Ortogonalidade inter-tarefa:** com $\bar{z}_i = \text{normalize}(\frac{1}{K}\sum_{k=1}^K Z_{i,k})$, penaliza-se alinhamento positivo por token e no *pool* médio:
  $$\mathcal{L}_{\text{ortho}} = \text{ReLU}\big(\cos(Z, Z_{\text{swapped}})\big) + 0{,}5 \cdot \text{ReLU}\big(\cos(\bar{z}, \bar{z}_{\text{swapped}})\big), \quad \lambda_{\text{ortho}} = 0{,}25$$
- **Âncora na Camada 16 do Expert (`target_l16`):** $\mathcal{L}_{\text{L16}} = \text{MSE}(h_{\text{exp}}^{(16)}(Z, \text{ambig}),\; h_{\text{exp}}^{(16)}(\varnothing, \text{oracle\_text}))$ com $\lambda_{\text{L16}} = 0{,}05$, estimulando a ponte a reproduzir a representação interna induzida pelo texto oráculo no receptor congelado.

**Seleção de melhor época e calibração de `learned_null_z`:** o critério de validação é `val_score = val_fm_matched + 0.5 * max(0, 0.25 - val_fm_margin) + 0.1 * max(0, val_z_cos_pool - 0.10)`. Na calibração do experimento `libero_goal_10tasks` (8 tarefas `[0..7]`, `1.080` amostras `bf16` em `17` *shards*, `40` épocas / `1.800` passos totais):
- **Melhor época:** `36` (`step = 1620`) | **`alpha_calibrated = 0.5088`**
- **`val_fm_matched = 0.1845`** vs. **`val_fm_swapped = 4.8527`** (**razão de separação `26,3×`**) | **`val_z_cos_pool = -0.1340`**

Ao término da calibração, `calibrate_learned_null_latent` congela a ponte (`bridge.eval()`, `requires_grad_(False)`) e otimiza um único tensor compartilhado independente de cena $Z_{\text{null}} \in \mathbb{R}^{1 \times K \times 960}$ por `20` passos (`AdamW lr=1e-2`, normalizado para norma $L_2 = |\gamma|$) minimizando $\mathcal{L}_{\text{FM}}$ sobre `train_records` com $\alpha = \alpha_{\text{calibrated}}$. Esse tensor é persistido no campo `extra["learned_null_z"]` do *checkpoint* sem alterar as 25 chaves `strict=True` do `state_dict` de `LatentBridge`.

---

## 4. Protocolo Experimental e Rigor Causal

### 4.1 Divisão de Tarefas e Episódios no `LIBERO-Goal`

O protocolo em [`configs/experiments/libero_goal_10tasks.yaml`](../benchmarks/configs/experiments/01_protocols/goal_text_zeroshot_8b.yaml) avalia todas as 10 tarefas do *benchmark* `libero_goal`:
- **Tarefas calibradas (`train_task_ids: [0..7]`):** 18 episódios de treino + 4 episódios de validação por tarefa, com 5 *keyframes* por episódio (`keyframe_fracs: [0.0, 0.2, 0.4, 0.6, 0.8]`), mais 4 episódios disjuntos reservados (`eval_eps_per_task: 4`), gerando `1.080` registros no cache de treino/validação (`split_fingerprint = 9dca1986c5862278`).
- **Tarefas inéditas (*held-out*, `held_out_task_ids: [8, 9]`):** excluídas integralmente do cache e do treinamento da ponte, usadas exclusivamente para testar generalização *zero-shot* em malha fechada.
- **Execução em malha fechada:** episódios de até `max_env_steps = 300`, controle relativo a `20 Hz`, blocos de ação `chunk_size = 50` executando `n_action_steps = 10` passos por chamada rápida e atualização lenta a cada `slow_refresh_steps = 50` passos (exceto `static_t0` com `9999`).

### 4.2 As 9 Condições Experimentais e Metodologia Estatística

1. `vla_alone_ambiguous`: receptor congelado com *prompt* vazio `"\n"` e $\alpha=0$ (prova que a cena visual sozinha não desambigua a tarefa).
2. `learned_null`: receptor com `"\n"` + vetor $Z_{\text{null}}$ calibrado por gradiente e independente da cena (isola ganho puramente de *soft-prompt* estático).
3. `norm_matched_noise`: receptor com `"\n"` + ruído gaussiano determinístico normalizado à norma $|\gamma|$ (descarta artefato de escala numérica).
4. `latent_bridge_swapped`: receptor com `"\n"` + latente gerado a partir da tarefa permutada `swap_task_map` ($t \mapsto (t+1) \bmod 10$), provando controle causal do conteúdo semântico sobre o braço físico.
5. `latent_bridge_paraphrase`: receptor com `"\n"` + latente gerado a partir de paráfrases inéditas em `paraphrase_prompts` (testa robustez linguística do Sender sem retreinar a ponte).
6. `text_comm`: receptor condicionado em texto gerado por `Qwen3-VL-8B` (`alpha=0`, `use_bridge=False`). Avaliado em dois regimes de *prompt*: legado `"subtask"` vs. justo `"goal_aligned"`.
7. `latent_bridge_static_t0`: receptor com `"\n"` + latente computado uma única vez em $t=0$ (`slow_refresh_steps = 9999`).
8. `latent_bridge_correct`: sistema completo com atualização lenta a cada `50` passos (`use_bridge=True`, `alpha = 0.5088`).
9. `vla_oracle_text`: teto oráculo do receptor recebendo a instrução exata do ambiente (`alpha=0`).

Os intervalos de confiança de **95%** são calculados pelo **escore de Wilson** (`wilson_confidence_interval` em [`engine/latent_bridge/evaluation/libero.py`](../benchmarks/latent_bridge_bench/evaluation/libero.py)), que permanece bem-calibrado nos extremos `0%` e `100%`. Cada episódio registra **sondas físicas diretas no simulador robosuite** (`read_scene_probes`: distâncias a `wooden_cabinet`, `plate_1`, `flat_stove`, deltas de juntas e verificação BDDL de meta trocada), sem valores sentinela artificiais (`9.9`), atingindo **`100,0%` de cobertura de sonda** em todas as execuções. As latências são cronometradas separadamente via `CudaSynchronizedTimer` (`torch.cuda.synchronize()` antes e depois de cada bloco cronometrado).

---

## 5. Resultados Experimentais Consolidados (Checkpoint RTX 5090)

> **Rastreabilidade de artefatos locais vs. RTX 5090:** Os manifestos e resultados JSON/MD de `libero_goal_10tasks` (240 eps), `libero_goal_10tasks_10seeds` (900 eps), `libero_goal_10tasks_k16` (150 eps) e `libero_goal_10tasks_k8` (150 eps), bem como seus respectivos `checkpoints/` e `best_bridge_libero_goal.pt.manifest.json`, **já estão sincronizados localmente** em `outputs/` e `checkpoints/`. O cache pesado de *hidden states* (`cache/libero_goal_10tasks/sender_cache`, 17 *shards*, `1.080` amostras) e o JSON bruto do *benchmark* de gating permanecem apenas na workstation RTX 5090 (aguardando `rsync` opcional se necessário).

### 5.1 Benchmark Estatístico Principal — `libero_goal_10tasks_10seeds` (900 Episódios)

Extraído e verificado diretamente de `outputs/libero_goal_10tasks_10seeds/results/closed_loop_results.json` e `closed_loop_results.md` (`text_comm_style="goal_aligned"`, 10 *seeds* por tarefa, 100% cobertura de sonda):

| Condição | Seen `[0..7]` | Held-Out `[8, 9]` | Geral (`100` eps) | IC Wilson 95% (Geral) | Passos Médios (Sucesso) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `vla_alone_ambiguous` | `0,0%` (0/80) | `0,0%` (0/20) | `0,0%` (0/100) | `[0,0%, 3,7%]` | — |
| `learned_null` | `0,0%` (0/80) | `0,0%` (0/20) | `0,0%` (0/100) | `[0,0%, 3,7%]` | — |
| `norm_matched_noise` | `0,0%` (0/80) | `0,0%` (0/20) | `0,0%` (0/100) | `[0,0%, 3,7%]` | — |
| `latent_bridge_swapped` | `0,0%` (0/80) | `0,0%` (0/20) | `0,0%` (0/100) | `[0,0%, 3,7%]` | — (`100%` interação c/ alvo trocado) |
| `latent_bridge_paraphrase` | `27,5%` (22/80) | `0,0%` (0/20) | `22,0%` (22/100) | `[15,0%, 31,1%]` | `91,5` |
| `text_comm` (`goal_aligned`) | `22,5%` (18/80) | **`45,0%`** (9/20) | `27,0%` (27/100) | `[19,3%, 36,4%]` | `119,9` |
| `latent_bridge_static_t0` (`R=9999`) | `75,0%` (60/80) | `0,0%` (0/20) | `60,0%` (60/100) | `[50,2%, 69,1%]` | `103,2` |
| **`latent_bridge_correct` (`R=50`)** | **`77,5%`** (62/80) | `0,0%` (0/20) | **`62,0%`** (62/100) | `[52,2%, 70,9%]` | `105,5` |
| `vla_oracle_text` (teto) | `90,0%` (72/80) | `90,0%` (18/20) | `90,0%` (90/100) | `[82,6%, 94,5%]` | `112,9` |

### 5.2 Desempenho por Tarefa (10 *Seeds* por Tarefa)

| Tarefa | Tipo | `latent_bridge_correct` | `latent_bridge_static_t0` | `text_comm` (`goal_aligned`) | `latent_bridge_paraphrase` | `vla_oracle_text` |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `T0` | Calibrada | **`100%`** (10/10) | `100%` (10/10) | `90%` (9/10) | `80%` (8/10) | `100%` (10/10) |
| `T1` | Calibrada | **`90%`** (9/10) | `100%` (10/10) | `60%` (6/10) | `0%` (0/10) | `100%` (10/10) |
| `T2` | Calibrada | **`90%`** (9/10) | `90%` (9/10) | `20%` (2/10) | `0%` (0/10) | `100%` (10/10) |
| `T3` | Calibrada | `30%` (3/10) | `20%` (2/10) | `0%` (0/10) | `0%` (0/10) | `80%` (8/10) |
| `T4` | Calibrada | **`100%`** (10/10) | `80%` (8/10) | `0%` (0/10) | `0%` (0/10) | `100%` (10/10) |
| `T5` | Calibrada | **`90%`** (9/10) | `70%` (7/10) | `0%` (0/10) | `0%` (0/10) | `90%` (9/10) |
| `T6` | Calibrada | `20%` (2/10) | `40%` (4/10) | `10%` (1/10) | `40%` (4/10) | `50%` (5/10) |
| `T7` | Calibrada | **`100%`** (10/10) | `100%` (10/10) | `0%` (0/10) | `100%` (10/10) | `100%` (10/10) |
| `T8` | *Held-Out* | `0%` (0/10) | `0%` (0/10) | **`90%`** (9/10) | `0%` (0/10) | `100%` (10/10) |
| `T9` | *Held-Out* | `0%` (0/10) | `0%` (0/10) | `0%` (0/10) | `0%` (0/10) | `80%` (8/10) |

### 5.3 Latência e Vazão ao Vivo na RTX 5090 (`22.104` Amostras Sincronizadas)

Conforme `outputs/libero_goal_10tasks_10seeds/eval_libero_run_manifest.json`:

| Componente / Métrica | Valor Medido (`sm_120`, `bfloat16`) | Observação |
| :--- | ---: | :--- |
| `slow_prefill_ms` (`Qwen3-VL-8B` sem decode) | `36.987 ms` | Passo único de *prefill* |
| `bridge_proj_ms` (`LatentBridge` `fp32`) | `0.606 ms` | Overhead de projeção da ponte (~`1,6%` do ciclo lento) |
| **Total do ciclo lento latente** | **`37.593 ms`** | Soma `slow_prefill_ms + bridge_proj_ms` |
| `text_comm_ms` (`Qwen3-VL-8B` decodificação) | `118.621 ms` | Estilo `goal_aligned` (legado `subtask`: `149,035 ms`) |
| **`speedup_slow_cycle`** | **`3.16×`** | Razão `118.621 / 37.593` (`3,90×` vs. `subtask`) |
| `fast_chunk_ms` (`SmolVLA` 10-passos Euler) | `86.932 ms` | Para `n_action_steps = 10` ações por *chunk* |
| **`end_to_end_hz` efetivo** | **`105.88 Hz`** | $1000 / (\text{fast}/10 + \text{slow}_{\text{lat}}/50)$ |

### 5.4 Ablação de Compressão de Largura de Banda (`K=32, 16, 8`, 3 *Seeds*/Tarefa, 150–240 Episódios)

Verificado contra os manifestos e JSONs locais de `libero_goal_10tasks` (warm-start de `500M_full_2500_250_250`), `libero_goal_10tasks_k16` e `libero_goal_10tasks_k8` (ambos treinados **do zero** com `warmstart_checkpoint: null` por `40` épocas / `1.800` passos):

| $K$ | Payload (`bf16`) | Warm-Start | `alpha_cal` | `val_fm_matched` / `swapped` | Seen `[0..7]` | Geral | Paraphrase | Controles Neg. | `end_to_end_hz` |
| ---: | ---: | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `32` | `61,44 KB` | Sim (`500M`) | `0.5088` | `0.1845` / `4.8527` | `83,3%` (20/24) | `66,7%` (20/30) | `20,0%` (6/30) | `0,0%` | `106,53 Hz` |
| `16` | `30,72 KB` | Não (scratch) | `0.5884` | `0.1615` / `4.8797` | `83,3%` (20/24) | `66,7%` (20/30) | `10,0%` (3/30) | `0,0%` | `102,88 Hz` |
| `8` | `15,36 KB` | Não (scratch) | `0.6078` | `0.1682` / `4.7721` | `83,3%` (20/24) | `66,7%` (20/30) | `13,3%` (4/30) | `0,0%` | `102,51 Hz` |

Observa-se uma compensação elegante: com menos *tokens* latentes ($32 \rightarrow 16 \rightarrow 8$), a calibração aumenta monotonicamente o portão ótimo ($\alpha_{\text{cal}}: 0{,}5088 \rightarrow 0{,}5884 \rightarrow 0{,}6078$) mantendo a perda `val_fm_matched` baixa (`0,1615–0,1845`) e a taxa de sucesso nas tarefas vistas **idêntica em `83,3%` (20/24)** com **`15,36 KB`** por ciclo.

### 5.5 Auditoria Qualitativa de `text_comm`: Estilo `"subtask"` vs. `"goal_aligned"`

A inspeção direta das strings `generated_text` persistidas nos arquivos JSON locais explica por que a comparação justa de *prompt* foi decisiva:

1. **Regime legado `"subtask"` (`outputs/libero_goal_10tasks/results/closed_loop_results.json`, `0/30 = 0,0%` em `149,035 ms`):** o Sender gera micro-instruções passo a passo desconectadas do vocabulário de treino do `SmolVLA` (e muitas vezes omitindo o alvo final de posicionamento):
   - `T0`: `"Move to cabinet drawer handle for grasping"` (`0/3`)
   - `T1`: `"Pick up the bowl from the table."` (`0/3` — omite o destino final!)
   - `T7`: `"Move to stove knob, grasp it, rotate clockwise."` (`0/3`)
   - `T8`: `"Pick up the metal bowl from the table."` (`0/3`)
2. **Regime justo `"goal_aligned"` (`outputs/libero_goal_10tasks_10seeds/results/closed_loop_results.json`, `27/100 = 27,0%` em `118,621 ms`):** ao instruir o Sender a emitir comandos imperativos alinhados ao objetivo global, o sucesso salta para **`90%` em `T0`** (`"pull out the middle drawer of the cabinet"`), **`60%` em `T1`** (`"place the bowl on the stove"`) e **`90%` em `T8` (*held-out*)** (`"place the bowl onto the plate"`). Contudo, pequenas variações lexicais ou alucinações visuais ainda derrubam o receptor congelado para **`0%`** em outras tarefas:
   - `T3`: `"open drawer and place bowl inside"` (`0/10` — alucinação semântica do objetivo correto)
   - `T4`: `"place the bowl on the cabinet"` (`0/10` — perda da especificação *"top of the cabinet"*)
   - `T7`: `"press the stove knob to turn on the stove"` (`0/10` — divergência lexical frente ao canônico *"turn on the stove"*)
   - `T9`: `"place wine bottle on wooden rack"` (`0/10` — inserção do adjetivo *"wooden"*)

Esse contraste evidencia a fragilidade do gargalo lexical discreto quando o receptor é um VLA congelado — exatamente a falha que o canal contínuo `LatentBridge` elimina nas tarefas calibradas (`T4: 100%`, `T5: 90%`, `T7: 100%`).

---

## 6. Discussão, Fronteiras Honestas e Ameaças à Validade

1. **Zero generalização *zero-shot* em `held_out [8, 9]`:** embora `LatentBridge` apresente baixa similaridade média de cosseno entre tarefas (`val_z_cos_pool = -0.1340`), suas projeções operam como códigos contínuos especializados para o subespaço calibrado do receptor nas tarefas `[0..7]`. Em `[8, 9]`, `latent_bridge_correct` registra `0/20`, enquanto `text_comm` alcança `9/20` (`45%`). A inclusão de diversidade multi-tarefa em escala maior ou um mecanismo híbrido texto+latente permanece uma direção aberta fundamental.
2. **Sensibilidade à paráfrase sem *augmentation* (`27,5%` em `Seen`):** sem inclusão de paráfrases no conjunto de calibração, a substituição por `paraphrase_prompts` mantém alta taxa apenas em tarefas altamente distintas ou ancoradas visualmente (`T0: 80%`, `T7: 100%`, `T6: 40%`), caindo a `0%` em `T1–T5`. Isso indica que o `LatentBridge` acopla fortemente o fraseado padrão do *prompt* lento do Sender.
3. **Modos de falha nas Tarefas 3 e 6:** mesmo para o teto `vla_oracle_text`, a Tarefa 6 é a mais difícil do conjunto (`50%`, 5/10), e o `LatentBridge` obtém `30%` em `T3` e `20%` em `T6` (embora `T3` tenha atingido `100%` com $K=16$ e `66,7%` com $K=8$ na amostra de 3 *seeds*). Além disso, `static_t0` (`75,0%` em `Seen`) fica muito próximo de `refresh=50` (`77,5%`), sugerindo que em episódios estáticos de `LIBERO-Goal` grande parte da informação útil de condicionamento vem do quadro inicial $t=0$ — hipótese a ser testada diretamente pela ablação de taxa de atualização (`R=10, 20`).
4. **Portabilidade para o Cluster V100 (`sm_70`) — Riscos e Mitigações:**
   - **Ausência de Tensor Cores `bf16` nativos em Volta (`sm_70`):** o perfil [`benchmarks/configs/hardware/v100_cluster.yaml`](../benchmarks/configs/hardware/v100_cluster.yaml) impõe `sender_dtype: float16`, `receiver_dtype: float16` e `fp16_isfinite_guard: true`. Em `fp16` (expoente de 5 bits, máximo `65.504`), ativações de alta norma na Camada 18 do `Qwen3-VL-8B` apresentam risco real de *overflow* (`Inf`/`NaN`), bloqueado pelo guardião `_check_isfinite` que orienta *fallback* para `bf16_emulated` ou `float32`.
   - **Atenção e extração de memória:** `flash_attention_2` é explicitamente proibido em `sm_70` (`resolve_attention_policy` força `sdpa` ou `eager`); recomenda-se `sender_extraction_mode: forward_hooks` em V100s de 16 GB ou execução desacoplada (`cached_sender` / `multi_gpu_2x16g`).
   - **Incompatibilidade de manifesto entre caches `bf16` e `fp16`:** os caches `bfloat16` gerados na RTX 5090 **não devem ser misturados** com execuções `float16` na V100 (`SenderCacheManifest.validate_compatible` bloqueia *fail-closed* a mistura de dtypes); qualquer avaliação *cached* na V100 deve ou regenerar o cache em `fp16` ou rodar *checkpoints* `bf16` apenas via conversão/emulação controlada onde validado.

---

## 7. Reprodutibilidade, Testes e Próximos Experimentos Planejados

### 7.1 Portas de Qualidade e Cobertura de Testes

- **Lint (`ruff check src tests scripts`):** `0` erros na branch integrada da RTX 5090 (nota: na branch local `new-core` antes do *merge* de `rtx5090_final_fixes.bundle`, há 1 aviso E501 na linha 715 de `libero_closed_loop.py`, já corrigido no commit `a3d4006` do *bundle*).
- **Testes unitários offline CPU (`tests/unit/`):** `85` testes passando localmente em `new-core` (`PYTHONPATH=.:src pytest tests/unit/ -v`, em `20.92s`), e `88+` testes na branch da RTX 5090 após `a3d4006`.
- **Testes de integração GPU (`pytest -m gpu tests/gpu/`):** `3/3` aprovados na RTX 5090:
  - [`tests/gpu/test_hardware_coresident.py`](../tests/gpu/test_hardware_coresident.py) (`hidden_states` vs. `forward_hooks` com `max_diff = 0.0` + suíte de integridade `6/6` no `SmolVLA` real).
  - [`tests/gpu/test_libero_smoke.py`](../tests/gpu/test_libero_smoke.py) (renderização EGL + `flip_images` + sondas robosuite em 1 episódio).
  - [`tests/gpu/test_gating_benchmark_gpu.py`](../tests/gpu/test_gating_benchmark_gpu.py) (paridade exata em $\alpha=0{,}0$ e *benchmark* comparativo em $\alpha=0{,}35$).

### 7.2 Próxima Bateria Pronta para Execução na RTX 5090

Foram preparados localmente (de forma estritamente aditiva, sem alterar `src/` ou `tests/`) os seguintes experimentos prontos para execução imediata via `scripts/run_rtx5090_final_ablations.sh` *(legado)*:

1. **Ablação de frequência do ciclo lento ([`configs/experiments/libero_goal_10tasks_refresh_ablation.yaml`](../benchmarks/configs/experiments/05_ablations/goal_ablation_refresh_cadence.yaml)):** reutiliza o *checkpoint* existente $K=32$ (zero treino, 10 *seeds*) avaliando `latent_bridge_refresh10` (`R=10`) e `latent_bridge_refresh20` (`R=20`) para medir o ganho marginal de atualização reativa frente a `R=50` (`77,5%`) e `R=9999` (`75,0%`).
2. **Fronteira extrema de compressão de banda (`K=4`, `K=2`, `K=1`):**
   - [`configs/experiments/libero_goal_10tasks_k4.yaml`](../benchmarks/configs/experiments/02_compression/goal_xattn_k4.yaml) (`7,68 KB`)
   - [`configs/experiments/libero_goal_10tasks_k2.yaml`](../benchmarks/configs/experiments/02_compression/goal_xattn_k2.yaml) (`3,84 KB`)
   - [`configs/experiments/libero_goal_10tasks_k1.yaml`](../benchmarks/configs/experiments/02_compression/goal_xattn_k1.yaml) (`1,92 KB` — limite mínimo de 1 único vetor latente)
   Todos treinados do zero (`warmstart_checkpoint: null`, `40` épocas) reutilizando o cache compartilhado `cache/libero_goal_10tasks/sender_cache` para mapear o ponto exato de colapso de taxa de sucesso versus largura de banda.
