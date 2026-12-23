# Como Funciona (`docs/HOW_IT_WORKS.md`)

Este guia explica a arquitetura do **`latent-bridge`** de forma direta, conectando cada mecanismo diretamente às classes reais em [`engine/latent_bridge/`](../engine/latent_bridge/) e [`benchmarks/latent_bridge_bench/`](../benchmarks/latent_bridge_bench/).

> **Ideia em uma frase:** em vez de fazer um modelo grande de visão e linguagem (System 2) *"ditar frases em voz alta"* token por token para um controlador robótico rápido (System 1), extraímos um resumo contínuo compacto dos estados internos do planejador e o injetamos com proteção matemática exata no controlador — mantendo ambos os modelos **100% congelados**.

---

## Visão Geral do Fluxo Ponta a Ponta

No controle hierárquico de **dupla taxa** ([`DualRateVLMVLAController`](../engine/latent_bridge/controllers/dual_rate.py)), o planejador lento roda uma vez a cada `R = 50` passos de simulação, enquanto o controlador rápido executa 5 blocos de `n_action_steps = 10` ações (`chunk_size = 50`):

```mermaid
flowchart LR
    OBS["Observação RGB (agentview)<br/>+ objetivo global"] --> S2["System 2 (congelado)<br/>Qwen3-VL-8B / 4B<br/>Prefill único (36 ou 18 camadas)"]
    S2 -->|"Camadas L18 / L36<br/>sem Token 0 (171 tokens)"| BR["LatentBridge (treinável)<br/>Cross-Attention ou MLP-Pool<br/>K tokens x 960 (ex.: K=4 = 7,50 KiB)"]
    BR -->|"Z * sqrt(960)"| WR["ProtectedSmolVLALatentWrapper<br/>Máscara 2D assimétrica + portão alpha<br/>modo dual_pass"]
    OBS --> WR
    WR --> S1["System 1 (congelado)<br/>SmolVLA (16 camadas VLM +<br/>Action Expert Flow Matching)"]
    S1 --> ACT["Ações contínuas 7-DoF<br/>MuJoCo / LIBERO (20 Hz)"]
```

Para todos os números verificados por variante, consulte [`results/README.md`](../results/README.md) e [`docs/paper/FACTS_AND_SPECS.md`](paper/FACTS_AND_SPECS.md).

---

## Os 5 Mecanismos Principais no Código

### 1. Extração de estados ocultos e remoção do *Attention Sink* no Token 0

- **Código:** [`engine/latent_bridge/agents/qwen3_sender.py`](../engine/latent_bridge/agents/qwen3_sender.py) — classe `Qwen3VLSender` (`extract_prefill`, `_strip_token0_and_pack`, `_run_hidden_states_forward`, `_run_forward_hooks_forward`).
- **O que o código faz:**
  - Executa **um único *prefill*** (sem decodificação autorregressiva) sobre a imagem `agentview` e o objetivo global em `bfloat16` (`sdpa`, média de `172` tokens).
  - Na camada intermediária `L18` do `Qwen3-VL-8B`, o Token 0 concentra norma $\ell_2$ de **`13.893,4`** contra mediana **`83,5`** dos demais tokens. A política `drop_first_valid_token` descarta o Token 0 antes de passar os `171` tokens restantes à ponte, baixando a razão máximo/mediana para **`1,79×`**.
  - **Observação honesta:** no `Qwen3-VL-4B`, a camada `L18` retém um *sink* residual secundário pós-Token-0 (`Max/Med = 265,82×`, `PC1 = 99,71%`, dissipado em `L36` para `1,27×`). Na prática, a `LayerNorm` de entrada da ponte absorve essa escala e o controle preserva `81,2%` em LIBERO-Goal.

### 2. Compressão latente `K=32 → 1` e `Cross-Attention` vs. `MLP-Pool`

- **Código:** [`engine/latent_bridge/bridges/hierarchical.py`](../engine/latent_bridge/bridges/hierarchical.py), [`mlp_pool.py`](../engine/latent_bridge/bridges/mlp_pool.py) e [`factory.py`](../engine/latent_bridge/bridges/factory.py) — `LatentBridgeConfig`, `LatentBridge`, `MLPPoolBridge`, `build_bridge` e `load_bridge_from_checkpoint`.
- **Como funciona na prática:**
  1. **Mistura convexa de camadas:** combina `L18` e `L36` por `softmax(layer_logits)` (`layer_mode="dual"`, convergindo tipicamente para `[0,51; 0,49]`), ou seleciona camada única (`layer0_only` / `layer1_only`).
  2. **Cross-Attention (`bridge_type="cross_attention"`):** projeta `d_in → 1024`, aplica atenção cruzada (8 cabeças) sobre `K` *queries* aprendíveis + FFN (`1024 → 2048 → 1024`) + projeção `1024 → 960` + normalização $\ell_2$ por token $\times \gamma$. Possui **`13,62M`** parâmetros em 8B `K=32` (`60,00 KiB` em BF16) e **`13,60M`** em 8B `K=4` (`7,50 KiB`).
  3. **MLP-Pool (`bridge_type="mlp_pool"` / `MLPPoolBridge`):** substitui atenção cruzada por concatenação mascarada `[mean_pool, max_pool]` (`2048`) seguida de uma MLP de 2 camadas até `K × 960`. Em `K=4`, usa **`16,27M` (8B)** e **`14,70M` (4B)** parâmetros com **`0,17–0,20 ms`** de latência CUDA.
  4. **Por que o joelho ocorre em `K=4`?** O posto efetivo entre tarefas (*across-task eRank* dos centróides) mede **`3,51`** em `K=32` e **`3,49`** em `K=4`. Quatro tokens cobrem a geometria das 8 tarefas calibradas (utilização intrapacote `93,5%–99,8%`). Em `K=1`, o `softmax` sobre uma única chave é constante (`1`), eliminando o roteamento dependente da *query* e reduzindo o sucesso para `66,2%`.

### 3. Injeção protegida *fail-closed* (máscara 2D assimétrica + portão $\alpha$ em `dual_pass`)

- **Código:** [`engine/latent_bridge/agents/smolvla_wrapper.py`](../engine/latent_bridge/agents/smolvla_wrapper.py) — `ProtectedSmolVLALatentWrapper` (`_run_asymmetric_prefix_and_fill_cache`, `_scoped_gated_expert_cross_attn`) e `run_wrapper_integrity_suite`.
- **Os dois pontos exatos de injeção:**
  1. **Todas as 16 camadas do VLM interno:** os tokens nativos de visão e linguagem (`VL`) só enxergam a si mesmos — permanecem **bit-idênticos** ao SmolVLA original mesmo quando $\alpha > 0$. Os tokens latentes `Z` (escalados por $\sqrt{960}$) atendem a `[VL, Z]` e preenchem `z_kv_per_layer`, enquanto o estado proprioceptivo combina `(1 - α) · att_nat + α · att_with_z`.
  2. **Atenção cruzada do Action Expert:** calcula o passe nativo e o passe condicionado em `[key_nat, k_z]` e mistura com o mesmo escalar $\alpha \in [0{,}15;\; 0{,}85]$.
- **Por que `dual_pass` é o padrão científico:**
  - Em `α = 0,0`, `dual_pass` garante não-regressão exata (**`max_abs_diff = 0.000e+00`**).
  - A variante experimental `fused_single_pass` (`77,40 ms` vs. `95,86 ms` em `α = 0,35`) altera o denominador do `softmax` em cada camada e acumula divergência de velocidade de **`max_abs_diff = 1,2025`** após 16 camadas, sendo mantida apenas como referência de benchmark.

### 4. Poda física *Early-Exit* na camada intermediária (`L18`)

- **Código:** [`engine/latent_bridge/agents/qwen3_sender.py`](../engine/latent_bridge/agents/qwen3_sender.py) (`early_exit_layer`) e auditoria [`benchmarks/scripts/audit_pretruncated_early_exit_vram.py`](../benchmarks/scripts/audit_pretruncated_early_exit_vram.py).
- **O que muda:** tanto `Qwen3-VL-8B` quanto `4B` têm **36 camadas**. Truncando em `L18`, o *prefill* cai de `35,61 → 21,46 ms` (8B, `1,66×`) e de `20,81 → 13,46 ms` (4B, `1,55×`).
- **Distinção honesta de VRAM:**
  - Poda pós-carregamento (*post-load pruned*) reduz VRAM alocada (`5,85 GiB` 4B / `9,69 GiB` 8B), mas mantém alto o pico reservado de carregamento (`9,18 GiB` / `17,25 GiB`).
  - Checkpoints **pré-truncados** em 18 camadas reduzem o pico reservado real para **`5,88 GiB` (4B + SmolVLA)** e **`10,78 GiB` (8B + SmolVLA)** com paridade exata (`max_abs_diff = 0.00e+00`).

### 5. Calibração offline via cache vs. avaliação ao vivo em malha fechada

- **Código:**
  - Calibração: [`engine/latent_bridge/training/flow_calibration.py`](../engine/latent_bridge/training/flow_calibration.py) (`assert_receiver_frozen`, `AlphaGate`, `compute_calibration_losses`, `run_flow_calibration`).
  - Pipeline LIBERO: [`benchmarks/latent_bridge_bench/pipelines/libero_closed_loop.py`](../benchmarks/latent_bridge_bench/pipelines/libero_closed_loop.py) (`run_cache_sender`, `run_train_bridge`, `run_eval_libero`, `DiscreteTaskRouter`, `HybridOODRouter`).
  - Sondas físicas: [`benchmarks/latent_bridge_bench/evaluation/libero.py`](../benchmarks/latent_bridge_bench/evaluation/libero.py) (`read_scene_probes`, `check_swapped_bddl_goal`).
- **Fluxo em 3 estágios:**
  1. **Cache do emissor (`latent-bridge-cache`):** roda `Qwen3-VL` congelado uma vez sobre `[0..7]` e grava *shards* `bfloat16` (auditoria confirma **zero vazamento** de `[8, 9]` em `train`/`val`).
  2. **Calibração congelada (`latent-bridge-train`):** otimiza apenas a ponte e `α` (`AdamW`, `bridge_lr = 8e-5`, `alpha_lr = 2e-3`) combinando *flow matching* balanceado por tarefa, margem contra latente trocado (`0,35`), preservação geométrica (`w_geom = 0,5`), destilação de velocidade do oráculo (`w_oracle = 1,0`) e paráfrases de treino.
  3. **Avaliação ao vivo (`latent-bridge-eval`):** executa episódios em MuJoCo (20 Hz, `300` passos) com 4 controles negativos e sondas físicas `robosuite` diretas (`30/30` redirecionamentos físicos direcionais sob latente trocado vs. `0/100` conclusões BDDL completas).
