# Calibração de Interface Latente Contínua em Domínio Fechado entre Modelos Fundacionais Heterogêneos Congelados para Controle Robótico Hierárquico

**Rafael Garcia Blanco** (Estudante)  
**Dr. Rodrigo Guerra Silva** (Orientador)  
Programa de Pós-Graduação em Robótica e Inteligência Artificial (UTEC / FURG / UNRAF)  
Sant'Ana do Livramento, RS, Brasil — 2026

---

## Resumo

Sistemas robóticos hierárquicos do tipo Sistema 2 / Sistema 1 frequentemente acoplam modelos de visão e linguagem (VLMs) a políticas visomotoras de alta frequência (VLAs) via instruções textuais discretas, impondo decodificação autorregressiva custosa, latência de cauda elevada e colapso referencial em cenas com objetos idênticos. Este trabalho investiga a calibração de uma interface latente contínua em domínio fechado entre modelos heterogêneos congelados — conectando Qwen3-VL (8B e 4B) ao receptor SmolVLA pré-treinado no LIBERO por meio de uma ponte leve (12,05M–16,27M parâmetros) e injeção protegida `dual_pass` com não-regressão exata em $\alpha = 0$. Em 30 execuções em malha fechada (13.736 episódios em LIBERO-Goal e LIBERO-Spatial), a interface latente atinge 82,5% (66/80) em tarefas calibradas [0..7] e 78,8% (63/80) sob paráfrases inéditas em LIBERO-Goal, além de 88,8% (71/80) e 85,0% (68/80) em LIBERO-Spatial. Em contraste, a linha de base de decodificação textual livre *zero-shot* (`text_comm`, 0 parâmetros treinados) obtém 22,5% em LIBERO-Goal e 13,8% em LIBERO-Spatial (1,2% no emissor 4B), mas retém 45,0% (9/20) nas tarefas não calibradas [8, 9] de LIBERO-Goal, onde a ponte registra 0,0% (0/20) — fronteira negativa central deste estudo. Quatro controles causais e sondas físicas no `robosuite` confirmam transferência causal (30/30 episódios com redirecionamento físico direcional sob latente trocado contra 0/100 conclusões BDDL completas). Sob testes pareados de não-inferioridade (Tango, $\alpha_{\mathrm{sig}} = 0{,}05$), o gargalo $K = 4$ (7,50 KiB em BF16, compressão de 8×, alinhado ao posto efetivo entre tarefas de 3,51) e a variante 4B MLP-Pool K=4 com saída antecipada (18 camadas, 13,63 ms no estágio lento, redução de 6,47× frente a `text_comm` 8B, 5,85 GiB alocados pós-poda vs. 9,18 GiB reservados no carregamento) satisfazem não-inferioridade à margem de 10 pp em LIBERO-Goal. Em malha fechada, o *throughput* permanece limitado pelo *chunk* motor do SmolVLA (~94 ms em `dual_pass` vs. 77,40 ms em passagem única, além do simulador a 20 Hz), exigindo perfilamento nativo de `text_comm` em passagem única antes de reivindicar ganho líquido ponta a ponta.

**Palavras-chave:** robótica hierárquica, modelos visão-linguagem-ação, comunicação latente, calibração de interface em domínio fechado, modelos com pesos congelados, compressão de gargalo latente.

---

## Abstract

Hierarchical System-2 / System-1 robotic systems commonly connect high-level Vision-Language Models (VLMs) to high-frequency Vision-Language-Action (VLA) policies through discrete natural language, incurring costly autoregressive decoding, high tail latency, and referring-expression collapse in spatially ambiguous scenes. This work investigates closed-domain continuous latent interface calibration between heterogeneous frozen foundation models—bridging frozen Qwen3-VL (8B and 4B) senders to a frozen SmolVLA receiver pretrained on LIBERO via a lightweight bridge (12.05M–16.27M parameters) and a fail-closed `dual_pass` gated injection with exact non-regression at $\alpha = 0$. Across 30 closed-loop runs (13,736 episodes on LIBERO-Goal and LIBERO-Spatial), the calibrated interface achieves 82.5% (66/80) on calibrated tasks [0..7] and 78.8% (63/80) on unseen paraphrases in LIBERO-Goal, and 88.8% (71/80) and 85.0% (68/80) in LIBERO-Spatial. Conversely, an unconstrained zero-shot text-decoding baseline (`text_comm`, 0 trained parameters) scores 22.5% on LIBERO-Goal and 13.8% on LIBERO-Spatial (1.2% with the 4B sender), yet retains 45.0% (9/20) on uncalibrated LIBERO-Goal tasks [8, 9] where the latent bridge scores 0.0% (0/20)—a central negative boundary delimiting closed-domain routing from open-vocabulary language composition. Four causal controls and `robosuite` physical probes verify causal intent transfer (30/30 episodes evaluated with direct physical probes showing directional override under swapped latents vs. 0/100 full BDDL completions). Under paired non-inferiority testing (Tango score test, $\alpha_{\mathrm{sig}} = 0.05$), compressing to $K = 4$ tokens (7.50 KiB logical BF16 payload, 8× reduction, matching an across-task effective rank of 3.51) and using a 4B early-exit sender (18 layers, 13.63 ms slow stage, a 6.47× slow-stage speedup vs. 8B `text_comm`, 5.85 GiB post-pruning allocated VRAM vs. 9.18 GiB loading reserved VRAM) meet a 10 pp non-inferiority margin on LIBERO-Goal. End-to-end closed-loop throughput remains bounded by the SmolVLA motor chunk (~94 ms under `dual_pass` vs. 77.40 ms in single pass, on top of the fixed 20 Hz simulator), so native single-pass `text_comm` profiling is required before claiming net closed-loop speedup over text.

**Index Terms:** hierarchical robotics, vision-language-action models, latent communication, closed-domain interface calibration, frozen foundation models, latent bottleneck compression.

---

## 1. Introdução

Conciliar raciocínio semântico multimodal e controle motor contínuo em tempo real permanece um desafio central da robótica autônoma. Políticas *Vision-Language-Action* (VLA) operam a dezenas de hertz diretamente sobre observações visuais e proprioceptivas, mas dependem de espinhas dorsais compactas para atender a restrições de latência e memória [7], [13]. Arquiteturas hierárquicas do tipo Sistema 2 / Sistema 1 respondem a essa tensão desacoplando um planejador VLM lento de alta capacidade de um executor motor rápido em malha fechada [7], [8], [10].

Quando o canal entre planejador e executor se restringe à linguagem natural discreta, emergem três limitações estruturais. A decodificação autorregressiva token a token amplia a latência média e a cauda P99, degradando a previsibilidade do laço de controle [33]. Em cenas com múltiplos objetos visualmente idênticos, expressões curtas colapsam em descrições ambíguas incapazes de discriminar o referente espacial correto. Por fim, o desalinhamento lexical entre instruções livres de um VLM genérico e o vocabulário de pré-treinamento do controlador provoca quedas acentuadas de desempenho, agravadas em modelos menores.

Interfaces latentes contínuas contornam a discretização textual, mas propostas anteriores em robótica exigem ajuste fino conjunto ou parâmetros compartilhados entre planejador e executor [6], [8], [9]. Quando ambos os modelos provêm de famílias heterogêneas pré-treinadas separadamente e precisam permanecer com pesos congelados para evitar esquecimento catastrófico e reduzir custo computacional, resta demonstrar se uma ponte leve sustenta controle causal em malha fechada, qual a largura de banda mínima viável e onde se situa sua fronteira de generalização.

Esta pesquisa investiga a **calibração de interface latente em domínio fechado entre modelos fundacionais heterogêneos com pesos congelados**, conectando Qwen3-VL (8B e 4B) [14] ao receptor SmolVLA (`lerobot/smolvla_libero`, pré-treinado no LIBERO) [13], [26]. Dois recortes delimitam honestamente o alcance dos resultados. Primeiro, a linha de base textual (`text_comm`) executa **decodificação livre *zero-shot* com 0 parâmetros treinados**; assim, o contraste empírico compara comunicação textual não adaptada contra uma ponte latente calibrada em oito tarefas, sem reivindicar superioridade sobre decodificadores textuais adaptados via *few-shot* ou *fine-tuning*. Segundo, avaliam-se duas tarefas mantidas fora da calibração da ponte ([8, 9]) em cada suíte: o desempenho nulo da ponte nessas tarefas (0/20), frente aos 45,0% (9/20) de `text_comm` em LIBERO-Goal, constitui um **resultado negativo central** que caracteriza a fronteira entre roteamento latente calibrado e composicionalidade linguística aberta.

O objetivo geral é projetar, calibrar e auditar estatística e fisicamente uma interface latente protegida entre Qwen3-VL e SmolVLA congelados. As contribuições verificadas são:

1. **Injeção protegida com não-regressão exata:** `ProtectedSmolVLALatentWrapper` combina descarte do *attention sink* (Token-0), mistura convexa L18/L36 e *gating* escalar `dual_pass` nas 16 camadas VLM e na atenção cruzada do Action Expert, garantindo $\max|\Delta v| = 0{,}0$ em $\alpha = 0$ e evitando o erro numérico (1,2025) da fusão em passagem única.
2. **Validação causal em duas suítes e sondas físicas:** 13.736 episódios (30 execuções) em LIBERO-Goal e LIBERO-Spatial com quatro controles negativos (`vla_alone_ambiguous`, `learned_null`, `latent_bridge_swapped`, `norm_matched_noise`) e sondas `robosuite` demonstrando 30/30 episódios avaliados por sondas diretas com redirecionamento físico direcional sob latente trocado contra 0/100 conclusões BDDL completas.
3. **Compressão taxa–distorção explicada pelo posto efetivo:** prova formal de não-inferioridade (Tango, $\alpha_{\mathrm{sig}} = 0{,}05$, margem 10 pp) ao reduzir de $K = 32$ para $K = 4$ tokens (7,50 KiB em BF16, compressão de 8×), vinculando o joelho em $K = 4$ à utilização intrapacote (93,5%–99,8%) e ao posto efetivo entre tarefas (3,51).
4. **Eficiência de sistemas e diagnóstico de fronteiras:** combinação 4B MLP-Pool K=4 com saída antecipada física em 18 camadas (13,63 ms no estágio lento, redução de 6,47× frente a `text_comm` 8B; 5,85 GiB alocados pós-poda vs. 9,18 GiB reservados no carregamento, com *throughput* em malha fechada limitado pelo *chunk* motor do SmolVLA), acompanhada da documentação da fronteira 0/20 em [8, 9], da falha do roteamento OOD ingênuo em $t = 0$ (AUROC = 0,465) e da separabilidade linear em CPU (99,7% em paráfrases).

---

## 2. Antecedentes e Trabalhos Relacionados

Conectar modelos multimodais congelados a políticas motoras apoia-se em avanços convergentes em comunicação latente multiagente, VLAs hierárquicas, conectores multimodais, análise de camadas intermediárias e avaliação causal em robótica.

### 2.1 Comunicação Latente e VLAs Hierárquicas

Em sistemas multiagente baseados em LLMs, *Beyond Tokens* [1] organiza protocolos que substituem texto discreto por estados contínuos para reduzir perda informacional e latência. *CIPHER* [2] troca expectativas ponderadas de *embeddings* de saída sem alterar pesos, enquanto *Communicating Activations* [3], *Interlat* [4] e *LatentMAS* [5] transferem ativações intermediárias ou estados finais comprimidos em memória latente compartilhada, inclusive entre modelos heterogêneos. Contudo, esses protocolos abordam raciocínio simbólico, sem acoplamento a malhas motoras físicas.

Na robótica, *LCB* [6] introduz códigos latentes aprendíveis entre planejadores LLM e políticas motoras mediante ajuste fino conjunto. *HiRT* [7] executa um VLM lento alimentando uma política visual de alta frequência; *Fast-in-Slow* [8] compartilha parâmetros entre raciocínio lento e execução rápida; e *Knowledge Insulation* [9] bloqueia gradientes do especialista de ação para o VLM durante o co-treinamento. Outras interfaces exploram contexto episódico causal (*PonderPounce* [10]), subtarefas textuais interativas (*Hi Robot* [11]) ou trajetórias 2D intermediárias (*HAMSTER* [12]). Como pares fundacionais abertos, SmolVLA [13] emprega SmolVLM2 reduzido a 16 camadas com Action Expert por *flow matching*, enquanto Qwen3-VL [14] oferece emissores multimodais densos nas escalas 4B e 8B. A Tabela 1 posiciona nossa arquitetura frente a esses sistemas.

**Tabela 1 — Posicionamento arquitetural frente a sistemas VLA hierárquicos da literatura.**

| Abordagem | Emissor / Receptor | Canal inter-nível | Pesos dos backbones | Garantia $\alpha = 0$ | Escopo validado |
| :--- | :--- | :--- | :--- | :---: | :--- |
| *LCB* [6] | LLM + Política motora | Código latente `<ACT>` | Ajuste fino conjunto | Não | Manipulação simulada/real |
| *HiRT* [7] | VLM lento + Política visual | Features latentes visuais | Treino política + adapt. | Não | Manipulação assíncrona |
| *Fast-in-Slow* [8] | VLM unificado + Executor | Pesos compartilhados | Co-treinamento unificado | Não | Manipulação duplo sistema |
| *Knowledge Insulation* [9] | VLM + Action Expert | Tokens discretos / fluxo | Co-treino com *stop-grad* | Não | VLAs generalistas ($\pi_0/\pi_{0,5}$) |
| *Hi Robot* [11] | VLM planejador + VLA | Subtarefas em texto | Ajuste fino hierárquico | Não | Instruções abertas / feedback |
| *HAMSTER* [12] | VLM + Controlador 3D | Trajetórias 2D explícitas | Treino em vídeos + controle | Não | Manipulação mundo aberto |
| **Este trabalho** | **Qwen3-VL (8B/4B) $\to$ SmolVLA** | **$K$ tokens latentes contínuos** | **Ambos congelados (0 grad.)** | **Sim (`dual_pass`)** | **Domínio fechado (LIBERO)** |

### 2.2 Conectores Multimodais, *Attention Sinks* e Camadas Intermediárias

A compressão entre espaços heterogêneos opõe reamostradores por atenção cruzada (*Flamingo* [15]) a projeções MLP compactas (LLaVA-1.5 [16]). *MM1* [17] evidenciou o papel predominante do número de tokens, enquanto *Honeybee* [18] e *Nüwa* [19] mostraram que agregações puramente globais ou podas agressivas deterioram a integridade espacial quando a cena exige discriminar posições finas.

Na extração de estados de modelos congelados, Sun et al. [20] identificaram ativações massivas que operam como vieses fixos de atenção; Gu et al. [21] ligaram sua emergência à normalização *softmax*; e Kang et al. [22] estenderam o fenômeno de *visual attention sink* a VLMs multimodais. Quanto à profundidade, Skean et al. [23] mostraram que camadas intermediárias concentram representações mais informativas para tarefas *downstream* do que a camada final, enquanto Wu et al. [24] formularam a hipótese do *semantic hub*, evidenciando que modelos de linguagem convergem em suas camadas intermediárias para representações semânticas compartilhadas entre idiomas e modalidades. Para medir dimensionalidade intrínseca sem limiares arbitrários, emprega-se o posto efetivo (eRank) definido pela exponencial da entropia de Shannon dos valores singulares normalizados [25].

### 2.3 Avaliação Causal, Estatística e Costura Representacional

No benchmark LIBERO [26], Grant et al. [27] demonstraram via intervenções causais que VLAs frequentemente exploram atalhos visuais, exigindo controles negativos e sondas físicas. Em inferência estatística, seguem-se as recomendações de Agarwal et al. [28], intervalos de Wilson [29], teste exato de McNemar [30], ajuste de Holm–Bonferroni [31] e teste escore pareado de não-inferioridade de Tango [32]. Em sistemas e segurança, Dean e Barroso [33] destacam a latência de cauda (P99), Feng et al. [34] analisam divergência texto–ação em VLAs e *SAFE* [35] explora detecção de falhas no espaço interno do receptor. Por fim, a *Hipótese Aristotélica das Representações* [36] e estudos críticos de *Model Stitching* [37], [38] fundamentam por que pontes leves entre modelos congelados alinham vizinhanças locais calibradas sem garantir equivalência funcional ou isomorfismo global *zero-shot*.

---

## 3. Metodologia Experimental

Isolar causalidade motora, descartar vazamento entre splits e quantificar incerteza finita requerem protocolo unificado abrangendo simulação, controles negativos, sondas físicas e inferência pareada.

### 3.1 Suítes, Divisão de Tarefas e Auditoria de Vazamento

Os ensaios em malha fechada executam em MuJoCo sobre LIBERO-Goal (ações distintas sobre os mesmos utensílios de cozinha) e LIBERO-Spatial (seleção posicional entre tigelas pretas idênticas), com 10 tarefas por suíte, taxa fixa de **20 Hz** (50 ms/passo) e horizonte de **300 passos** [26]. O receptor congelado é `lerobot/smolvla_libero` (0 parâmetros treináveis, verificado por `assert_receiver_frozen`), pré-treinado previamente em LIBERO. Assim, as 10 tarefas dividem-se estritamente em **Calibradas [0..7]** (usadas na calibração da ponte e de $\alpha$) e **Não calibradas [8, 9]** (excluídas do treino e da validação da ponte para avaliar o limite *zero-shot*).

A auditoria direta nos 40 *shards* do cache do emissor (2.520 amostras em bfloat16) confirmou vazamento zero de [8, 9]: `train` (2.160 amostras: 720 canônicas + 1.440 paráfrases, 270/tarefa) e `val` (160 canônicas, 20/tarefa) contêm exclusivamente [0..7], enquanto [8, 9] constam apenas em `eval`. A sobreposição lexical entre as 5 paráfrases de treino por tarefa e as paráfrases inéditas de avaliação é exatamente 0/10.

### 3.2 Inventário Experimental, Controles Causais e Protocolo `text_comm`

A campanha totaliza **30 execuções concluídas** e **13.736 episódios** (Tabela 2), com 10 sementes fixas por tarefa nos experimentos principais (80 episódios em [0..7] e 20 em [8, 9] por condição), permitindo pareamento exato por par (tarefa, semente). A condição `vla_alone_ambiguous`, repetida em 19 execuções de 10 sementes em LIBERO-Goal, apresentou concordância de 97,0% nas 100 células (tarefa, semente).

**Tabela 2 — Inventário consolidado da campanha em malha fechada (30 execuções, 13.736 episódios).**

| Eixo experimental | Suíte | Exec. | Sementes | Episódios | Escopo verificado |
| :--- | :--- | ---: | :---: | ---: | :--- |
| Baselines iniciais e sanidade (piloto, 10 sementes, legado K=32/16/8) | LIBERO-Goal | 8 | 3 e 10 | 2.976 | Paridade, `norm_matched_noise`, curva legada |
| Calibração revisada e compressão (K = 32, 8, 4, 2, 1) | LIBERO-Goal | 5 | 10 | 2.600 | Taxa–distorção, posto efetivo e limite K=1 |
| Ablação de componentes (paráfrases + orto., paráfrases + geom.) | LIBERO-Goal | 2 | 10 | 800 | Paráfrases, geometria latente e oráculo |
| Arquitetura (MLP-Pool), camadas (L18, L36) e escala (4B) | LIBERO-Goal | 4 | 10 | 2.200 | XAttn vs. MLP-Pool, profundidade e 4B |
| Fronteira de Pareto e saída antecipada (8B/4B, Dual/EE) | LIBERO-Goal | 4 | 10 | 2.000 | Latência, VRAM e não-inferioridade compacta |
| Cadência (R=10, 20, 50, `static t0`), multi-suíte (28 tarefas) e OOD | LIBERO-Goal | 5 | 10 | 2.060 | Dinâmica temporal, escala e roteamento OOD |
| Validação em segunda suíte (XAttn K=32, MLP-Pool K=4) | LIBERO-Spatial | 2 | 10 | 1.100 | Desambiguação espacial fina |
| **Total consolidado** | **2 suítes** | **30** | **3–10** | **13.736** | **Causalidade, taxa–distorção, sistemas e limites** |

Quatro controles negativos auditam causalidade: (1) `vla_alone_ambiguous` ($\alpha = 0$, instrução ambígua); (2) `learned_null` (vetor nulo calibrado independente da tarefa); (3) `latent_bridge_swapped` (latente $Z$ permutado ciclicamente de outra tarefa); e (4) `norm_matched_noise` (ruído gaussiano ajustado exatamente à norma $\ell_2$ dos latentes da ponte). A linha de base `text_comm` utiliza o mesmo emissor congelado (8B ou 4B, 0 parâmetros treinados) com prompt de sistema de planejador de cozinha (`DEFAULT_LIBERO_SYSTEM_PROMPT`), decodificação gulosa determinística (`do_sample = False`, `max_new_tokens = 20`, truncado em `max_words = 12`) e template `goal_aligned` (comando imperativo conciso em minúsculas sem decomposição de garra, substituindo o template legado `subtask`), alimentado ao SmolVLA com $\alpha = 0$.

### 3.3 Sondas Físicas `robosuite` e Perfilamento CUDA

Cada episódio registra sondas físicas diretas no `robosuite` (100% de cobertura). Em LIBERO-Goal, medem-se distâncias mínimas 3D do efetuador a `wooden_cabinet`, `plate_1` e `flat_stove` e deltas máximos absolutos de juntas (`cabinet`, `drawer`, `stove`, `button`, `knob`). Nos 30 episódios trocados com alvos `sw` ∈ {0, 5, 7}, `interacted_with_swapped_target` ativa sob limiares estritos: `sw` = 0 (`max_drawer_joint_delta` > 0,03 ou `min_dist_cabinet_m` < 0,25 m); `sw` = 5 (`plate_displacement_m` > 0,04 m ou `min_dist_plate_m` < 0,16 m); e `sw` = 7 (`max_stove_joint_delta` > 0,05 ou `min_dist_stove_m` < 0,22 m), contrastados com os predicados BDDL completos (`check_open`, `check_turnon`). Em LIBERO-Spatial, medem-se deslocamento da tigela, aproximação mínima e comprimento do caminho do efetuador.

Todos os ensaios rodaram em uma NVIDIA GeForce RTX 5090 (`sm_120`, CUDA 12.8, PyTorch 2.11.0, Transformers 5.22.2, LeRobot 0.7.1, LIBERO 0.1.6). As latências foram medidas com `torch.cuda.Event` sincronizado (20 iterações de aquecimento + 200 em regime permanente, `seq_len` = 172), separando VRAM alocada pós-poda e VRAM reservada de pico no carregamento.

### 3.4 Metodologia Estatística e Poder sob $N = 80$

Reportam-se intervalos de confiança de 95% pelo escore de Wilson [29], deltas pareados por *bootstrap* (B = 10.000), testes exatos bicaudais de McNemar [30] e ajuste de Holm–Bonferroni [31] com tamanho de família $m$ explícito, além de verificação por *bootstrap* estratificado e em *clusters* de tarefa (B = 10.000). Sob $N = 80$ (8 tarefas $\times$ 10 sementes) e taxas observadas de discordância ($p_{\mathrm{disc}} \in [0{,}10;\; 0{,}25]$), o teste de McNemar a $\alpha_{\mathrm{sig}} = 0{,}05$ tem poder limitado (9,9%–17,2%) para 5 pp e moderado a alto (35,4%–82,3%) para 10 pp, exigindo MDE = 9,8–15,9 pp para 80% de poder. Logo, $p_{\mathrm{Holm}} \ge 0{,}05$ não autoriza declarar equivalência exata nem ausência de degradação; para retenção entre variantes, reporta-se a margem mínima de não-inferioridade ($\Delta_{\min,\mathrm{NI}}$, $\alpha_{\mathrm{sig}} = 0{,}05$) pelo teste escore pareado de Tango [32] (corroborado pelo IC 90% *bootstrap* unilateral, equivalente a TOST), avaliada frente aos limiares de 10 pp e 15 pp.

---

## 4. Arquitetura e Proposta

O sistema desacopla o planejador lento (Qwen3-VL) do controlador rápido (SmolVLA) preservando todos os pesos pré-treinados congelados. A cada $R$ passos (padrão $R = 50$), o emissor realiza um único *prefill* multimodal, descarta o Token-0 e projeta os estados ocultos em $K$ tokens latentes mantidos em cache enquanto o receptor executa blocos de 10 ações (`chunk_size` = 50, `action_dim` = 7, `state_dim` = 8), conforme a Figura 1.

![Arquitetura hierárquica de dupla taxa com modelos congelados, ponte latente contínua e injeção protegida dual_pass](../../outputs/figures/pt/fig00_architecture.png)  
*Figura 1 — Arquitetura hierárquica de dupla taxa com emissor Qwen3-VL e receptor SmolVLA congelados, ponte latente contínua e injeção protegida `dual_pass`.*

### 4.1 Extração no Emissor, Token-0 e Saída Antecipada Física

Tanto Qwen3-VL-8B ($d_{\mathrm{in}} = 4.096$) quanto Qwen3-VL-4B ($d_{\mathrm{in}} = 2.560$) possuem 36 camadas *decoder* executadas em bfloat16 (`sdpa`, `max_seq_len` = 640, comprimento médio 172 tokens). Na camada L18 do modelo 8B, o Token-0 exibe norma $\ell_2$ massiva de 13.893,4 contra mediana 83,5 [20], [22]; a política `drop_first_valid_token` descarta esse token antes da ponte, baixando a razão máximo/mediana para 1,79× (171 tokens úteis). No modo dual, L18 e L36 são combinadas convexamente via $w = \mathrm{softmax}(\ell_{\mathrm{layer}})$ (convergindo para [0,51; 0,49]). Na saída antecipada física (*early-exit*), truncam-se os blocos 19..36 (36 $\to$ 18 camadas em 8B e 4B), cortando o *prefill* e a VRAM alocada pós-poda — embora a VRAM reservada de pico no carregamento permaneça próxima à do modelo integral caso o checkpoint não seja pré-truncado em disco.

### 4.2 Pontes XAttn vs. MLP-Pool e Projeção Normalizada

A ponte $\Phi_\theta$ mapeia os estados misturados pós-descarte do Token-0, $\tilde{H} = \sum_\ell w_\ell H^{(\ell)}_{\setminus 0}$, para $K$ tokens na dimensão interna do SmolVLM2 ($d_{\mathrm{vlm}} = 960$) conforme a Equação (1):

$$
Z = \gamma \cdot \mathrm{norm}_{\ell_2}\!\big(\Phi_\theta(\tilde{H})\big) \cdot \sqrt{d_{\mathrm{vlm}}} \in \mathbb{R}^{K \times 960},
\tag{1}
$$

com normalização $\ell_2$ por token ($\epsilon = 10^{-6}$), escalar aprendível $\gamma$ (1,05–1,15 pós-calibração) e escala $\sqrt{960} \approx 30{,}98$. Em **XAttn** (`LatentBridge`), LayerNorm($d_{\mathrm{in}}$) $\to$ Linear($d_{\mathrm{in}}$, 1024) alimenta atenção cruzada de 8 cabeças (dropout = 0,1) sobre $K$ *queries* aprendíveis, seguida de FFN pré-norma (1024 $\to$ 2048 $\to$ 1024, GELU) e projeção 1024 $\to$ 960 (13,62M parâmetros em 8B K=32 e 13,60M em K=4). Em **MLP-Pool**, após Linear($d_{\mathrm{in}}$, 1024), concatena-se `[mean_pool, max_pool]` mascarado (2048), projetado via LayerNorm $\to$ Linear(2048, 2048) $\to$ GELU $\to$ Dropout(0,1) $\to$ Linear(2048, $K \cdot 960$). Embora alcance 71,35M parâmetros em K = 32, cai para 16,27M (8B) e 14,70M (4B) em K = 4, com menor latência e GFLOPs (Tabela 3).

**Tabela 3 — Auditoria de parâmetros, GFLOPs, carga útil lógica e latência CUDA das pontes (`seq_len` = 172).**

| Variante da ponte | Parâmetros treináveis | GFLOPs | Carga lógica BF16 (KiB / KB SI) | Mediana (ms) | P99 (ms) |
| :--- | ---: | ---: | :---: | ---: | ---: |
| 8B XAttn K=32 Dual | 13.624.259 (13,62M) | 2,65 | 60,00 / 61,44 | 0,35 | 0,36 |
| 8B XAttn K=4 Dual | 13.595.587 (13,60M) | 2,23 | 7,50 / 7,68 | 0,30 | 0,32 |
| 8B MLP-Pool K=32 Dual | 71.349.251 (71,35M) | 1,58 | 60,00 / 61,44 | 0,35 | 0,36 |
| 8B MLP-Pool K=4 Dual | 16.272.131 (16,27M) | 1,47 | 7,50 / 7,68 | 0,20 | 0,21 |
| 8B MLP-Pool K=4 L18 | 16.272.131 (16,27M) | 1,47 | 7,50 / 7,68 | 0,19 | 0,20 |
| 4B XAttn K=32 Dual | 12.048.323 (12,05M) | 2,11 | 60,00 / 61,44 | 0,33 | 0,34 |
| 4B MLP-Pool K=4 Dual | 14.696.195 (14,70M) | 0,93 | 7,50 / 7,68 | 0,18 | 0,19 |
| 4B MLP-Pool K=4 L18 (EE) | 14.696.195 (14,70M) | 0,93 | 7,50 / 7,68 | 0,17 | 0,18 |

### 4.3 Injeção Protegida `dual_pass` e Receita de Calibração

O `ProtectedSmolVLALatentWrapper` injeta $Z$ com `position_ids` após os tokens VL válidos em **dois pontos exatos**: (i) todas as 16 camadas do VLM interno — mantendo os tokens VL bit-idênticos ($\max|\Delta KV_{\mathrm{VL}}| = 0{,}0$), armazenando `z_kv_per_layer` e combinando convexamente os tokens de estado proprioceptivo — e (ii) todas as camadas de atenção cruzada do Action Expert, mesclando a passagem nativa ($a_{\mathrm{nat}}$) e a condicionada sobre `[key_nat, k_z]` ($a_Z$) segundo a Equação (2):

$$
a_{\mathrm{out}} = (1 - \alpha)\,a_{\mathrm{nat}} + \alpha\,a_Z, \qquad \alpha = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min})\,\sigma(\ell_\alpha),
\tag{2}
$$

com $\alpha \in [0{,}15;\; 0{,}85]$ e $\alpha_0 = 0{,}35$ na calibração (convergindo para 0,6126 em 8B XAttn K=32, 0,6878 em K=4, 0,7939 em K=1 e 0,6705 em 4B MLP-Pool K=4 EE). Em $\alpha = 0$, a injeção é *fail-closed* exata ($\max|\Delta v| = 0{,}0$). A fusão em passagem única (`fused_single_pass`) foi descartada porque o acoplamento local da função de partição do *softmax* sobre `[key_nat, k_z]` compõe-se não linearmente através das camadas, gerando divergência de `max_abs_diff` = 1,2025 na velocidade final em $\alpha = 0{,}35$ (95,86 vs. 77,40 ms).

Somente $\Phi_\theta$ e $\ell_\alpha$ são atualizados (AdamW, `bridge_lr` = 8×10⁻⁵, `alpha_lr` = 2×10⁻³, `weight_decay` = 0,01, `grad_clip` = 1,0, cosseno com aquecimento de 10%, 16 amostras/microbatch balanceadas nas 8 tarefas, 40 épocas / 5.400 passos na calibração revisada vs. 1.800 sem paráfrases, semente 42), minimizando a perda composta da Equação (3):

$$
\mathcal{L} = \mathcal{L}_{\mathrm{FM}} + w_{\mathrm{margin}}\!\big(\mathcal{L}_{\mathrm{margin}} + w_{\mathrm{floor}}\mathcal{L}_{\mathrm{floor}}\big) + w_{\mathrm{ortho}}\mathcal{L}_{\mathrm{ortho}} + w_{\mathrm{geom}}\mathcal{L}_{\mathrm{geom}} + w_{\mathrm{oracle}}\mathcal{L}_{\mathrm{oracle}} + w_{\mathrm{L16}}\mathcal{L}_{\mathrm{L16}}.
\tag{3}
$$

Aqui, $\mathcal{L}_{\mathrm{FM}}$ é o *flow matching* balanceado por tarefa; $\mathcal{L}_{\mathrm{margin}}$ (0,35) e $\mathcal{L}_{\mathrm{floor}}$ (0,05 sob $\alpha = 0$) impõem separação contra latentes trocados; e $\mathcal{L}_{\mathrm{L16}}$ (`w_L16` = 0,05) ancora a camada 16. Enquanto a receita legada impunha ortogonalidade inter-tarefa (`w_ortho` = 0,25), a **calibração revisada** fixa `w_ortho` = 0,0 e combina 2 paráfrases sorteadas por amostra a partir do conjunto de 5 paráfrases de treino por tarefa em [0..7], preservação geométrica (`w_geom` = 0,5, perda final 0,0010–0,0019) e destilação MSE contra o campo de velocidade do mesmo receptor congelado sob texto oráculo (`w_oracle` = 1,0, MSE final 0,0133–0,0203 em treino e 0,0445–0,0864 em validação). O checkpoint ótimo é escolhido a cada 2 épocas estritamente sobre `val_records` de [0..7]. Em regime fechado com R = 50, cada janela de 50 passos executa 1 ciclo lento e 5 *chunks* rápidos do SmolVLA (~94 ms por *chunk* sob `dual_pass` vs. 77,40 ms em passagem única), mantendo a inferência bem acima do teto fixo de 20 Hz do simulador (50 ms/passo).

---

## 5. Resultados e Avaliação

Avaliamos sequencialmente causalidade nas duas suítes, efeito dos componentes de calibração sobre a geometria latente, compressão do gargalo $K$ e eficiência de sistemas ponta a ponta.

### 5.1 Validação Causal nas Duas Suítes e Redirecionamento Direcional

A Tabela 4 e a Figura 2 sintetizam o desempenho em malha fechada (10 sementes). Nas tarefas calibradas [0..7], 8B XAttn K=32 atinge 82,5% (66/80) em LIBERO-Goal e 88,8% (71/80) em LIBERO-Spatial, retendo 78,8% (63/80) e 85,0% (68/80) em paráfrases inéditas — próximo ao teto de texto oráculo (90,0% e 86,2%). Em contraste, `text_comm` (8B, livre *zero-shot*, 0 parâmetros treinados) obtém 22,5% em LIBERO-Goal ($\Delta = +60{,}0$ pp, $p_{\mathrm{Holm}} = 2{,}72\times10^{-13}$) e 13,8% em LIBERO-Spatial ($\Delta = +75{,}0$ pp, $p_{\mathrm{Holm}} = 8{,}20\times10^{-17}$). Em LIBERO-Spatial, o emissor textual gerou apenas 19 mensagens distintas nas 10 tarefas, repetindo *"pick up black bowl and place on plate"* em 7/10 tarefas — colapso referencial superado pelo canal contínuo.

**Tabela 4 — Comparação mestre nas duas suítes (10 sementes; IC 95% de Wilson; família Holm $m = 5$ por suíte).**

| Condição | Goal Calibradas [0..7] | Goal Não calibr. [8, 9] | Spatial Calibradas [0..7] | Spatial Não calibr. [8, 9] |
| :--- | :---: | :---: | :---: | :---: |
| Ambíguo (sem ponte, $\alpha = 0$) | 0,0% [0,0; 4,6] (0/80) | 5,0% [0,9; 23,6] (1/20) | 0,0% [0,0; 4,6] (0/80) | 0,0% [0,0; 16,1] (0/20) |
| `norm_matched_noise`* | 0,0% [0,0; 4,6] (0/80) | 0,0% [0,0; 16,1] (0/20) | — | — |
| Nulo aprendido (`learned_null`) | 2,5% [0,7; 8,7] (2/80) | 5,0% [0,9; 23,6] (1/20) | 12,5% [6,9; 21,5] (10/80) | 0,0% [0,0; 16,1] (0/20) |
| Latente trocado (`latent_bridge_swapped`) | 0,0% [0,0; 4,6] (0/80) | 0,0% [0,0; 16,1] (0/20) | 16,2% [9,7; 25,8] (13/80) | 0,0% [0,0; 16,1] (0/20) |
| `text_comm` (8B, *zero-shot*, 0 parâm.) | 22,5% [14,7; 32,8] (18/80) | 45,0% [25,8; 65,8] (9/20) | 13,8% [7,9; 23,0] (11/80) | 0,0% [0,0; 16,1] (0/20) |
| LatentBridge Correto (8B XAttn K=32) | 82,5% [72,7; 89,3] (66/80) | 0,0% [0,0; 16,1] (0/20) | 88,8% [80,0; 94,0] (71/80) | 0,0% [0,0; 16,1] (0/20) |
| LatentBridge Paráfrase (8B XAttn K=32) | 78,8% [68,6; 86,3] (63/80) | 0,0% [0,0; 16,1] (0/20) | 85,0% [75,6; 91,2] (68/80) | 0,0% [0,0; 16,1] (0/20) |
| LatentBridge Compacto (8B MLP-Pool K=4 Dual) | 81,2% [71,3; 88,3] (65/80) | 0,0% [0,0; 16,1] (0/20) | 82,5% [72,7; 89,3] (66/80) | 0,0% [0,0; 16,1] (0/20) |
| LatentBridge Paráfrase (8B MLP-Pool K=4 Dual) | 77,5% [67,2; 85,3] (62/80) | 0,0% [0,0; 16,1] (0/20) | 76,2% [65,9; 84,2] (61/80) | 0,0% [0,0; 16,1] (0/20) |
| Texto Oráculo (SmolVLA) | 90,0% [81,5; 94,8] (72/80) | 90,0% [69,9; 97,2] (18/20) | 86,2% [77,0; 92,1] (69/80) | 80,0% [58,4; 91,9] (16/20) |

*\*Avaliado em LIBERO-Goal (10 sementes: 0/80 calibradas, 0/20 não calibradas; piloto 3 sementes: 0/24, 0/6).*

Os quatro controles confirmam causalidade estrita: em LIBERO-Goal, `vla_alone_ambiguous`, `norm_matched_noise` e `latent_bridge_swapped` marcam 0/80 e `learned_null` marca 2/80 ($p_{\mathrm{Holm}} = 4{,}34\times10^{-19}$); em LIBERO-Spatial, XAttn K=32 supera `learned_null` (12,5%) e `latent_bridge_swapped` (16,2%) com $p_{\mathrm{Holm}} \le 2{,}78\times10^{-17}$. Sob `latent_bridge_swapped` em LIBERO-Goal, as sondas `robosuite` registram **30/30 (100,0%)** de redirecionamento físico direcional nos alvos {0, 5, 7} (e 48–50/50, 96%–100%, no conjunto estendido {0, 1, 3, 5, 7}, contra 0/30 e 0/50 em `learned_null`), contrastando com **0/100 conclusões BDDL completas** do alvo trocado. A variante 8B MLP-Pool K=4 Dual obtém 81,2% canônico e 77,5% paráfrase em LIBERO-Goal (n+/n− = 6/7 em pares discordantes distintos frente a XAttn K=32, $p_{\mathrm{Holm}} = 1{,}00$). O *bootstrap* estratificado e por *clusters* de tarefa (B = 10.000) preservou integralmente todas as conclusões principais (19/20 concordâncias). Nas tarefas não calibradas [8, 9], todas as pontes obtiveram **0,0% (0/20)**, frente a 45,0% (9/20) de `text_comm` em LIBERO-Goal.

![Comparação mestre em malha fechada nas duas suítes LIBERO-Goal e LIBERO-Spatial](../../outputs/figures/pt/fig01_master_dual_suite_comparison.png)  
*Figura 2 — Comparação mestre em LIBERO-Goal (a) e LIBERO-Spatial (b) em 10 sementes (IC 95% de Wilson; colchetes: McNemar exato com ajuste de Holm, $m = 5$ por suíte).*

### 5.2 Ablação dos Componentes de Calibração e Geometria Latente

A Figura 3 apresenta a ablação sobre LIBERO-Goal [0..7] e o deslocamento geométrico correspondente (100 amostras balanceadas de validação). Por auditoria forense via sondas físicas, as execuções de paráfrase dos dois baselines legados foram excluídas das comparações entre receitas devido a um desalinhamento no mapa de prompts em cinco tarefas do YAML legado (nas tarefas alinhadas {0, 6, 7}, o baseline já marcava 22/30 = 73,3%, frente a 23/30 = 76,7% em Paráfrases + orto. e 21/30 = 70,0% na calibração revisada completa).

Nos prompts canônicos, o sucesso passa de 77,5% (Baseline warm-start) e 80,0% (Baseline do zero) para 78,8% (Paráfrases + orto.), 75,0% (Paráfrases + geom. sem oráculo) e 82,5% (Calibração revisada completa). Sob o mapa alinhado de paráfrases, Paráfrases + orto. marca 78,8% (63/80), a troca para `w_geom` = 0,5 sem oráculo recua para 70,0% (56/80, $p = 0{,}1671$) e a inclusão de `w_oracle` = 1,0 restaura 78,8% (63/80, $p = 0{,}1185$) enquanto eleva o canônico para 82,5% ($p = 0{,}1460$). Geometricamente (Figura 3b), abandonar `w_ortho` = 0,25 desloca o cosseno médio entre centróides de **−0,107** (across-task eRank = 7,26) para **+0,968** (eRank = 3,31) sem oráculo e **+0,959** (eRank = 3,51) na calibração completa, elevando a utilização intrapacote de 39,0% para 50,4% enquanto a destilação do oráculo recompõe a precisão motora sem desfazer a compacidade espectral.

![Ablação dos componentes de calibração e deslocamento geométrico entre tarefas](../../outputs/figures/pt/fig06_calibration_ablation_and_geometry.png)  
*Figura 3 — (a) Ablação dos componentes em LIBERO-Goal [0..7], restringindo paráfrases às três variantes com mapa alinhado. (b) Deslocamento do cosseno entre centróides e do across-task eRank frente à referência $K = 4$.*

### 5.3 Compressão do Gargalo ($K$), Posto Efetivo e Limite em $K = 1$

Na varredura de K = 32 (60,00 KiB) até K = 1 (1,88 KiB, Figura 4), K = 8 (82,5% / 78,8%, $\Delta_{\min,\mathrm{NI}} = 6{,}5$ pp) e K = 4 (86,2% / 78,8%, 7,50 KiB, compressão de 8×) satisfazem não-inferioridade formal frente a K = 32 à margem de 10 pp (Tango $\alpha_{\mathrm{sig}} = 0{,}05$: $\Delta_{\min,\mathrm{NI}} = 3{,}4$ pp em canônico e 9,1 pp em paráfrase). Abaixo de K = 4, ocorre degradação progressiva: K = 2 cai para 71,2% canônico ($\Delta = -11{,}2$ pp, $p = 0{,}0225$, $p_{\mathrm{Holm}} = 0{,}0674$, $m = 4$) e 68,8% paráfrase, falhando NI mesmo em 15 pp ($\Delta_{\min,\mathrm{NI}} = 19{,}2$ pp); K = 1 cai para 66,2% canônico ($p = 0{,}0044$, $p_{\mathrm{Holm}} = 0{,}0177$, com IC *cluster* marginal [−38,8; 0,0]) e 60,0% paráfrase ($p = 0{,}0015$, IC *cluster* [−35,0; −6,2]).

O joelho em $K = 4$ conecta duas assinaturas espectrais: a utilização intrapacote (within-packet eRank/K) sobe de 50,4% (16,12/32) para 93,5% (XAttn K=4) e 99,5%–99,8% (MLP-Pool K=4), enquanto o **across-task eRank dos centróides mede 3,51 em $K = 32$ e 3,49 em $K = 4$**. Assim, uma variedade de posto efetivo ≈ 3,5 sobre oito tarefas fechadas acomoda-se em 4 tokens sem implicar universalidade para domínios maiores. Já a queda em $K = 1$ decorre da perda de roteamento dependente da *query* entre chaves latentes ($\mathrm{softmax} = 1$ sobre um único token), embora o vetor $Z_1 = \Phi_\theta(\tilde{H})$ permaneça dependente da entrada (66,2% vs. 2,5% em `learned_null`, elevando o across-task eRank para 4,84).

![Curva taxa-distorção da compressão do canal latente de K=32 até K=1](../../outputs/figures/pt/fig03_rate_distortion_compression.png)  
*Figura 4 — Curva taxa–distorção em LIBERO-Goal (8B XAttn Dual, calibradas [0..7]): sucesso (IC 95% de Wilson) versus $K$ e carga lógica BF16.*

### 5.4 Arquitetura, Camadas, Escala 8B vs. 4B e Eficiência Ponta a Ponta

Em 8B K=32, MLP-Pool (85,0% / 83,8%) exige 71,35M parâmetros, mas em K = 4 reduz-se a 16,27M (8B) e 14,70M (4B) com latência de 0,17–0,20 ms. Quanto à profundidade, L18 isolada (83,8% / 78,8%) supera numericamente L36 (76,2% / 73,8%), respaldando a saída antecipada física em 18 camadas [23]. Ao reduzir o emissor para Qwen3-VL-4B, `text_comm` colapsa para **1,2% (1/80)** emitindo comandos verbosos de garra, enquanto a interface latente preserva 81,2% / 80,0% (4B XAttn K=32) e **81,2% / 77,5% em 4B MLP-Pool K=4 EE**, satisfazendo não-inferioridade à margem de 10 pp frente a 8B XAttn K=32 em LIBERO-Goal ($\Delta_{\min,\mathrm{NI}} = 7{,}5$ pp canônico e 9,7 pp paráfrase; diferenças Dual vs. EE têm $p > 0{,}10$).

A Tabela 5 e a Figura 5 detalham as latências por estágio medidas com eventos CUDA sincronizados. A variante 4B MLP-Pool K=4 EE reduz o estágio lento em **6,47×** frente a `text_comm` 8B (88,22 $\to$ 13,63 ms, somando 13,46 ms de *prefill* e 0,17 ms de ponte; ganho de *prefill* de 1,55× no 4B e 1,66× no 8B) e, em malha fechada (8B), a eliminação da decodificação reduz o P99 do ciclo lento em **4,65×**, de **179,62 ms** para **38,65 ms** [33]. Contudo, o *throughput* ponta a ponta em malha fechada é dominado pelo *chunk* motor do SmolVLA (~94 ms sob `dual_pass` frente a 77,40 ms em passagem única, além do teto fixo de 20 Hz do simulador); como `text_comm` opera nativamente em $\alpha = 0$ sem segundo passe e seu *chunk* em passagem única não foi perfilado separadamente, medir o *throughput* nativo de `text_comm` em passagem única permanece necessário antes de reivindicar ganho líquido ponta a ponta sobre texto. Em memória, a saída antecipada corta a VRAM alocada pós-poda para **5,85 GiB** (−36,7%, 4B) e **9,69 GiB** (−44,1%, 8B), mantendo porém a VRAM reservada de pico no carregamento em **9,18 GiB** e **17,25 GiB**. Na cadência de atualização, R = 50 atinge 83,8% (67/80 vs. 82,5% na execução principal; n+/n− = 7/6, $p = 1{,}00$, variação estocástica do *flow matching*), acima de R = 10 (81,2%), R = 20 (78,8%) e `static t0` (71,2%).

**Tabela 5 — Eventos CUDA diretamente medidos por estágio (RTX 5090, 200 iterações após 20 de aquecimento) e sucesso em LIBERO-Goal.**

| Configuração | Cam. | Estágio lento médio / P99 (ms) | Ponte (ms) | `fast_chunk` `dual_pass` (ms)* | VRAM aloc. (GiB) | VRAM res. (GiB) | Calibr. [0..7] | Paráf. [0..7] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 8B XAttn K=32 Dual | 36 | 35,61 / 38,19 | 0,35 | 94,01 | 17,34 | 17,39 | 82,5% | 78,8% |
| 8B XAttn K=4 Dual | 36 | 35,61 / 38,19 | 0,30 | 94,01 | 17,34 | 17,39 | 86,2% | 78,8% |
| 8B MLP-Pool K=4 Dual | 36 | 35,61 / 38,19 | 0,20 | 94,01 | 17,34 | 17,39 | 81,2% | 77,5% |
| 8B MLP-Pool K=4 EE | 18 | 21,46 / 23,84 | 0,19 | 94,49 | 9,69 | 17,25 | 73,8% | 76,2% |
| 4B XAttn K=32 Dual | 36 | 20,81 / 22,03 | 0,33 | 94,11 | 9,24 | 9,29 | 81,2% | 80,0% |
| 4B MLP-Pool K=4 Dual | 36 | 20,81 / 22,03 | 0,18 | 94,11 | 9,24 | 9,29 | 73,8% | 73,8% |
| 4B MLP-Pool K=4 EE | 18 | 13,46 / 13,95 | 0,17 | 94,00 | 5,85 | 9,18 | 81,2% | 77,5% |
| `text_comm` 8B | 36 | 88,22 / 90,88 | 0,00 | — | 17,34 | 17,39 | 22,5% | — |
| `text_comm` 4B | 36 | 83,70 / 87,19 | 0,00 | — | 9,24 | 9,29 | 1,2% | — |

*\*`fast_chunk` reflete execução `dual_pass` (94,00–94,49 ms; em passagem única sem segundo passe, 77,40 ms). Como `text_comm` executa nativamente em $\alpha = 0$ sem segundo passe e seu *chunk* em passagem única não foi perfilado separadamente, indica-se `—`.*

![Fronteira de Pareto latência-acurácia-VRAM e ganhos de escala e saída antecipada](../../outputs/figures/pt/fig04_pareto_latency_accuracy_vram.png)  
*Figura 5 — (a) Fronteira de Pareto latência $\times$ acurácia $\times$ VRAM alocada em LIBERO-Goal. (b) Escala 8B vs. 4B (latente vs. texto) e ganhos de VRAM alocada e *prefill* via saída antecipada em 18 camadas.*

---

## 6. Discussão e Limitações

A síntese dos resultados positivos e negativos delimita com clareza o alcance operacional e científico da interface proposta.

### 6.1 Fronteira em Domínio Fechado e Separabilidade Discreta

O limite estrutural central é o desempenho nulo (0/20) em tarefas não calibradas [8, 9]. Mesmo expandindo a calibração para 28 tarefas multi-suíte, o treino desbalanceado diluiu LIBERO-Goal [0..7] para 53,8% ($p_{\mathrm{Holm}} = 2{,}26\times10^{-5}$), e a versão balanceada com destilação recuperou 80,0% / 81,2% em [0..7] mantendo **0/20** em [8, 9]. Em consonância com a *Hipótese Aristotélica das Representações* [36] e os limites críticos de *Model Stitching* [37], [38], uma ponte leve costura vizinhanças locais calibradas sem induzir alinhamento global *zero-shot*: na Tarefa 8 (*put the bowl on the plate*), o efetuador é atraído ao fogão (0,178 m vs. 0,363 m no oráculo, $p = 0{,}000183$), um atrator calibrado vizinho.

Adicionalmente, uma sonda linear em CPU (StandardScaler + LogisticRegression) sobre os estados médios de Qwen3-VL-8B em $t = 0$ (treinada apenas nos *shards* de treino de [0..7]) alcançou **100,0% (32/32)** em validação canônica e **99,7% (287/288)** em paráfrases inéditas (98,6% em L18, 100,0% em L36). Isso evidencia com honestidade que, em um domínio fechado de 8 tarefas com catálogo textual fixo, um roteador discreto de 3 bits poderia selecionar prompts canônicos em $t = 0$. Interfaces latentes contínuas seguem relevantes por dispensarem catálogos textuais fechados, suportarem modulação temporal em malha fechada (em que R = 50 apresentou tendência numérica acima de `static_t0`: +12,5 pp; $p = 0{,}064$, $p_{\mathrm{Holm}} = 0{,}383$, sem significância estatística sob $N = 80$) e acomodarem intenções espaciais difíceis de verbalizar; o confronto direto em malha fechada contra roteadores de 3 bits e baselines textuais *few-shot* constitui trabalho futuro relevante para delimitar o alcance do canal contínuo.

### 6.2 Desambiguação Espacial, *Sinks* Residuais e Auditoria Forense

Em LIBERO-Spatial, MLP-Pool K=4 recua −6,2 pp em canônico (82,5% vs. 88,8%) e −8,8 pp em paráfrase (76,2% vs. 85,0%), **falhando a não-inferioridade a 10 pp** ($\Delta_{\min,\mathrm{NI}} = 14{,}3$ e 18,0 pp), coerente com a perda de localidade sob *pooling* global apontada por *Honeybee* [18] e *Nüwa* [19]. As taxas não nulas de `learned_null` (10,0%–12,5%) e `latent_bridge_swapped` (10,0%–16,2%) nas Tarefas 0 e 3 confirmam *priors* visuais do receptor [27].

A auditoria pós-Token-0 (200 amostras, 34.475 tokens) revelou que, embora 8B L18 fique livre de *sinks* (Max/Med = 1,79×, PC1 = 11,00%), Qwen3-VL-4B L18 retém um *sink* secundário (máximo = 13.269,01, 265,82×, PC1 = 99,71%, dissipado em L36 para 1,27×, PC1 = 26,78%), parcialmente absorvido pela normalização da ponte. Em nível forense, os 2/80 sucessos de `learned_null` em LIBERO-Goal concentram-se nas tarefas de topo de armário (2 e 4, *prior* visual), enquanto a variação entre execuções repetidas de `text_comm` na Tarefa 8 (9/10 na avaliação principal frente a 8/10 na avaliação de cadência, com 0/10 na Tarefa 9 em ambas) decorre da estocasticidade do *flow matching* em 3 sementes sob comando textual idêntico.

### 6.3 Segurança, Falha do Roteamento OOD Ingênuo e Ameaças à Validade

Embora o *gate* *fail-closed* ($\alpha = 0$) impeça regressões silenciosas, operar em domínio aberto requer detecção OOD confiável — questão afim à divergência texto–ação [34] e à estimação de falhas no receptor [35]. Um roteador híbrido auxiliar baseado no cosseno máximo em $t = 0$ aos protótipos calibrados ($q = 0{,}05$, $\tau = 0{,}290$) falhou inteiramente: **AUROC = 0,465** (calibradas vs. não calibradas) e 0,405 (paráfrases), **TPR = 0,0%** e **FPR = 8,8%** (reduzindo o sucesso global para 60,0%–61,0%), pois a cena visual compartilhada de cozinha em $t = 0$ domina a representação média e sobrepõe os escores.

Como ameaças à validade, destacam-se: (i) avaliação restrita à simulação (MuJoCo/LIBERO); (ii) receptor pré-treinado em LIBERO; (iii) validação em um único par de famílias (Qwen3-VL $\to$ SmolVLA); (iv) pico transitório de VRAM reservada no carregamento (9,18 / 17,25 GiB), que exige serialização pré-truncada para hardware de 6–8 GiB; (v) carga útil lógica em BF16 (7,50 KiB) sem medição de transporte em rede física; e (vi) ausência de perfilamento isolado do *chunk* motor de `text_comm` em passagem única nativa ($\alpha = 0$), necessário para comparar *throughput* líquido ponta a ponta frente a `dual_pass` (~94 ms vs. 77,40 ms em passagem única).

---

## 7. Considerações Finais

Os 13.736 episódios avaliados em LIBERO-Goal e LIBERO-Spatial demonstram que uma ponte latente leve com injeção protegida `dual_pass` viabiliza comunicação causal confiável entre Qwen3-VL e SmolVLA com pesos congelados em domínio fechado [0..7]. A interface supera quatro controles causais e a decodificação textual livre *zero-shot* (82,5% vs. 22,5% em Goal; 88,8% vs. 13,8% em Spatial), com 30/30 episódios avaliados por sondas diretas confirmando redirecionamento físico direcional sob latente trocado e garantia exata de não-regressão em $\alpha = 0$. A compressão para $K = 4$ tokens (7,50 KiB, 8×, compatível com o across-task eRank = 3,51) e a combinação 4B MLP-Pool K=4 EE (18 camadas) atingem não-inferioridade à margem de 10 pp em LIBERO-Goal, reduzindo o estágio lento em 6,47× (13,63 ms), a latência P99 em 4,65× (38,65 ms no 8B) e a VRAM alocada pós-poda para 5,85 GiB (9,18 GiB no carregamento). Como o *throughput* em malha fechada permanece limitado pelo *chunk* motor do SmolVLA (~94 ms sob `dual_pass` vs. 77,40 ms em passagem única, além do simulador a 20 Hz), medir nativamente `text_comm` em passagem única permanece necessário antes de reivindicar ganho líquido ponta a ponta sobre texto.

Com igual rigor, o estudo caracteriza os limites que definem a fronteira do método: falha integral (0/20) em tarefas não calibradas [8, 9], perda espacial sob MLP-Pool K=4 em LIBERO-Spatial, ineficácia de roteamento OOD por cosseno visual-textual em $t = 0$ (AUROC = 0,465) e separabilidade linear das oito tarefas no emissor em $t = 0$. Tais resultados estabelecem um quadro empírico e mecanicista sólido sobre o papel e os limites da calibração de interfaces latentes entre modelos fundacionais congelados na robótica hierárquica.

---

## 8. Referências

[1] H. Liu *et al.*, "Beyond tokens: A unified framework for latent communication in LLM-based multi-agent systems," *arXiv preprint arXiv:2606.05711*, 2026.

[2] C. Pham, B. Liu, Y. Yang, Z. Chen, T. Liu, J. Yuan, B. A. Plummer, Z. Wang, and H. Yang, "Let models speak ciphers: Multiagent debate through embeddings," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2024.

[3] V. Ramesh and K. Li, "Communicating activations between language model agents," in *Proc. Int. Conf. Machine Learning (ICML)*, arXiv:2501.14082, 2025.

[4] Z. Du, R. Wang, H. Bai, Z. Cao, X. Zhu, Y. Cheng, B. Zheng, W. Chen, and H. Ying, "Enabling agents to communicate entirely in latent space," in *Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL)*, arXiv:2511.09149, 2026.

[5] J. Zou *et al.*, "Latent collaboration in multi-agent systems," in *Proc. Int. Conf. Machine Learning (ICML)*, arXiv:2511.20639, 2026.

[6] Y. Shentu, P. Wu, A. Rajeswaran, and P. Abbeel, "From LLMs to actions: Latent codes as bridges in hierarchical robot control," in *Proc. IEEE/RSJ Int. Conf. Intelligent Robots and Systems (IROS)*, 2024.

[7] J. Zhang, Y. Guo, X. Chen, Y.-J. Wang, Y. Hu, C. Shi, and J. Chen, "HiRT: Enhancing robotic control with hierarchical robot transformers," in *Proc. Conf. Robot Learning (CoRL)*, 2024.

[8] H. Chen, J. Liu, C. Gu, Z. Liu, R. Zhang, X. Li, X. He, Y. Guo, C.-W. Fu, S. Zhang, and P.-A. Heng, "Fast-in-Slow: A dual-system VLA model unifying fast manipulation within slow reasoning," in *Advances in Neural Information Processing Systems (NeurIPS)*, arXiv:2506.01953, 2025.

[9] D. Driess, J. Springenberg, B. Ichter, L. Yu, A. Li-Bell, K. Pertsch, A. Z. Ren, H. Walke, Q. Vuong, L. X. Shi, and S. Levine, "Knowledge insulating vision-language-action models: Train fast, run fast, generalize better," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 38, pp. 102867–102888, arXiv:2505.23705, 2025.

[10] S. Choi, J. Jung, S. Kim, Y. Lee, and Y. Yu, "PonderPounce: A pretrained MLLM as an episode context engine for robot control," *arXiv preprint arXiv:2608.24115*, 2026.

[11] L. X. Shi, B. Ichter, M. Equi, L. Ke, K. Pertsch, Q. Vuong, J. Tanner, A. Walling, H. Wang, N. Fusai, A. Li-Bell, D. Driess, L. Groom, S. Levine, and C. Finn, "Hi Robot: Open-ended instruction following with hierarchical vision-language-action models," in *Proc. Int. Conf. Machine Learning (ICML)*, 2025.

[12] Y. Li, Y. Deng, J. Zhang, J. Jang, I. Memmel, R. Yu, C. R. Garrett, F. Ramos, D. Fox, A. Li, A. Gupta, and A. Goyal, "HAMSTER: Hierarchical action models for open-world robot manipulation," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2025.

[13] M. Shukor, D. Aubakirova, F. Capuano, P. Kooijmans, S. Palma, A. Zouitine, M. Aractingi, C. Pascal, M. Russi, A. Marafioti, S. Alibert, M. Cord, T. Wolf, and R. Cadene, "SmolVLA: A vision-language-action model for affordable and efficient robotics," *arXiv preprint arXiv:2506.01844*, 2025.

[14] S. Bai *et al.*, "Qwen3-VL technical report," *arXiv preprint arXiv:2511.21631*, 2025.

[15] J.-B. Alayrac *et al.*, "Flamingo: A visual language model for few-shot learning," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 35, pp. 23716–23736, 2022.

[16] H. Liu, C. Li, Y. Li, and Y. J. Lee, "Improved baselines with visual instruction tuning," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, pp. 26296–26306, 2024.

[17] B. McKinzie *et al.*, "MM1: Methods, analysis & insights from multimodal LLM pre-training," in *Proc. Eur. Conf. Computer Vision (ECCV)*, 2024.

[18] J. Cha, W. Kang, J. Mun, and B. Roh, "Honeybee: Locality-enhanced projector for multimodal LLM," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, pp. 13817–13827, 2024.

[19] Y. Huang, F. Ma, Y. Shao, J. Guo, Z. Yu, L. Cui, and Q. Tian, "Nüwa: Mending the spatial integrity torn by VLM token pruning," in *Proc. Int. Conf. Learning Representations (ICLR)*, arXiv:2602.02951, 2026.

[20] M. Sun, X. Chen, J. Z. Kolter, and Z. Liu, "Massive activations in large language models," in *Proc. Conf. Language Modeling (COLM)*, 2024.

[21] X. Gu, T. Pang, C. Du, Q. Liu, F. Zhang, C. Du, Y. Wang, and M. Lin, "When attention sink emerges in language models: An empirical view," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2025.

[22] S. Kang, J. Kim, J. Kim, and S. J. Hwang, "See what you are told: Visual attention sink in large multimodal models," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2025.

[23] O. Skean, M. R. Arefin, D. Zhao, N. Patel, J. Naghiyev, Y. LeCun, and R. Shwartz-Ziv, "Layer by layer: Uncovering hidden representations in language models," in *Proc. Int. Conf. Machine Learning (ICML)*, 2025.

[24] Z. Wu, X. V. Yu, D. Yogatama, J. Lu, and Y. Kim, "The semantic hub hypothesis: Language models share semantic representations across languages and modalities," in *Proc. Int. Conf. Learning Representations (ICLR)*, arXiv:2411.04986, 2025.

[25] O. Roy and M. Vetterli, "The effective rank: A measure of effective dimensionality," in *Proc. 15th Eur. Signal Processing Conf. (EUSIPCO)*, pp. 606–610, 2007.

[26] B. Liu, Y. Zhu, C. Gao, Y. Feng, Q. Liu, Y. Zhu, and P. Stone, "LIBERO: Benchmarking knowledge transfer for lifelong robot learning," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.

[27] B. Grant, X. Zhao, and P. Wang, "Not all features are created equal: A mechanistic study of vision-language-action models," in *Advances in Neural Information Processing Systems (NeurIPS)*, arXiv:2603.19233, 2026.

[28] R. Agarwal, M. Schwarzer, P. S. Castro, A. C. Courville, and M. G. Bellemare, "Deep reinforcement learning at the edge of the statistical precipice," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 34, pp. 29304–29320, 2021.

[29] L. D. Brown, T. T. Cai, and A. DasGupta, "Interval estimation for a binomial proportion," *Statistical Science*, vol. 16, no. 2, pp. 101–133, 2001.

[30] Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.

[31] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979.

[32] T. Tango, "Equivalence test and confidence interval for the difference in proportions for the paired-sample design," *Statistics in Medicine*, vol. 17, no. 8, pp. 891–908, 1998.

[33] J. Dean and L. A. Barroso, "The tail at scale," *Communications of the ACM*, vol. 56, no. 2, pp. 74–80, 2013.

[34] Z. Feng *et al.*, "Say the same, act differently: Diagnosing and steering text-action divergence in reasoning VLAs," in *Advances in Neural Information Processing Systems (NeurIPS)*, arXiv:2611.04166, 2026.

[35] Q. Gu *et al.*, "SAFE: Multitask failure detection for vision-language-action models," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 38, arXiv:2506.09937, 2025.

[36] F. Gröger, S. Wen, and M. Brbić, "Revisiting the Platonic representation hypothesis: An Aristotelian view," in *Proc. Int. Conf. Machine Learning (ICML)*, PMLR vol. 306, arXiv:2602.14486, 2026.

[37] Y. Bansal, P. Nakkiran, and B. Barak, "Revisiting model stitching to compare neural representations," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 34, pp. 225–236, 2021.

[38] D. Smith, H. Mannering, and A. Marcu, "Functional alignment can mislead: Examining model stitching," in *Proc. Int. Conf. Machine Learning (ICML)*, PMLR vol. 267, pp. 55972–55998, 2025.
