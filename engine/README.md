# Núcleo `latent_bridge` (`engine/`)

O pacote **`latent_bridge`** reúne a implementação pura e reutilizável da arquitetura **LatentBridge**, completamente **desacoplada de LIBERO, MuJoCo e Robosuite**. Essa fronteira unidirecional (`benchmarks -> engine`) é verificada automaticamente em CI por [`tests/unit/test_import_boundaries.py`](../tests/unit/test_import_boundaries.py).

---

## Mapa de Módulos

| Subpacote | Arquivos principais | Responsabilidade |
| :--- | :--- | :--- |
| `latent_bridge.bridges` | [`hierarchical.py`](latent_bridge/bridges/hierarchical.py), [`mlp_pool.py`](latent_bridge/bridges/mlp_pool.py), [`factory.py`](latent_bridge/bridges/factory.py) | `LatentBridge` (`cross_attention` e `mlp_pool`), `MLPPoolBridge`, `layer_mode` (`dual`, `layer0_only`, `layer1_only`), `build_bridge()` e `load_bridge_from_checkpoint(..., strict=True)`. |
| `latent_bridge.agents` | [`qwen3_sender.py`](latent_bridge/agents/qwen3_sender.py), [`smolvla_wrapper.py`](latent_bridge/agents/smolvla_wrapper.py) | `Qwen3VLSender` (extração em *prefill* único, remoção do Token 0, *early-exit* em `L18`, `text_comm`) e `ProtectedSmolVLALatentWrapper` (máscara 2D assimétrica, portão $\alpha$ em `dual_pass` e suíte de integridade 6/6). |
| `latent_bridge.controllers` | [`dual_rate.py`](latent_bridge/controllers/dual_rate.py) | `DualRateVLMVLAController`, `DualRateConfig`, `SlowContext` e `VLAExecutionFeedback` (controle hierárquico $N:1$ com detecção de *stall* e perturbação). |
| `latent_bridge.core` | [`contracts.py`](latent_bridge/core/contracts.py), [`manifests.py`](latent_bridge/core/manifests.py), [`config.py`](latent_bridge/core/config.py) | `LatentMessage` (guardas `isfinite` e norma $\ell_2$), `ArtifactManifest` / `CheckpointManifest` (`schema_version = "1.0.0"`, validação *fail-closed*) e carregador de perfis de hardware/caminhos (`LATENT_BRIDGE_*`). |
| `latent_bridge.training` | [`flow_calibration.py`](latent_bridge/training/flow_calibration.py), [`checkpoint.py`](latent_bridge/training/checkpoint.py) | Calibração por *flow matching* com receptor 100% congelado (`assert_receiver_frozen`), `AlphaGate`, preservação geométrica (`w_geom`), destilação do oráculo (`w_oracle`) e salvamento atômico com manifesto. |
| `latent_bridge.data` | [`sender_cache.py`](latent_bridge/data/sender_cache.py) | `ShardedSenderCacheWriter` / `ShardedSenderCacheReader` para *shards* `bfloat16` com validação de manifesto. |
| `latent_bridge.runtime` | [`device.py`](latent_bridge/runtime/device.py) | Detecção de GPU/capacidade de computação, política de atenção (`sdpa`/`eager`) e temporização CUDA sincronizada. |

---

## Uso Mínimo em Python (CPU ou GPU)

```python
import torch
from latent_bridge.bridges import LatentBridgeConfig, build_bridge
from latent_bridge.core import LatentMessage

# 1. Instanciar ponte compacta 4B MLP-Pool K=4 Early-Exit (L18)
cfg = LatentBridgeConfig(
    d_in=2560,
    d_bottleneck=1024,
    d_out=960,
    num_latents=4,
    bridge_type="mlp_pool",
    layer_mode="layer0_only",
)
bridge = build_bridge(cfg).eval()

# 2. Projetar estados ocultos do emissor [B, L, S, d_in] -> [B, K, 960]
sender_states = torch.randn(2, 2, 171, 2560)
valid_mask = torch.ones(2, 171, dtype=torch.bool)
with torch.no_grad():
    z = bridge(sender_states, valid_mask)

# 3. Validar contrato fail-closed (dimensões, finitude e norma L2 por token)
msg = LatentMessage(tensor=z, layer_indices=(18,), sender_model_id="Qwen/Qwen3-VL-4B-Instruct")
msg.validate(expected_batch_size=2, expected_k=4, expected_dim=960, min_token_l2_norm=0.5)
print(f"Pacote validado: shape={msg.shape}, payload BF16={z.to(torch.bfloat16).nbytes / 1024:.2f} KiB")
```

### Carregamento de Checkpoints `.pt` com Paridade `strict=True`

Todos os checkpoints `.pt` treinados na campanha RTX 5090 (tanto `cross_attention` com 25 chaves quanto `mlp_pool` com 12 chaves) carregam diretamente em CPU ou GPU sem conversão:

```python
from latent_bridge.bridges import load_bridge_from_checkpoint

artifact = load_bridge_from_checkpoint("checkpoints/libero_goal_pareto_4b_mlp_k4_earlyexit/best_bridge_libero_goal.pt")
print(artifact.config.bridge_type, artifact.config.num_latents, artifact.alpha)
```

Para a explicação completa dos 5 mecanismos internos, consulte [`docs/HOW_IT_WORKS.md`](../docs/HOW_IT_WORKS.md).
