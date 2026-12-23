"""Latent bridge modules mapping frozen VLM sender representations to receiver latents."""

from latent_bridge.bridges.factory import (
    LoadedBridgeArtifact,
    build_bridge,
    infer_bridge_config_from_state_dict,
    load_bridge_from_checkpoint,
)
from latent_bridge.bridges.hierarchical import (
    EXPECTED_BRIDGE_PARAM_COUNT,
    EXPECTED_BRIDGE_STATE_DICT_KEYS,
    VALID_BRIDGE_TYPES,
    VALID_LAYER_MODES,
    LatentBridge,
    LatentBridgeConfig,
)
from latent_bridge.bridges.mlp_pool import (
    EXPECTED_MLP_POOL_STATE_DICT_KEYS,
    MLPPoolBridge,
)

__all__ = [
    "EXPECTED_BRIDGE_PARAM_COUNT",
    "EXPECTED_BRIDGE_STATE_DICT_KEYS",
    "EXPECTED_MLP_POOL_STATE_DICT_KEYS",
    "LatentBridge",
    "LatentBridgeConfig",
    "LoadedBridgeArtifact",
    "MLPPoolBridge",
    "VALID_BRIDGE_TYPES",
    "VALID_LAYER_MODES",
    "build_bridge",
    "infer_bridge_config_from_state_dict",
    "load_bridge_from_checkpoint",
]
