"""Map-agnostic feature schema and round tensor extraction."""

from auto_observer.features.schema import (
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    OBS_STATE_FEATURES,
    PLAYER_FEATURES,
    compute_obs_state_features,
    weapon_to_category_index,
)

__all__ = [
    "EDGE_FEATURES",
    "GLOBAL_FEATURES",
    "OBS_STATE_FEATURES",
    "PLAYER_FEATURES",
    "compute_obs_state_features",
    "weapon_to_category_index",
]
