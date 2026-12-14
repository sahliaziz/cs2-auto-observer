"""Canonical feature schema for 4 Hz map-agnostic CS2 observer modeling."""

from __future__ import annotations

import numpy as np

WEAPON_CATEGORIES = (
    "sniper",   # AWP, SSG 08, SCAR-20, G3SG1
    "rifle",    # AK-47, M4A4, M4A1-S, Galil, FAMAS, AUG, SG 553
    "smg_heavy",  # MP9, MAC-10, MP7, MP5, UMP, P90, Bizon, shotguns, LMGs
    "pistol",   # Glock, USP, P2000, P250, Deagle, Five-SeveN, Tec-9, CZ, Dualies, R8
    "knife",    # Knife / Zeus
    "grenade",  # Flash, Smoke, HE, Molotov, Incendiary, Decoy
    "c4",       # C4 Explosive
)

_SNIPER_KEYS = ("awp", "ssg08", "scar20", "g3sg1")
_RIFLE_KEYS = ("ak47", "m4a1", "m4a4", "galil", "famas", "aug", "sg556", "sg553")
_SMG_HEAVY_KEYS = (
    "mp9", "mac10", "mp7", "mp5", "ump45", "p90", "bizon",
    "nova", "xm1014", "mag7", "sawedoff", "m249", "negev",
)
_PISTOL_KEYS = (
    "glock", "usp", "hkp2000", "p2000", "p250", "deagle",
    "fiveseven", "tec9", "cz75", "elite", "revolver",
)
_GRENADE_KEYS = ("flash", "smoke", "hegrenade", "molotov", "incgrenade", "incendiary", "decoy")
_C4_KEYS = ("c4", "bomb")


def weapon_to_category_index(weapon_name: str | None) -> int:
    """Map an awpy weapon string to one of the 7 WEAPON_CATEGORIES indices."""
    if not weapon_name:
        return 4  # knife/none default
    w = weapon_name.lower().replace("weapon_", "").replace(" ", "").replace("-", "").replace("_", "")
    if any(k in w for k in _SNIPER_KEYS):
        return 0
    if any(k in w for k in _RIFLE_KEYS):
        return 1
    if any(k in w for k in _SMG_HEAVY_KEYS):
        return 2
    if any(k in w for k in _PISTOL_KEYS):
        return 3
    if any(k in w for k in _GRENADE_KEYS):
        return 5
    if any(k in w for k in _C4_KEYS):
        return 6
    return 4


PLAYER_FEATURES: tuple[str, ...] = (
    # Vitals & Objective (11)
    "is_alive",
    "health_norm",
    "armor_norm",
    "has_helmet",
    "has_defuser",
    "has_bomb",
    "side_is_t",
    "is_clutcher",
    "is_planting",
    "is_defusing",
    "is_in_bomb_zone",
    # Movement & Stance (7)
    "speed_norm",
    "speed_xy_norm",
    "vel_z_norm",
    "is_crouched",
    "is_walking",
    "is_jumping",
    "yaw_angular_speed",
    # Weapon & Economy (13)
    "wep_sniper",
    "wep_rifle",
    "wep_smg_heavy",
    "wep_pistol",
    "wep_knife",
    "wep_grenade",
    "wep_c4",
    "is_scoped",
    "is_reloading",
    "equip_value_norm",
    "has_flash",
    "has_smoke",
    "has_he_or_molly",
    # 64-Tick Causal Combat Windows (14)
    "log_time_since_shot",
    "shots_05s",
    "shots_20s",
    "log_time_since_dmg_dealt",
    "dmg_dealt_20s",
    "log_time_since_dmg_taken",
    "dmg_taken_20s",
    "log_time_since_kill",
    "kills_in_round",
    "is_multikill_streak",
    "is_blinded",
    "flash_duration",
    "threw_util_15s",
    "flashed_enemy_20s",
    # Aggregated Spatial / Threat Proxies (15)
    "log_min_enemy_dist_3d",
    "log_second_enemy_dist_3d",
    "log_min_enemy_nav_dist",
    "enemies_within_800",
    "enemies_within_1600",
    "teammates_within_600",
    "has_geo_los",
    "has_clear_los",
    "has_future_los_05",
    "has_future_los_10",
    "min_aim_angle_to_enemy",
    "min_enemy_aim_angle_to_me",
    "max_closing_speed",
    "log_dist_to_bomb_3d",
    "log_dist_to_bomb_nav",
    # Identity-Agnostic Match Momentum (3)
    "match_kills_norm",
    "match_kd_smooth",
    "match_adr_norm",
)

EDGE_FEATURES: tuple[str, ...] = (
    "is_same_team",
    "both_alive",
    "log_dist_3d",
    "log_nav_dist",
    "has_geo_los",
    "has_clear_los",
    "has_future_los_05",
    "has_future_los_10",
    "aim_angle_i_to_j_norm",
    "aim_angle_j_to_i_norm",
    "closing_speed_norm",
    "recent_dmg_i_to_j_3s",
    "i_killed_j_3s",
)

GLOBAL_FEATURES: tuple[str, ...] = (
    "time_since_freeze_end_norm",
    "round_time_remaining_norm",
    "is_bomb_planted",
    "time_since_plant_norm",
    "bomb_time_remaining_norm",
    "bomb_site_a",
    "bomb_site_b",
    "anyone_planting",
    "anyone_defusing",
    "alive_t_norm",
    "alive_ct_norm",
    "alive_diff_norm",
    "is_clutch_round",
    "round_num_norm",
    "score_diff_norm",
    "is_pistol_round",
    "t_equip_ratio",
)

OBS_STATE_FEATURES: tuple[str, ...] = (
    "is_currently_observed",
    "log_dwell_time_s",
    "log_time_since_i_obs",
    "cur_obs_is_dead",
    "log_time_since_cur_died",
    "i_killed_cur_obs",
    "same_team_as_cur",
    "log_dist_to_cur_3d",
    "has_los_to_cur",
)

PLAYER_IDX = {name: i for i, name in enumerate(PLAYER_FEATURES)}
EDGE_IDX = {name: i for i, name in enumerate(EDGE_FEATURES)}
GLOBAL_IDX = {name: i for i, name in enumerate(GLOBAL_FEATURES)}
OBS_IDX = {name: i for i, name in enumerate(OBS_STATE_FEATURES)}

# Canonical active/reserve map vocabulary (0 = unknown/unseen map -> zero spatial residual)
MAP_VOCAB: tuple[str, ...] = (
    "unknown",
    "de_mirage",
    "de_inferno",
    "de_anubis",
    "de_ancient",
    "de_dust2",
    "de_nuke",
    "de_overpass",
    "de_train",
    "de_vertigo",
)
MAP_NAME_TO_ID: dict[str, int] = {m: i for i, m in enumerate(MAP_VOCAB)}

# World-to-radar normalization parameters (pos_x, pos_y, scale) from awpy map_data.json
MAP_RADAR_PARAMS: dict[str, tuple[float, float, float]] = {
    "de_mirage": (-3230.0, 1713.0, 5.0),
    "de_inferno": (-2087.0, 3870.0, 4.9),
    "de_anubis": (-2796.0, 3328.0, 5.22),
    "de_ancient": (-2953.0, 2164.0, 5.0),
    "de_dust2": (-2476.0, 3239.0, 4.4),
    "de_nuke": (-3453.0, 2887.0, 7.0),
    "de_overpass": (-4831.0, 1781.0, 5.2),
    "de_train": (-2308.0, 2078.0, 4.082077),
    "de_vertigo": (-3168.0, 1762.0, 4.0),
}


def map_name_to_id(map_name: str) -> int:
    return MAP_NAME_TO_ID.get(map_name.lower().strip(), 0)


def normalize_map_positions(
    positions: np.ndarray,   # (T, 10, 3) world Hammer units
    map_name: str,
    is_alive: np.ndarray,    # (T, 10) bool
) -> np.ndarray:
    """Normalize world (x, y, z) to centered radar coords `[-1, 1]` `(T, 10, 3)` float32."""
    params = MAP_RADAR_PARAMS.get(map_name.lower().strip())
    out = np.zeros_like(positions, dtype=np.float32)
    if params is None:
        return out
    pos_x, pos_y, scale = params
    span = scale * 1024.0
    rx = ((positions[:, :, 0] - pos_x) / span) * 2.0 - 1.0
    ry = ((pos_y - positions[:, :, 1]) / span) * 2.0 - 1.0
    rz = np.clip(positions[:, :, 2] / 500.0, -2.0, 2.0)
    out[:, :, 0] = np.clip(rx, -1.5, 1.5)
    out[:, :, 1] = np.clip(ry, -1.5, 1.5)
    out[:, :, 2] = rz
    out[~is_alive] = 0.0
    return out


def compute_obs_state_features(
    prev_obs: int,
    dwell_s: float,
    time_since_player_obs: np.ndarray,   # (10,) seconds
    is_alive: np.ndarray,                # (10,) float/bool
    time_since_death: np.ndarray,        # (10,) seconds (0 if alive)
    edge_step: np.ndarray,               # (10, 10, F_e)
) -> np.ndarray:
    """Compute dynamic observer-state features X_obs (10, 9) for a single step given prev_obs."""
    out = np.zeros((10, len(OBS_STATE_FEATURES)), dtype=np.float32)
    out[:, OBS_IDX["log_time_since_i_obs"]] = np.log1p(np.clip(time_since_player_obs, 0.0, 60.0))

    if prev_obs < 0 or prev_obs >= 10:
        # Start of round / unknown previous observer
        out[:, OBS_IDX["cur_obs_is_dead"]] = 1.0
        return out

    out[prev_obs, OBS_IDX["is_currently_observed"]] = 1.0
    out[:, OBS_IDX["log_dwell_time_s"]] = np.log1p(max(0.0, dwell_s))
    cur_dead = 1.0 if is_alive[prev_obs] < 0.5 else 0.0
    out[:, OBS_IDX["cur_obs_is_dead"]] = cur_dead
    if cur_dead > 0.5:
        out[:, OBS_IDX["log_time_since_cur_died"]] = np.log1p(
            max(0.0, float(time_since_death[prev_obs]))
        )

    # Edge features linking candidate player i to prev_obs
    out[:, OBS_IDX["i_killed_cur_obs"]] = edge_step[:, prev_obs, EDGE_IDX["i_killed_j_3s"]]
    out[:, OBS_IDX["same_team_as_cur"]] = edge_step[:, prev_obs, EDGE_IDX["is_same_team"]]
    out[:, OBS_IDX["log_dist_to_cur_3d"]] = edge_step[:, prev_obs, EDGE_IDX["log_dist_3d"]]
    out[:, OBS_IDX["has_los_to_cur"]] = edge_step[:, prev_obs, EDGE_IDX["has_clear_los"]]
    return out
