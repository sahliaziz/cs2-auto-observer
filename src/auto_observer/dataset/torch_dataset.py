"""PyTorch Dataset and padding collator with player-slot permutation augmentation."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from auto_observer.dataset.builder import NormStats, RoundSample
from auto_observer.features.schema import map_name_to_id, normalize_map_positions


class ObserverRoundDataset(Dataset):
    """Yields normalized full-round tensors with optional random 10-player slot permutation."""

    def __init__(
        self,
        samples: list[RoundSample],
        norm_stats: NormStats,
        *,
        permute_slots: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.norm_stats = norm_stats
        self.permute_slots = permute_slots
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        s = self.samples[index]
        xp, xe, xg = self.norm_stats.normalize(s.X_player, s.X_edge, s.X_global)
        is_alive = s.is_alive.copy()
        tsd = s.time_since_death.copy()
        y = s.y.astype(np.int64).copy()
        loss_mask = s.loss_mask.copy()
        is_switch = s.is_switch.copy()
        edge_raw = s.X_edge.copy()
        map_pos = normalize_map_positions(s.positions, s.map_name, s.is_alive)
        map_id = map_name_to_id(s.map_name)

        if self.permute_slots:
            perm = self._rng.permutation(10)
            inv = np.empty(10, dtype=np.int64)
            inv[perm] = np.arange(10, dtype=np.int64)
            xp = xp[:, perm, :]
            xe = xe[:, perm, :, :][:, :, perm, :]
            edge_raw = edge_raw[:, perm, :, :][:, :, perm, :]
            is_alive = is_alive[:, perm]
            tsd = tsd[:, perm]
            map_pos = map_pos[:, perm, :]
            valid_y = y >= 0
            y[valid_y] = inv[y[valid_y]]

        return {
            "X_player": torch.from_numpy(xp),                 # (T, 10, F_p)
            "X_edge": torch.from_numpy(xe),                   # (T, 10, 10, F_e)
            "X_edge_raw": torch.from_numpy(edge_raw),         # (T, 10, 10, F_e) unscaled for obs_state
            "X_global": torch.from_numpy(xg),                 # (T, F_g)
            "map_pos": torch.from_numpy(map_pos),             # (T, 10, 3) radar-normalized xyz
            "map_id": torch.tensor(map_id, dtype=torch.long),
            "is_alive": torch.from_numpy(is_alive),           # (T, 10) bool
            "time_since_death": torch.from_numpy(tsd),        # (T, 10) float32
            "y": torch.from_numpy(y),                         # (T,) int64
            "loss_mask": torch.from_numpy(loss_mask),         # (T,) bool
            "is_switch": torch.from_numpy(is_switch),         # (T,) bool
            "dt_step": torch.tensor(s.sample_every_ticks / s.tick_rate, dtype=torch.float32),
        }


def collate_rounds(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Right-pad variable-length round sequences to `(B, T_max, ...)`."""
    B = len(batch)
    T_max = max(item["X_player"].shape[0] for item in batch)
    fp = batch[0]["X_player"].shape[-1]
    fe = batch[0]["X_edge"].shape[-1]
    fg = batch[0]["X_global"].shape[-1]

    xp = torch.zeros((B, T_max, 10, fp), dtype=torch.float32)
    xe = torch.zeros((B, T_max, 10, 10, fe), dtype=torch.float32)
    xe_raw = torch.zeros((B, T_max, 10, 10, fe), dtype=torch.float32)
    xg = torch.zeros((B, T_max, fg), dtype=torch.float32)
    map_pos = torch.zeros((B, T_max, 10, 3), dtype=torch.float32)
    map_id = torch.zeros(B, dtype=torch.long)
    is_alive = torch.zeros((B, T_max, 10), dtype=torch.bool)
    tsd = torch.zeros((B, T_max, 10), dtype=torch.float32)
    y = torch.full((B, T_max), -1, dtype=torch.long)
    loss_mask = torch.zeros((B, T_max), dtype=torch.bool)
    is_switch = torch.zeros((B, T_max), dtype=torch.bool)
    pad_mask = torch.zeros((B, T_max), dtype=torch.bool)  # True = valid step
    lengths = torch.zeros(B, dtype=torch.long)
    dt_step = torch.zeros(B, dtype=torch.float32)

    for b, item in enumerate(batch):
        T = item["X_player"].shape[0]
        xp[b, :T] = item["X_player"]
        xe[b, :T] = item["X_edge"]
        xe_raw[b, :T] = item["X_edge_raw"]
        xg[b, :T] = item["X_global"]
        map_pos[b, :T] = item["map_pos"]
        map_id[b] = item["map_id"]
        is_alive[b, :T] = item["is_alive"]
        tsd[b, :T] = item["time_since_death"]
        y[b, :T] = item["y"]
        loss_mask[b, :T] = item["loss_mask"]
        is_switch[b, :T] = item["is_switch"]
        pad_mask[b, :T] = True
        lengths[b] = T
        dt_step[b] = item["dt_step"]

    return {
        "X_player": xp,
        "X_edge": xe,
        "X_edge_raw": xe_raw,
        "X_global": xg,
        "map_pos": map_pos,
        "map_id": map_id,
        "is_alive": is_alive,
        "time_since_death": tsd,
        "y": y,
        "loss_mask": loss_mask,
        "is_switch": is_switch,
        "pad_mask": pad_mask,
        "lengths": lengths,
        "dt_step": dt_step,
    }
