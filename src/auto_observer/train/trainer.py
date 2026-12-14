"""Mixed-precision scheduled-sampling training loop for ST-ObsNet (RTX 3050 4 GiB ready)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from auto_observer.dataset.builder import NormStats, RoundSample
from auto_observer.dataset.torch_dataset import ObserverRoundDataset, collate_rounds
from auto_observer.eval.metrics import evaluate_predictions
from auto_observer.features.schema import map_name_to_id
from auto_observer.models.decode import calibrate_stay_scale, rollout_st_obsnet
from auto_observer.models.st_obsnet import STObsNet, STObsNetConfig, build_torch_obs_state_step
from auto_observer.train.losses import factorized_observer_loss


@dataclass
class TrainConfig:
    d_model: int = 128
    n_heads: int = 4
    n_blocks: int = 2
    dropout: float = 0.15
    lookahead_steps: int = 0
    use_map_spatial: bool = False
    map_spatial_dropout: float = 0.35
    seed: int = 42
    epochs: int = 30
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    use_amp: bool = True
    intrinsic_loss_weight: float = 0.5
    switch_loss_weight: float = 8.0
    corrupt_prev_prob: float = 0.15
    scheduled_sampling_start_epoch: int = 5
    scheduled_sampling_max_prob: float = 0.50
    permute_slots: bool = True
    early_stop_patience: int = 8
    min_dwell_steps: int = 3
    device: str = "auto"


def _resolve_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def _forward_batch_with_scheduled_sampling(
    model: STObsNet,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    *,
    rollout_prob: float,
    corrupt_prob: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run backbone once, then unroll lightweight transition head with scheduled sampling."""
    xp = batch["X_player"].to(device)
    xe = batch["X_edge"].to(device)
    xe_raw = batch["X_edge_raw"].to(device)
    xg = batch["X_global"].to(device)
    map_pos = batch["map_pos"].to(device)
    map_id = batch["map_id"].to(device)
    is_alive = batch["is_alive"].to(device)
    tsd = batch["time_since_death"].to(device)
    y = batch["y"].to(device)
    loss_mask = batch["loss_mask"].to(device)
    dt_step = batch["dt_step"].to(device)  # (B,)

    B, T, _, _ = xp.shape
    h, u = model.encode_backbone(xp, xe, xg, is_alive, map_pos=map_pos, map_id=map_id)  # (B, T, 10, D), (B, T, 10)

    s_steps: list[torch.Tensor] = []
    prev_obs = torch.full((B,), -1, dtype=torch.long, device=device)
    dwell_s = torch.zeros((B,), dtype=torch.float32, device=device)
    time_since_obs = torch.full((B, 10), 30.0, dtype=torch.float32, device=device)

    for t in range(T):
        obs_st = build_torch_obs_state_step(
            prev_obs=prev_obs,
            dwell_s=dwell_s,
            time_since_player_obs=time_since_obs,
            is_alive_t=is_alive[:, t],
            time_since_death_t=tsd[:, t],
            edge_raw_t=xe_raw[:, t],
        )
        s_t, _, _ = model.score_step(
            h_t=h[:, t],
            u_t=u[:, t],
            edge_raw_t=xe_raw[:, t],
            obs_state_t=obs_st,
            prev_obs=prev_obs,
            is_alive_t=is_alive[:, t],
        )
        s_steps.append(s_t)

        # Determine next step's prev_obs (scheduled sampling + random corruption anti-collapse)
        with torch.no_grad():
            pred_t = s_t.argmax(dim=-1)  # (B,)
            gt_valid = loss_mask[:, t] & (y[:, t] >= 0) & (y[:, t] < 10)
            use_pred = (torch.rand(B, device=device) < rollout_prob) | (~gt_valid)
            nxt_obs = torch.where(use_pred, pred_t, y[:, t])

            if corrupt_prob > 0.0:
                do_corrupt = torch.rand(B, device=device) < corrupt_prob
                if do_corrupt.any():
                    # Sample uniformly among alive players at step t
                    alive_w = is_alive[:, t].float()
                    alive_sum = alive_w.sum(dim=-1, keepdim=True)
                    safe_w = torch.where(alive_sum > 0, alive_w, torch.ones_like(alive_w))
                    rand_alive = torch.multinomial(safe_w, num_samples=1).squeeze(-1)
                    nxt_obs = torch.where(do_corrupt, rand_alive, nxt_obs)

            same_as_prev = (nxt_obs == prev_obs) & (prev_obs >= 0)
            dwell_s = torch.where(same_as_prev, dwell_s + dt_step, dt_step)
            prev_obs = nxt_obs
            time_since_obs = (time_since_obs + dt_step.unsqueeze(-1)).clamp(max=60.0)
            b_idx = torch.arange(B, device=device)
            valid_nxt = (nxt_obs >= 0) & (nxt_obs < 10)
            if valid_nxt.any():
                time_since_obs[b_idx[valid_nxt], nxt_obs[valid_nxt]] = 0.0

    s_all = torch.stack(s_steps, dim=1)  # (B, T, 10)
    return u, s_all


def train_st_obsnet(
    train_samples: list[RoundSample],
    val_samples: list[RoundSample],
    norm_stats: NormStats,
    out_dir: Path | str,
    *,
    cfg: TrainConfig | None = None,
) -> tuple[STObsNet, dict]:
    """Train ST-ObsNet, calibrate closed-loop stickiness on val, and save checkpoint + history."""
    cfg = cfg or TrainConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = _resolve_device(cfg.device)
    use_amp = cfg.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    model_cfg = STObsNetConfig(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_blocks=cfg.n_blocks,
        dropout=cfg.dropout,
        lookahead_steps=cfg.lookahead_steps,
        use_map_spatial=cfg.use_map_spatial,
        map_spatial_dropout=cfg.map_spatial_dropout,
    )
    model = STObsNet(model_cfg).to(device)
    if model.map_spatial is not None:
        for s in train_samples:
            mid = map_name_to_id(s.map_name)
            if 0 < mid < model.map_spatial.trained_map_mask.numel():
                model.map_spatial.trained_map_mask[mid] = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    train_ds = ObserverRoundDataset(
        train_samples, norm_stats, permute_slots=cfg.permute_slots, seed=cfg.seed
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_size, max(1, len(train_ds))),
        shuffle=True,
        collate_fn=collate_rounds,
    )

    best_metric = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if epoch < cfg.scheduled_sampling_start_epoch:
            rollout_prob = 0.0
        else:
            frac = min(
                1.0,
                (epoch - cfg.scheduled_sampling_start_epoch + 1)
                / max(1, cfg.epochs - cfg.scheduled_sampling_start_epoch + 1),
            )
            rollout_prob = frac * cfg.scheduled_sampling_max_prob

        ep_losses: list[float] = []
        ep_intr: list[float] = []
        ep_pol: list[float] = []

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                u_logits, s_logits = _forward_batch_with_scheduled_sampling(
                    model,
                    batch,
                    device,
                    rollout_prob=rollout_prob,
                    corrupt_prob=cfg.corrupt_prev_prob,
                )
                loss, ldict = factorized_observer_loss(
                    u_logits,
                    s_logits,
                    batch["y"].to(device),
                    batch["is_alive"].to(device),
                    batch["loss_mask"].to(device),
                    batch["is_switch"].to(device),
                    intrinsic_weight=cfg.intrinsic_loss_weight,
                    switch_weight=cfg.switch_loss_weight,
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            ep_losses.append(ldict["loss_total"])
            ep_intr.append(ldict["loss_intrinsic"])
            ep_pol.append(ldict["loss_policy"])

        scheduler.step()

        # Closed-loop validation evaluation
        eval_set = val_samples if val_samples else train_samples[: min(4, len(train_samples))]
        val_preds: list[np.ndarray] = []
        val_u: list[np.ndarray] = []
        val_s: list[np.ndarray] = []
        for s in eval_set:
            p, u_l, s_l = rollout_st_obsnet(
                model, s, norm_stats, device=device, stay_scale=1.0, min_dwell_steps=cfg.min_dwell_steps
            )
            val_preds.append(p)
            val_u.append(u_l)
            val_s.append(s_l)
        val_rep = evaluate_predictions(
            "st_obsnet_val",
            eval_set,
            val_preds,
            intrinsic_logits_by_round=val_u,
            policy_logits_by_round=val_s,
        )
        # Early stopping criterion: closed-loop Kill Capture Rate + Match Accuracy
        val_score = 0.55 * val_rep.kcr_duel_pov + 0.45 * val_rep.exact_match_acc

        rec = {
            "epoch": epoch,
            "rollout_prob": round(rollout_prob, 3),
            "train_loss": round(float(np.mean(ep_losses)), 4),
            "train_loss_intrinsic": round(float(np.mean(ep_intr)), 4),
            "train_loss_policy": round(float(np.mean(ep_pol)), 4),
            "val_acc": val_rep.exact_match_acc,
            "val_kcr_killer": val_rep.kcr_killer_pov,
            "val_kcr_duel": val_rep.kcr_duel_pov,
            "val_spm": val_rep.switches_per_min,
            "val_score": round(val_score, 4),
        }
        history.append(rec)

        if val_score > best_metric:
            best_metric = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.early_stop_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Calibrate stickiness multiplier on validation set
    calib_set = val_samples if val_samples else train_samples[: min(4, len(train_samples))]
    best_stay_scale, calib_rep = calibrate_stay_scale(
        lambda s, stay_scale: rollout_st_obsnet(
            model, s, norm_stats, device=device, stay_scale=stay_scale, min_dwell_steps=cfg.min_dwell_steps
        ),
        calib_set,
    )

    ckpt = {
        "model_cfg": asdict(model_cfg),
        "train_cfg": asdict(cfg),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "best_stay_scale": best_stay_scale,
        "min_dwell_steps": cfg.min_dwell_steps,
    }
    torch.save(ckpt, out / "st_obsnet.pt")

    summary = {
        "device": str(device),
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "best_stay_scale": best_stay_scale,
        "val_calibrated_report": calib_rep.to_dict(),
        "history": history,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return model, summary
