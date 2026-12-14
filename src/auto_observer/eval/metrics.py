"""Closed-loop esports observer evaluation metrics (KCR, DCR, Acc, Switch Cadence, Phase Breakdown)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from auto_observer.dataset.builder import RoundSample
from auto_observer.features.schema import GLOBAL_IDX


@dataclass
class EvaluationReport:
    model_name: str
    n_rounds: int
    n_valid_steps: int
    exact_match_acc: float
    intrinsic_top1_acc: float | None
    intrinsic_top3_acc: float | None
    switch_moment_top1_acc: float | None
    switch_moment_top3_acc: float | None
    kcr_killer_pov: float
    kcr_duel_pov: float
    human_kcr_killer_pov: float
    human_kcr_duel_pov: float
    dcr_attacker_pov: float
    dcr_any_pov: float
    switches_per_min: float
    human_switches_per_min: float
    median_dwell_s: float
    human_median_dwell_s: float
    short_flicker_rate: float
    dead_frame_rate: float
    phase_acc: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


def _lookup_pred_at_tick(ticks: np.ndarray, preds: np.ndarray, event_tick: int) -> int:
    """Strictly causal lookup: observer target active at the latest grid tick `<= event_tick`."""
    if ticks.size == 0:
        return -1
    idx = int(np.searchsorted(ticks, event_tick, side="right")) - 1
    if idx < 0:
        idx = 0
    return int(preds[idx])


def _extract_dwells_and_switches(
    seq: np.ndarray, valid_mask: np.ndarray, dt_step: float
) -> tuple[list[float], int, float]:
    """Return `(dwell_durations_s, n_switches, valid_minutes)` for a predicted/human POV sequence."""
    idxs = np.where(valid_mask & (seq >= 0))[0]
    if idxs.size == 0:
        return [], 0, 0.0
    vals = seq[idxs]
    dwells: list[float] = []
    run_len = 1
    switches = 0
    for k in range(1, vals.size):
        if vals[k] == vals[k - 1] and idxs[k] == idxs[k - 1] + 1:
            run_len += 1
        else:
            dwells.append(run_len * dt_step)
            if vals[k] != vals[k - 1]:
                switches += 1
            run_len = 1
    dwells.append(run_len * dt_step)
    valid_min = (vals.size * dt_step) / 60.0
    return dwells, switches, valid_min


def evaluate_predictions(
    model_name: str,
    samples: list[RoundSample],
    preds_by_round: list[np.ndarray],
    *,
    intrinsic_logits_by_round: list[np.ndarray] | None = None,
    policy_logits_by_round: list[np.ndarray] | None = None,
) -> EvaluationReport:
    """Evaluate closed-loop observer predictions across a list of RoundSamples."""
    total_valid = 0
    total_match = 0
    total_dead_pred = 0
    total_pred_steps = 0

    intr_top1_hits = 0
    intr_top3_hits = 0
    sw_total = 0
    sw_top1_hits = 0
    sw_top3_hits = 0

    kills_total = 0
    kcr_killer_hits = 0
    kcr_duel_hits = 0
    hkcr_killer_hits = 0
    hkcr_duel_hits = 0

    dmg_total = 0
    dcr_att_hits = 0
    dcr_any_hits = 0

    all_pred_dwells: list[float] = []
    all_hum_dwells: list[float] = []
    pred_switches_total = 0
    hum_switches_total = 0
    pred_valid_min_total = 0.0
    hum_valid_min_total = 0.0

    phase_hits = {"opening": 0, "mid_round": 0, "post_plant": 0, "clutch": 0}
    phase_totals = {"opening": 0, "mid_round": 0, "post_plant": 0, "clutch": 0}

    for r_i, (sample, pred) in enumerate(zip(samples, preds_by_round)):
        T = sample.ticks.shape[0]
        dt_step = sample.sample_every_ticks / sample.tick_rate
        vm = sample.loss_mask
        y = sample.y.astype(np.int64)

        # Dead-player sanity check across all steps with at least one alive player
        any_alive = sample.is_alive.any(axis=1)
        for t in range(T):
            if any_alive[t]:
                total_pred_steps += 1
                p = int(pred[t])
                if p < 0 or p >= 10 or (not sample.is_alive[t, p]):
                    total_dead_pred += 1

        if vm.any():
            total_valid += int(vm.sum())
            total_match += int((pred[vm] == y[vm]).sum())

            # Phase breakdown
            elapsed_s = (sample.ticks - sample.freeze_end_tick) / sample.tick_rate
            is_clutch = sample.X_global[:, GLOBAL_IDX["is_clutch_round"]] > 0.5
            is_post = sample.X_global[:, GLOBAL_IDX["is_bomb_planted"]] > 0.5
            for t in np.where(vm)[0]:
                hit = int(pred[t] == y[t])
                if is_clutch[t]:
                    phase_totals["clutch"] += 1
                    phase_hits["clutch"] += hit
                elif is_post[t]:
                    phase_totals["post_plant"] += 1
                    phase_hits["post_plant"] += hit
                elif elapsed_s[t] <= 20.0:
                    phase_totals["opening"] += 1
                    phase_hits["opening"] += hit
                else:
                    phase_totals["mid_round"] += 1
                    phase_hits["mid_round"] += hit

        # Intrinsic watchability top-1 / top-3
        if intrinsic_logits_by_round is not None:
            u = intrinsic_logits_by_round[r_i]
            for t in np.where(vm)[0]:
                order = np.argsort(u[t])[::-1]
                if int(order[0]) == int(y[t]):
                    intr_top1_hits += 1
                if int(y[t]) in order[:3]:
                    intr_top3_hits += 1

        # Switch-moment accuracy (using policy logits if supplied, else intrinsic logits)
        rank_logits = (
            policy_logits_by_round[r_i]
            if policy_logits_by_round is not None
            else (intrinsic_logits_by_round[r_i] if intrinsic_logits_by_round is not None else None)
        )
        if rank_logits is not None:
            for t in np.where(sample.is_switch & vm)[0]:
                sw_total += 1
                order = np.argsort(rank_logits[t])[::-1]
                if int(order[0]) == int(y[t]):
                    sw_top1_hits += 1
                if int(y[t]) in order[:3]:
                    sw_top3_hits += 1

        # Kill Capture Rate (KCR)
        for k_row in sample.kill_events:
            kt, att, vic = int(k_row[0]), int(k_row[1]), int(k_row[2])
            if att < 0 and vic < 0:
                continue
            kills_total += 1
            p_obs = _lookup_pred_at_tick(sample.ticks, pred, kt)
            if p_obs == att and att >= 0:
                kcr_killer_hits += 1
            if p_obs in (att, vic) and p_obs >= 0:
                kcr_duel_hits += 1

            h_obs = _lookup_pred_at_tick(sample.ticks, y, kt)
            if h_obs == att and att >= 0:
                hkcr_killer_hits += 1
            if h_obs in (att, vic) and h_obs >= 0:
                hkcr_duel_hits += 1

        # Damage Capture Rate (DCR)
        for d_row in sample.damage_events:
            dtk, att, vic = int(d_row[0]), int(d_row[1]), int(d_row[2])
            if att < 0 or vic < 0 or att == vic:
                continue
            dmg_total += 1
            p_obs = _lookup_pred_at_tick(sample.ticks, pred, dtk)
            if p_obs == att:
                dcr_att_hits += 1
            if p_obs in (att, vic):
                dcr_any_hits += 1

        # Camera cadence & dwell distribution
        pdw, psw, pmin = _extract_dwells_and_switches(pred, any_alive, dt_step)
        hdw, hsw, hmin = _extract_dwells_and_switches(y, vm, dt_step)
        all_pred_dwells.extend(pdw)
        all_hum_dwells.extend(hdw)
        pred_switches_total += psw
        hum_switches_total += hsw
        pred_valid_min_total += pmin
        hum_valid_min_total += hmin

    short_flicker = (
        float(np.mean([d < 0.75 for d in all_pred_dwells])) if all_pred_dwells else 0.0
    )

    return EvaluationReport(
        model_name=model_name,
        n_rounds=len(samples),
        n_valid_steps=total_valid,
        exact_match_acc=round(total_match / max(total_valid, 1), 4),
        intrinsic_top1_acc=(
            round(intr_top1_hits / max(total_valid, 1), 4)
            if intrinsic_logits_by_round is not None
            else None
        ),
        intrinsic_top3_acc=(
            round(intr_top3_hits / max(total_valid, 1), 4)
            if intrinsic_logits_by_round is not None
            else None
        ),
        switch_moment_top1_acc=(
            round(sw_top1_hits / max(sw_total, 1), 4) if sw_total > 0 else None
        ),
        switch_moment_top3_acc=(
            round(sw_top3_hits / max(sw_total, 1), 4) if sw_total > 0 else None
        ),
        kcr_killer_pov=round(kcr_killer_hits / max(kills_total, 1), 4),
        kcr_duel_pov=round(kcr_duel_hits / max(kills_total, 1), 4),
        human_kcr_killer_pov=round(hkcr_killer_hits / max(kills_total, 1), 4),
        human_kcr_duel_pov=round(hkcr_duel_hits / max(kills_total, 1), 4),
        dcr_attacker_pov=round(dcr_att_hits / max(dmg_total, 1), 4),
        dcr_any_pov=round(dcr_any_hits / max(dmg_total, 1), 4),
        switches_per_min=round(pred_switches_total / max(pred_valid_min_total, 1e-6), 2),
        human_switches_per_min=round(hum_switches_total / max(hum_valid_min_total, 1e-6), 2),
        median_dwell_s=round(float(np.median(all_pred_dwells)), 2) if all_pred_dwells else 0.0,
        human_median_dwell_s=round(float(np.median(all_hum_dwells)), 2) if all_hum_dwells else 0.0,
        short_flicker_rate=round(short_flicker, 4),
        dead_frame_rate=round(total_dead_pred / max(total_pred_steps, 1), 4),
        phase_acc={
            k: round(phase_hits[k] / max(phase_totals[k], 1), 4)
            for k in phase_hits
            if phase_totals[k] > 0
        },
    )
