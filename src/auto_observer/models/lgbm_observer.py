"""Tier 2 Model: Two-stage Factorized LightGBM Observer Ranker with SHAP/gain diagnostics."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from auto_observer.dataset.builder import RoundSample
from auto_observer.features.schema import (
    GLOBAL_FEATURES,
    OBS_IDX,
    OBS_STATE_FEATURES,
    PLAYER_FEATURES,
    PLAYER_IDX,
    compute_obs_state_features,
)

KEY_POLICY_PLAYER_COLS = (
    "health_norm",
    "is_clutcher",
    "is_planting",
    "is_defusing",
    "has_clear_los",
    "has_future_los_05",
    "shots_05s",
    "dmg_dealt_20s",
    "dmg_taken_20s",
    "is_scoped",
    "is_blinded",
    "log_min_enemy_nav_dist",
)
KEY_POLICY_PLAYER_IDXS = [PLAYER_IDX[c] for c in KEY_POLICY_PLAYER_COLS]


def _build_intrinsic_step_matrix(sample: RoundSample, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Build `(n_alive, F_intr)` tabular feature matrix for alive players at step `t`."""
    alive_idx = np.where(sample.is_alive[t])[0]
    n_a = alive_idx.shape[0]
    xp = sample.X_player[t, alive_idx]  # (n_a, F_p)
    xg = np.broadcast_to(sample.X_global[t][None, :], (n_a, sample.X_global.shape[1]))

    # Within-step relative features (rank/diff vs best alive player on key threat metrics)
    min_nav = xp[:, PLAYER_IDX["log_min_enemy_nav_dist"]]
    rel_nav = (min_nav - min_nav.min())[:, None]
    min_aim = xp[:, PLAYER_IDX["min_aim_angle_to_enemy"]]
    rel_aim = (min_aim - min_aim.min())[:, None]
    dmg = xp[:, PLAYER_IDX["dmg_dealt_20s"]]
    rel_dmg = (dmg - dmg.max())[:, None]

    feats = np.concatenate([xp, xg, rel_nav, rel_aim, rel_dmg], axis=1).astype(np.float32)
    return feats, alive_idx


INTRINSIC_FEATURE_NAMES: list[str] = (
    list(PLAYER_FEATURES)
    + [f"global_{c}" for c in GLOBAL_FEATURES]
    + ["rel_min_enemy_nav_dist", "rel_min_aim_angle", "rel_dmg_dealt_20s"]
)

POLICY_FEATURE_NAMES: list[str] = (
    ["u_score", "u_diff_prev", "u_diff_max", "u_rank_norm"]
    + list(OBS_STATE_FEATURES)
    + [f"p_{c}" for c in KEY_POLICY_PLAYER_COLS]
)


def _build_policy_step_matrix(
    sample: RoundSample,
    t: int,
    u_step: np.ndarray,                # (10,)
    prev_obs: int,
    dwell_s: float,
    time_since_player_obs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(n_alive, F_pol)` features combining intrinsic score `u_step` + observer state."""
    alive_idx = np.where(sample.is_alive[t])[0]
    n_a = alive_idx.shape[0]
    obs_feats = compute_obs_state_features(
        prev_obs=prev_obs,
        dwell_s=dwell_s,
        time_since_player_obs=time_since_player_obs,
        is_alive=sample.is_alive[t],
        time_since_death=sample.time_since_death[t],
        edge_step=sample.X_edge[t],
    )[alive_idx]  # (n_a, 9)

    u_a = u_step[alive_idx]
    u_prev = float(u_step[prev_obs]) if (0 <= prev_obs < 10 and sample.is_alive[t, prev_obs]) else float(u_a.min())
    u_max = float(u_a.max())
    # Rank 0 = highest intrinsic watchability
    ranks = np.argsort(np.argsort(-u_a)).astype(np.float32) / max(n_a - 1, 1)

    u_block = np.stack(
        [
            u_a,
            u_a - u_prev,
            u_a - u_max,
            ranks,
        ],
        axis=1,
    ).astype(np.float32)

    p_sub = sample.X_player[t, alive_idx][:, KEY_POLICY_PLAYER_IDXS]
    feats = np.concatenate([u_block, obs_feats, p_sub], axis=1).astype(np.float32)
    return feats, alive_idx


@dataclass
class FactorizedLGBMObserver:
    """Two-stage Factorized LightGBM ranker (Intrinsic Salience -> Transition Policy)."""

    intrinsic_model: lgb.LGBMRanker
    policy_model: lgb.LGBMRanker
    stay_scale: float = 1.0
    min_dwell_steps: int = 3

    def score_intrinsic_round(self, sample: RoundSample) -> np.ndarray:
        """Compute state-only intrinsic scores `(T, 10)` (dead players set to -1e9)."""
        T = sample.ticks.shape[0]
        u = np.full((T, 10), -1e9, dtype=np.float32)
        rows: list[np.ndarray] = []
        mapping: list[tuple[int, np.ndarray]] = []
        for t in range(T):
            if not sample.is_alive[t].any():
                continue
            mat, alive_idx = _build_intrinsic_step_matrix(sample, t)
            rows.append(mat)
            mapping.append((t, alive_idx))
        if not rows:
            return u
        X_all = np.concatenate(rows, axis=0)
        preds = self.intrinsic_model.predict(X_all).astype(np.float32)
        cursor = 0
        for t, alive_idx in mapping:
            k = alive_idx.shape[0]
            u[t, alive_idx] = preds[cursor : cursor + k]
            cursor += k
        return u

    def predict_round_closed_loop(
        self,
        sample: RoundSample,
        *,
        stay_scale: float | None = None,
        min_dwell_steps: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closed-loop autoregressive rollout returning `(pred_y [T], u_scores [T,10], s_scores [T,10])`."""
        s_scale = self.stay_scale if stay_scale is None else stay_scale
        m_dwell = self.min_dwell_steps if min_dwell_steps is None else min_dwell_steps
        dt_step = sample.sample_every_ticks / sample.tick_rate

        u = self.score_intrinsic_round(sample)
        T = sample.ticks.shape[0]
        preds = np.full(T, -1, dtype=np.int64)
        s_all = np.full((T, 10), -1e9, dtype=np.float32)

        cur_obs = -1
        dwell_steps = 0
        time_since_obs = np.full(10, 30.0, dtype=np.float32)

        for t in range(T):
            alive = sample.is_alive[t]
            if not alive.any():
                cur_obs = -1
                dwell_steps = 0
                continue

            mat, alive_idx = _build_policy_step_matrix(
                sample,
                t,
                u[t],
                prev_obs=cur_obs,
                dwell_s=dwell_steps * dt_step,
                time_since_player_obs=time_since_obs,
            )
            pol_scores = self.policy_model.predict(mat).astype(np.float32)
            step_logits = np.full(10, -1e9, dtype=np.float32)
            step_logits[alive_idx] = pol_scores

            # Apply tunable stickiness adjustment relative to intrinsic score on current player
            if 0 <= cur_obs < 10 and alive[cur_obs]:
                if s_scale != 1.0:
                    stay_delta = float(step_logits[cur_obs] - u[t, cur_obs])
                    step_logits[cur_obs] = u[t, cur_obs] + s_scale * stay_delta
                if dwell_steps < m_dwell:
                    step_logits[cur_obs] += 0.35

            s_all[t] = step_logits
            nxt = int(np.argmax(step_logits))
            if nxt == cur_obs:
                dwell_steps += 1
            else:
                cur_obs = nxt
                dwell_steps = 1

            time_since_obs = np.minimum(time_since_obs + dt_step, 60.0)
            time_since_obs[cur_obs] = 0.0
            preds[t] = cur_obs

        return preds, u, s_all

    def feature_importances(self) -> dict[str, list[tuple[str, float]]]:
        intr_imp = self.intrinsic_model.booster_.feature_importance(importance_type="gain")
        pol_imp = self.policy_model.booster_.feature_importance(importance_type="gain")
        intr_pairs = sorted(
            zip(INTRINSIC_FEATURE_NAMES, [float(x) for x in intr_imp]),
            key=lambda kv: kv[1],
            reverse=True,
        )
        pol_pairs = sorted(
            zip(POLICY_FEATURE_NAMES, [float(x) for x in pol_imp]),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return {"intrinsic_gain": intr_pairs, "policy_gain": pol_pairs}

    def save(self, out_dir: Path | str) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "lgbm_observer.pkl"
        with path.open("wb") as fh:
            pickle.dump(self, fh)
        (out / "feature_importances.json").write_text(
            json.dumps(self.feature_importances(), indent=2)
        )
        return path

    @classmethod
    def load(cls, path: Path | str) -> FactorizedLGBMObserver:
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected FactorizedLGBMObserver, got {type(obj)}")
        return obj


def _collect_intrinsic_dataset(
    samples: list[RoundSample],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    groups: list[int] = []

    for s in samples:
        for t in np.where(s.loss_mask)[0]:
            target = int(s.y[t])
            mat, alive_idx = _build_intrinsic_step_matrix(s, int(t))
            if alive_idx.shape[0] < 2 or target not in alive_idx:
                continue
            rel = (alive_idx == target).astype(np.int32)
            X_list.append(mat)
            y_list.append(rel)
            groups.append(int(alive_idx.shape[0]))

    if not X_list:
        raise ValueError("No valid training steps found for LightGBM intrinsic model")
    return (
        np.concatenate(X_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.asarray(groups, dtype=np.int32),
    )


def _collect_policy_dataset(
    samples: list[RoundSample],
    u_by_sample: list[np.ndarray],
    *,
    switch_loss_weight: float = 8.0,
    corrupt_prev_prob: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    groups: list[int] = []

    for s, u in zip(samples, u_by_sample):
        dt_step = s.sample_every_ticks / s.tick_rate
        prev_obs = -1
        dwell_steps = 0
        time_since_obs = np.full(10, 30.0, dtype=np.float32)

        for t in range(s.ticks.shape[0]):
            alive = s.is_alive[t]
            if s.loss_mask[t] and int(s.y[t]) >= 0 and alive.sum() >= 2:
                target = int(s.y[t])
                # Randomly corrupt prev_obs during training so policy learns closed-loop recovery
                used_prev = prev_obs
                used_dwell = dwell_steps * dt_step
                if corrupt_prev_prob > 0.0 and rng.random() < corrupt_prev_prob:
                    alive_ids = np.where(alive)[0]
                    used_prev = int(rng.choice(alive_ids))
                    used_dwell = float(rng.uniform(0.25, 6.0))

                mat, alive_idx = _build_policy_step_matrix(
                    s,
                    t,
                    u[t],
                    prev_obs=used_prev,
                    dwell_s=used_dwell,
                    time_since_player_obs=time_since_obs,
                )
                if target in alive_idx:
                    rel = (alive_idx == target).astype(np.int32)
                    weight = switch_loss_weight if bool(s.is_switch[t]) else 1.0
                    X_list.append(mat)
                    y_list.append(rel)
                    w_list.append(np.full(alive_idx.shape[0], weight, dtype=np.float32))
                    groups.append(int(alive_idx.shape[0]))

            # Advance ground-truth observer state tracker
            if s.loss_mask[t] and int(s.y[t]) >= 0:
                yt = int(s.y[t])
                if yt == prev_obs:
                    dwell_steps += 1
                else:
                    prev_obs = yt
                    dwell_steps = 1
                time_since_obs = np.minimum(time_since_obs + dt_step, 60.0)
                time_since_obs[yt] = 0.0
            else:
                time_since_obs = np.minimum(time_since_obs + dt_step, 60.0)

    if not X_list:
        raise ValueError("No valid training steps found for LightGBM policy model")
    return (
        np.concatenate(X_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.asarray(groups, dtype=np.int32),
        np.concatenate(w_list, axis=0),
    )


def train_lgbm_observer(
    train_samples: list[RoundSample],
    val_samples: list[RoundSample] | None = None,
    *,
    n_estimators: int = 400,
    learning_rate: float = 0.04,
    num_leaves: int = 31,
    min_child_samples: int = 30,
    switch_loss_weight: float = 8.0,
    corrupt_prev_prob: float = 0.20,
    seed: int = 42,
) -> FactorizedLGBMObserver:
    """Train the two-stage Factorized LightGBM observer (with K-fold OOF intrinsic scores)."""
    # Stage 1: Intrinsic ranker
    X_tr_i, y_tr_i, g_tr_i = _collect_intrinsic_dataset(train_samples)
    ranker_kwargs = dict(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min(min_child_samples, max(5, X_tr_i.shape[0] // 20)),
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )

    intrinsic_model = lgb.LGBMRanker(**ranker_kwargs)
    if val_samples:
        X_va_i, y_va_i, g_va_i = _collect_intrinsic_dataset(val_samples)
        intrinsic_model.fit(
            X_tr_i,
            y_tr_i,
            group=g_tr_i,
            eval_X=X_va_i,
            eval_y=y_va_i,
            eval_group=[g_va_i],
            eval_at=[1, 3],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
    else:
        intrinsic_model.fit(X_tr_i, y_tr_i, group=g_tr_i)

    # Compute out-of-fold intrinsic predictions for Stage 2 when >= 3 rounds exist (prevents overfitting u)
    n_tr = len(train_samples)
    oof_u: list[np.ndarray] = [np.zeros((s.ticks.shape[0], 10), dtype=np.float32) for s in train_samples]
    if n_tr >= 3:
        n_folds = min(3, n_tr)
        for fold in range(n_folds):
            fold_val_idx = [i for i in range(n_tr) if i % n_folds == fold]
            fold_tr_idx = [i for i in range(n_tr) if i % n_folds != fold]
            Xf, yf, gf = _collect_intrinsic_dataset([train_samples[i] for i in fold_tr_idx])
            m_fold = lgb.LGBMRanker(**{**ranker_kwargs, "n_estimators": max(50, n_estimators // 2)})
            m_fold.fit(Xf, yf, group=gf)
            tmp_obs = FactorizedLGBMObserver(intrinsic_model=m_fold, policy_model=m_fold)
            for idx in fold_val_idx:
                oof_u[idx] = tmp_obs.score_intrinsic_round(train_samples[idx])
    else:
        tmp_obs = FactorizedLGBMObserver(intrinsic_model=intrinsic_model, policy_model=intrinsic_model)
        oof_u = [tmp_obs.score_intrinsic_round(s) for s in train_samples]

    # Stage 2: Transition / Stay-vs-Switch Policy ranker
    X_tr_p, y_tr_p, g_tr_p, w_tr_p = _collect_policy_dataset(
        train_samples,
        oof_u,
        switch_loss_weight=switch_loss_weight,
        corrupt_prev_prob=corrupt_prev_prob,
        seed=seed,
    )
    policy_model = lgb.LGBMRanker(
        **{
            **ranker_kwargs,
            "min_child_samples": min(min_child_samples, max(5, X_tr_p.shape[0] // 20)),
        }
    )

    if val_samples:
        tmp_obs = FactorizedLGBMObserver(intrinsic_model=intrinsic_model, policy_model=intrinsic_model)
        val_u = [tmp_obs.score_intrinsic_round(s) for s in val_samples]
        X_va_p, y_va_p, g_va_p, w_va_p = _collect_policy_dataset(
            val_samples,
            val_u,
            switch_loss_weight=switch_loss_weight,
            corrupt_prev_prob=0.0,
            seed=seed,
        )
        policy_model.fit(
            X_tr_p,
            y_tr_p,
            group=g_tr_p,
            sample_weight=w_tr_p,
            eval_X=X_va_p,
            eval_y=y_va_p,
            eval_group=[g_va_p],
            eval_sample_weight=[w_va_p],
            eval_at=[1, 3],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
    else:
        policy_model.fit(X_tr_p, y_tr_p, group=g_tr_p, sample_weight=w_tr_p)

    return FactorizedLGBMObserver(
        intrinsic_model=intrinsic_model,
        policy_model=policy_model,
    )
