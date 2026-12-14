"""Two-stage per-round VOD-to-demo synchronization and automated QA gating."""

from auto_observer.align.anchor import RoundAnchor, anchor_rounds
from auto_observer.align.qa import RoundQAReport, align_match_vod_to_demo, evaluate_round_qa
from auto_observer.align.sync import AlignedRound, sync_round_observations

__all__ = [
    "AlignedRound",
    "RoundAnchor",
    "RoundQAReport",
    "align_match_vod_to_demo",
    "anchor_rounds",
    "evaluate_round_qa",
    "sync_round_observations",
]
