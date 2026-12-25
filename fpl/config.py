"""Every tunable number in one place. Tuned on 2024-25 only (see README)."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW, CACHE = ROOT / "data" / "raw", ROOT / "data" / "cache"
SNAPSHOTS, OUTPUTS = ROOT / "data" / "snapshots", ROOT / "outputs"
SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
POSITIONS = ["GK", "DEF", "MID", "FWD"]


@dataclass(frozen=True)
class Params:
    # team model
    team_half_life: float = 200.0      # days
    team_xg_weight: float = 0.75       # strength target = w*xG + (1-w)*goals
    team_ridge: float = 3.0            # shrink team strength to its prior
    promoted_shift: float = 0.22       # prior: promoted sides attack less, concede more
    odds_weight: float = 0.7           # weight on bookmaker goal expectation when available
    # player rates
    rate_half_life: float = 240.0      # days
    prior_nineties: float = 6.0        # strength of shrinkage to the position/price prior
    finishing_weight: float = 0.15     # small credit for goals (assists) beyond xG (xA)
    # simulation
    n_sims: int = 10_000
    pen_goal_share: float = 0.075      # share of goals that are penalties
    pen_miss_per_goal: float = 0.017   # missed penalties per expected team goal
    own_goal_share: float = 0.035
    # final prediction = w*simulation + (1-w)*direct LightGBM
    sim_weight: float = 0.6


PARAMS = Params()
