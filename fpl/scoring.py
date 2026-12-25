"""FPL scoring by season. Order of arrays is always GK, DEF, MID, FWD."""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Rules:
    goal: tuple = (6, 6, 5, 4)
    clean_sheet: tuple = (4, 4, 1, 0)
    conceded_per2: tuple = (-1, -1, 0, 0)
    assist: int = 3
    appearance: int = 1
    appearance_60: int = 2
    saves_per_point: int = 3
    pen_save: int = 5
    pen_miss: int = -2
    yellow: int = -1
    red: int = -3
    own_goal: int = -2
    # defensive contributions: DEF count CBIT, MID/FWD count CBIT + recoveries
    dc_points: tuple = (0, 0, 0, 0)
    dc_threshold: tuple = (10**6, 10, 12, 12)
    # Bonus Points System, per event. Slightly above the official 12/18/24 and 9
    # because a goal or assist also brings shot-on-target / key-pass / win BPS.
    bps_goal: tuple = (14, 14, 19, 25)
    bps_pen_goal: tuple = (12, 14, 19, 25)
    bps_assist: float = 11
    bps_clean_sheet: tuple = (12, 12, 0, 0)
    bps_conceded: tuple = (0, 0, 0, 0)
    bps_save: float = 2.2
    bps_yellow: float = -3.0
    bps_red: float = -9.0


def rules_for(season: str) -> Rules:
    start = int(season[:4])
    r = Rules()
    if start >= 2024:   # goalkeeper goals worth 10; GK/DEF lose 4 BPS per goal conceded
        r = replace(r, goal=(10, 6, 5, 4), bps_conceded=(-4, -4, 0, 0))
    if start >= 2025:   # defensive contributions; penalties a flat 12 BPS; saves worth more
        r = replace(r, dc_points=(0, 2, 2, 2), bps_pen_goal=(13, 13, 13, 13), bps_save=2.8)
    return r


def check_live_rules(rules: Rules, api_scoring: dict) -> list[str]:
    """Differences between our rules and the live API's published scoring."""
    names = ["GKP", "DEF", "MID", "FWD"]
    pairs = [
        ("goals_scored", rules.goal), ("clean_sheets", rules.clean_sheet),
        ("goals_conceded", rules.conceded_per2), ("defensive_contribution", rules.dc_points),
        ("assists", rules.assist), ("long_play", rules.appearance_60),
        ("short_play", rules.appearance), ("penalties_saved", rules.pen_save),
        ("penalties_missed", rules.pen_miss), ("yellow_cards", rules.yellow),
        ("red_cards", rules.red), ("own_goals", rules.own_goal),
    ]
    out = []
    for key, ours in pairs:
        live = api_scoring.get(key)
        if isinstance(live, dict):
            live = tuple(live.get(n) for n in names)
        if live is not None and live != ours:
            out.append(f"{key}: API says {live}, code uses {ours}")
    return out


def bonus_from_bps(bps: np.ndarray) -> np.ndarray:
    """3/2/1 bonus per row (match), with FPL's tie rule: points depend on how many
    players have strictly more BPS. Non-players must be -inf."""
    top = -np.partition(-bps, 2, axis=1)[:, :3]
    top = -np.sort(-top, axis=1)
    out = np.where(bps >= top[:, :1], 3, np.where(bps >= top[:, 1:2], 2,
                   np.where(bps >= top[:, 2:3], 1, 0)))
    return np.where(np.isfinite(bps), out, 0)
