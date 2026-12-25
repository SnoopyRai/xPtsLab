# FPL expected points

Predicts Fantasy Premier League points for each player over the next one to six gameweeks, by simulating every match 10,000 times and blending the result with a machine-learning model.

## At a glance

- Simulates every match 10,000 times and blends the result with a LightGBM model.
- Tested one gameweek at a time, refitting before each one on earlier data only.
- In 2025-26, not used for tuning, the average error was 2.18 points against 2.38 for a season-average baseline.
- Chooses squad, transfers, line-up and captain with integer programming.
- Includes a test that scrambles later results to check they cannot leak into predictions.

A web app built on these models is kept private.

## Use it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python main.py predict
.venv/bin/python main.py squad
.venv/bin/python main.py squad --team 1,2,...,15 --bank 0.5 --free-transfers 2
.venv/bin/python main.py backtest
.venv/bin/python -m pytest -q
```

`predict` downloads fresh data and writes `outputs/predictions_<season>_gw<N>.csv` and a six-week `horizon_` file. Run it as close to the deadline as you can, so that injury news is current. Add `--no-update` to reuse the last download.

`python main.py auto` does the same, but only if a deadline is within 24 hours; otherwise it prints `SKIP`. The nightly scheduled task uses it, because FPL deadlines move between days.

To use your own odds, pass `--odds my_odds.csv` with columns `home,away` and any of `home_goals,away_goals,home_cs,away_cs` (clean-sheet chances from 0 to 1). Team names are as FPL writes them.

## The phases

### 1. Data: `data_ingest.py`
Past seasons (2021-22 onwards) come from Vaastav's FPL dataset, the current one from the official API, and odds from football-data.co.uk. Players and teams are matched by FPL's permanent `code`, because the ordinary `id` changes every season. A player's team is read from the fixture, so transfers do not corrupt history.

Two gaps are filled. FPL published no xG or start data before December 2022, so earlier values are estimated from threat, creativity and minutes. Penalties are not recorded, so past penalty takers are inferred from matches with high xG but low threat; live predictions use FPL's penalty order instead.

Each update saves an injury snapshot in `data/snapshots/`. No reliable history of pre-deadline injury flags exists, so these files are what will make injury news testable later. They stay on your computer and are not committed, so back them up and do not delete them.

### 2. Lagged features: `features.py`
Rolling form, starts, minutes and per-90 numbers. All of them pass through one join that only accepts gameweeks *before* the one being predicted. `tests/test_leakage.py` scrambles every later result and checks that predictions do not change.

Transfers in and out before the deadline are also used. They are a legitimate, testable signal of injury news.

### 3. Team strength: `team_model.py`
A Dixon-Coles model rates each team's attack and defence from xG and goals, with recent matches counting more. It gives a probability for every scoreline. Odds are blended in when available.

### 4. Minutes: `minutes_model.py`
Predicts the chance of starting, the chance of coming on, and minutes played. Start chances are balanced so that each team fields eleven players: if a regular is out, his replacements gain. Live injury percentages are applied here.

### 5. Player rates: `player_rates.py`
Goals, assists, saves, cards, defensive contributions and bonus-system points per 90 minutes. Players with few minutes are pulled towards what is typical for their position *and price*.

### 6. Simulation: `simulate.py`, `scoring.py`
Each run draws a scoreline, line-ups and minutes, then assigns each goal to someone who was on the pitch at that moment. It applies that season's scoring rules, including defensive contributions, and awards bonus with FPL's tie rules. The result is an average, a 10th to 90th percentile range and a chance of 10+ points.

### 7. Direct models and blend: `baselines.py`, `pipeline.py`
Ridge and LightGBM predict points directly. The final xPts is 60% simulation and 40% LightGBM.

### 8. Squad choice: `optimizer.py`
Integer programming picks the squad, transfers, line-up and captain within budget, formation and three-per-club limits.

### Results by gameweek: `results.py`
`predict` saves what it said before each deadline in `data/predictions/`. Once FPL confirms a gameweek's points, the next update compares the two. If no prediction was saved, as for GW1 to GW16 of 2026-27, the week is rebuilt with the backtest code, which only sees earlier gameweeks and has no injury news.

### Price watch and news: `watch.py`
Collects FPL's own price-change progress, injury news, unusual points swings and predictions that moved. None of this feeds the predictions.

### 9. Backtest: `backtest.py`, `tune.py`
Every model is refitted before every gameweek using earlier data only. Settings were chosen on 2024-25 alone. 2025-26 and 2026-27 are the honest tests.

## Does it work?

Yes, as a modest and consistent edge. It is not a crystal ball. Full tables: `outputs/backtest_report.md`.

Results for regulars, defined before each deadline as players averaging 45+ minutes over their last five matches. 2025-26 and 2026-27 were not used for tuning.

| | 2025-26 model | 2025-26 season average | 2026-27 model (16 GWs) | 2026-27 season average |
|---|---:|---:|---:|---:|
| Average error (MAE), points | 2.18 | 2.38 | 2.21 | 2.50 |
| RMSE | 2.95 | 3.21 | 2.96 | 3.31 |
| Rank correlation (Spearman) | 0.42 | 0.23 | 0.39 | 0.24 |
| Top-10 hit rate | 19% | 15% | 16% | 11% |
| Top-20 hit rate | 24% | 19% | 28% | 18% |
| Captain's points per week, before doubling | 7.0 | 6.3 | 7.9 | 4.1 |
| Simulated squad, no chips | 2158 | 2019 | 970 | 792 |

- **Averages are well calibrated.** The top tenth of players in 2025-26 were predicted 4.14 points and scored 4.14.
- **Single weeks are mostly luck.** Expect to be about two points out per player, and to name two of the top ten.
- **This season**, the simulated squad has 970 points; the average FPL manager has 858, with chips allowed. One part-season is encouraging, not proof.
- **Captain picks are noisy.** The 2025-26 gain is within chance.
- **Bookmaker odds barely helped** player predictions. The model works without them.
- **FPL's archived `xP` is not a fair benchmark.** It was saved after matches and contains their results.

## Known limits

- **The backtest has no injury flags**, because no trustworthy history exists. Live runs have them. That should help, but it is not yet measured.
- **Odds are collected shortly before each round** and some may postdate the FPL deadline by hours.
- **Fixture moves:** the backtest knows the final gameweek of rescheduled matches, so double gameweeks can be seen up to two weeks ahead.
- **2026-27 bonus rules changed**, but exact values were not confirmed. Baseline bonus rates learn the change from results.
- **Not modelled:** cup and European matches, manager quotes, tactical changes, chips.
- `captaincy_score` is simply double xPts. Use `p_haul` and `ceiling_p90` to separate close calls.
- Component columns are scaled to add up to the blended xPts.

## Data and licence

Copyright (c) 2026 Anoobis. [All rights reserved](LICENSE): you may read the code, but not reuse it without permission. The data it downloads belongs to its sources:

- [Fantasy Premier League](https://fantasy.premierleague.com/): current players, fixtures and availability
- [Vaastav's Fantasy-Premier-League dataset](https://github.com/vaastav/Fantasy-Premier-League): past seasons
- [football-data.co.uk](https://www.football-data.co.uk/): betting odds

Check each source's terms before reusing its data. This is an independent project, not affiliated with or endorsed by the Premier League or Fantasy Premier League. Predictions are estimates, not guarantees.
