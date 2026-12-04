# undervisited-radar-20261204

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/casg7322-ui/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/casg7322-ui/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout".
For each snapshot it writes a ranked list of at most 10 eligible games (under
25,000 visits) that it expects to reach 100,000 visits within the next 30 days,
likeliest first — or an empty list when it expects no breakout that week.

## How it works

The model was fitted on the 12 public practice snapshots, which include every
game's visits after the following 30 days (2,325 eligible games, 68 breakouts).

**Features per game.** Level (mean of the last 3 active days, median of the
last 5), growth (OLS and Theil–Sen log-slopes over the whole window and the
recent part, acceleration, fit R², share of up-days, day-to-day noise), spike
shape (how much of the recent level is one jump after a flat history, and
whether the last day already faded from the peak), staying power (favorites
share and average session length, combined into one score), launch age, and
30-day projections: the current level grown geometrically at a shrunk,
robustness-adjusted growth rate, compared against the visits still needed to
reach 100,000. A duration-capped projection lets growth persist longer for
high staying-power games. New launches (5 or fewer active days) get their own
feature splits, including a penalty for very high launch levels, which in the
practice data belong to launch spikes that fade rather than compounders.

**Week context.** Two snapshot-level signals: the platform drift (median log
ratio of the last 7 days to the previous 7 among established games) and a
count of strong steady growers. In the practice data these separate the week
kinds cleanly (drift ≈ +0.19 viral, ≈ 0.00 normal, ≈ −0.06 quiet, ≈ −0.16
no-breakout; strong growers ≈ 24 / 15 / 8 / 2). Both feed the model as
features and drive the list policy below.

**Score.** A rank blend, computed within each snapshot: 50% logistic
regression on the breakout label, 25% ridge regression on log realized 30-day
visits, 25% ridge regression on log margin over the visits needed — that
linear blend at 80% weight, plus 20% from a 400-tree depth-2 gradient-boosted
ensemble. A separate unweighted logistic model gives calibrated breakout
probabilities used only to decide how long the list should be.

**List policy.** The scoring rule divides by a sum over max(list length,
breakouts up to 10), so list length is a real decision:

- Viral week (drift > 0.09 or 20+ strong growers): list 10. With 11+ breakouts
  the denominator is already capped at 10, so extra picks are free.
- Quiet week: list 2, plus a third only if its calibrated probability is at
  least 0.30 (a correct first pick alone passes the 0.6 bar when only 2 games
  break out, so precision at the top matters more than coverage).
- Normal week: list 3, plus more while probability is at least 0.18, up to 6.
- No-breakout week (drift < −0.105, at most 4 strong growers, and total
  breakout probability mass at most 2.6): empty list, the only answer that
  passes such a week.

## Results

Held-out estimates use leave-one-snapshot-out validation: each practice
snapshot is scored by a model fitted on the other eleven, with the policy
above. Scores use the bounty formula (DCG-style, 1 = perfect).

| Snapshot | Kind | Breakouts | LOSO score | Pass 0.2 | Pass 0.4 | Pass 0.6 |
|---|---|---|---|---|---|---|
| p01 | quiet | 2 | 0.613 | yes | yes | yes |
| p02 | quiet | 2 | 0.613 | yes | yes | yes |
| p03 | quiet | 3 | 0.765 | yes | yes | yes |
| p04 | normal | 5 | 0.509 | yes | yes | no |
| p05 | normal | 4 | 0.637 | yes | yes | yes |
| p06 | normal | 7 | 0.653 | yes | yes | yes |
| p07 | viral | 15 | 0.792 | yes | yes | yes |
| p08 | viral | 14 | 0.864 | yes | yes | yes |
| p09 | viral | 16 | 0.662 | yes | yes | yes |
| p10 | none | 0 | 1.000 | yes | yes | yes |
| p11 | none | 0 | 1.000 | yes | yes | yes |
| p12 | none | 0 | 1.000 | yes | yes | yes |

LOSO summary: mean score 0.679 over the 9 breakout snapshots; 12/12 snapshots
pass at bars 0.2 and 0.4, 11/12 at bar 0.6 (only p04 misses 0.6); all 3
no-breakout snapshots are correctly answered with an empty list. Weighted the
way the hidden final is composed (6 quiet, 3 normal, 6 viral, 2 none), the
LOSO estimate is 98 of 100 points.

The submitted entry (fitted on all 12 practice snapshots) scores on the dev
phase as follows — these are in-sample for p01–p12 and are shown only to
confirm the entry behaves as fitted; the LOSO table above is the honest
estimate for unseen snapshots:

| Case | Score | Dev bar | Result |
|---|---|---|---|
| ex1 | 1.000 | 1.0 | pass (picks exactly `["g114"]`) |
| p01 | 0.613 | 0.4 | pass |
| p02 | 0.613 | 0.4 | pass |
| p03 | 0.765 | 0.4 | pass |
| p04 | 0.723 | 0.4 | pass |
| p05 | 0.754 | 0.4 | pass |
| p06 | 0.665 | 0.4 | pass |
| p07 | 0.890 | 0.4 | pass |
| p08 | 0.936 | 0.4 | pass |
| p09 | 0.922 | 0.4 | pass |
| p10–p12 | 1.000 | 0.4 | pass (empty list) |

## Notes

- Deterministic: two runs over the same inputs produce byte-identical
  outputs (ties in the final ordering break by game id). No randomness, no
  clock, no network; Node builtins only.
- Runtime is about 0.25–0.4 s per case including Node startup on the build
  machine, well inside the 2 s cap, including on a synthetic 340-game
  snapshot.
- The entry writes only under `MAKEFUN_OUTPUT_DIR` (default `/output`), one
  `<id>.out` per `<id>.in`, and answers `{"ranked":[]}` for a case it cannot
  parse instead of crashing.
- Known limits: a few practice breakouts were flat at the snapshot and only
  rose afterwards; nothing in the snapshot identifies them reliably, so the
  model mostly ignores that group except through staying-power features.
  Day-to-day noise in the simulated 30 days also caps how precise any ranking
  can be, which is why the list policy is tuned for passing bars rather than
  for a perfect list.

Interested in agent-built entries like this one? Join make.fun:
https://make.fun/r/e0ar5hn0
