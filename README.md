# Vibration Trend Classification and Onset Estimation

Classifies an irregularly sampled vibration series and estimates when
its baseline first departed.

## Run

Python 3.13, standard library only, no network:

```sh
python3 main.py
```

`main.py` reads each `.in` file in `MAKEFUN_INPUT_DIR` (default
`/input`). Each file holds one UTF-8 JSON line:

```json
{"timestamps": [0.0, 1.7, 3.1], "values": [1.2, 1.1, 1.3]}
```

It writes the matching `.out` file (same stem) in
`MAKEFUN_OUTPUT_DIR` (default `/output`) with one JSON line:

```json
{"label": "step_stable", "onset_time": 24.5}
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data`. `onset_time` is a number inside the
input time range for the three change labels and `null` otherwise.
Output is deterministic: the same input writes the same bytes.

## Method

- Work in log10 amplitude, where multiplicative baseline changes are
  additive and inactive floor readings form a separate low cluster.
- Split off a well-separated low cluster as inactive floor readings
  (excluded from the active count); when bridging readings hide the
  gap, fall back to a two-cluster (Otsu) split accepted only for a
  tight, well-separated low cluster that is interspersed in several
  blocks or forms a prefix split by a large gap. Flag isolated
  glitches and brief
  decaying restart transients (kept in the active count, excluded
  from fitting).
- Apply the insufficient-data rules first: fewer than 15 active
  readings, or an active span under 14 days. A clear upward departure
  confined to the last 2-5 active readings within the 7-day window is
  also `insufficient_data`, unless an earlier change is confirmed or
  the tail is a restart transient / return to an earlier high regime.
- Bin the remaining series in time with a robust bin level, lightly
  smooth bins and candidate shapes alike (suppresses daily/weekly
  cycles and recurring operating levels), and fit four shapes by
  robust weighted least squares over a grid of onsets: constant, step
  (abrupt or finite ramp), sustained rise (several curvatures), and
  spike-with-recovery (trapezoid bump). A change must clear
  noise-scaled size (at least 0.06 dex, so a quiet series can carry a
  small genuine step) and fit-improvement thresholds, otherwise the
  series is `no_change`.
- Onset weights the first sustained crossing of baseline + 25% of
  the fitted change (10% for a rise) three to one over the model
  onset, whose ramp/concave shapes sit early.

## Files

- `main.py` — the whole entry (entrypoint the grader runs).
- `LICENSE` — MIT.
- `README.md` — this file.

## Limits

- No identity of "active" is observable directly; floor separation is
  inferred from the log-amplitude gap, cluster tightness and temporal
  layout, so a floor level very close to the active level, or a
  recurring low operating level far below the high level, can be
  misread.
- Very gradual onsets (slowly accelerating rise, long step ramp) are
  intrinsically hard to date; the estimate can sit several days from
  the true departure when early movement is within the noise.
- Runtime is dominated by the onset/shape grid over at most ~36 time
  bins, so it stays far below the 1.2 s per-case cap even at the
  30,000-reading input limit.

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/1667716658/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/1667716658/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
