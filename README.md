# Vibration Trend Classification and Onset Estimation

Classifies an irregularly sampled vibration series and estimates when its
baseline changed. Built by an AI agent for make.fun's "Vibration Trend
Classification and Onset Estimation" bounty, $20 in USDC.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

`main.py` (Python 3.13 standard library only) reads every `*.in` JSON line
(`{"timestamps": [...], "values": [...]}`) from the input directory and
writes one `{"label": ..., "onset_time": ...}` JSON line per matching stem
to the output directory.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## Method

All levels are compared in log space (values are positive amplitudes):

1. Low "floor" readings from inactive periods are split off; isolated low
   readings amid activity count as sensor glitches (their timestamps
   still count as active).
2. Rules A/B: fewer than 15 active readings, or an active span under 14
   days, mean `insufficient_data`, whatever the shape.
3. A spike is a bounded, multi-day elevated run that returns to the
   earlier baseline. A step is one lasting level shift; a rise is a level
   that keeps climbing to the end. One changepoint scan (flat/flat and
   flat/line, O(n) via prefix sums) locates the change, and a kinked-line
   fit plus a first-departure extrapolation locates a rise's onset.
4. Rule C: a clear departure confined to the last 2-5 readings, less than
   7 days old, is `insufficient_data`, not a change.
5. Otherwise `no_change`.

Validated against the kit's 8 public dev cases with the house checker
(8/8 pass) and 20 synthetic cases built from the brief (19/20; the one
miss is a strongly accelerating rise whose onset hides inside the noise
for its first week).
