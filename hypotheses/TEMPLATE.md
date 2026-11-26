# E<k> — <short title>

Commit this card before the first final run (seeds 0-4, or 0-9 for RL).
`run.py` refuses final seeds while `hypotheses/E<k>.md` is missing or has uncommitted changes.

Config: `configs/experiments/E<k>_<name>.yaml`

Hypothesis: <one falsifiable sentence: which variant, compared with which, on which data, in which direction>

Variants: <variant names exactly as in the config's `variants:` block>

Parameter counts: <per module and per variant; the twin's slot count must equal the circuit's>

Primary metric: <one metric>, <n> seeds.

Secondary: <diagnostics to inspect: gradient variance, label-flip rate at N shots, seconds per epoch, ...>

Decision rule: <exact test, alpha, correction and how many seeds must agree, e.g.
"beats" = McNemar p < 0.05 after Holm correction in at least 4 of 5 seeds>

Kill rule: <when to stop and record the result as null>

Budget: <compute time; subset for development, full data for final runs>

Escalation rung targeted: <1-5, see DESIGN.md section "Escalation ladder">
