# One initialization does not measure setup stability

The earlier CPU probe's twelve blocks reused one weight initialization and one fixed token sequence. Its 2.574 contrast with 95% bootstrap interval 2.491–2.649 measures local timing variability; reading it as a stable architecture multiplier exceeds that evidence. The article already disclosed the single initialization, but this was the most direct missing CPU sensitivity control.

The frozen design in PLAN.md adds six new initialization/token bundles with six balanced blocks each. All 288 timings and numerical checks are saved in initialization-control/. The geometric mean contrast is 2.7828, with a bundle-level 95% log-t interval 2.3586–3.2833. All bundle contrasts exceed one, ranging from 2.4789 to 3.7114. The maximum logit discrepancy is 0.00000369549, below 0.0001.

Status: direction replicated under the frozen rule; precision of the multiplier remains limited. The post now reports the wider interval and variation explicitly. Weights and tokens vary together, bundles are sequential within one session, and host load was not isolated; differences cannot be assigned to initialization alone. No trained-model, cross-session or GPU mechanism claim follows.
