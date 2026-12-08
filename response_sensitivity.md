# Tier-Specific Purchase Response and ROI Thresholds

**Synthetic sensitivity analysis. The 22% lift is a calibration target.**

We keep the phase 3 exposure budget, number of boosted merchants, 30% ranking boost, and ROI definition. We calculate expected results for both policies on the same traffic pools to isolate the impact of the purchase response assumptions. Historical traffic ranks define the bottom quarter, middle half, and top quarter as the tail, middle, and head tiers. Both policies apply the same relative purchase response within each tier. Unboosted merchants retain their baseline purchase probabilities.

## Thresholds for the reference seed

We consider relative changes in middle-tier purchase probability per visit from −10% to +15%. We calculate a 22% relative ROI lift only when uniform allocation has a positive ROI.

| Scenario | Tail response | Head response | Middle response for break-even | Middle response for equal ROI | Middle response for 22% lift | ROI: uniform / middle-tier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weak head and tail response | -8% | -2% | -0.10% | -4.44% | No valid solution in range | — |
| Modest head-tier gain | -5% | +3% | -0.10% | +3.37% | +4.95% | 26.15% / 31.90% |
| Strong head-tier gain | -2% | +8% | -0.10% | +11.17% | No valid solution in range | — |

## Stability across random seeds

We hold the calibrated middle-tier response fixed and recompute results for 100 additional seeds. The percentile range summarizes variation across simulated merchant populations.

| Scenario | Fixed middle response | Middle-tier ROI positive | Middle-tier ROI higher | Uniform ROI positive and lift at least 22% | Median lift [5th–95th percentile] when uniform ROI is positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Modest head-tier gain | +4.95% | 100/100 | 81/100 | 9/100 | +7.3% [-4.7%, +25.3%] |

## Interpretation

Returns depend on how middle-tier merchants respond relative to other tiers and on the opportunity cost of displaced impressions. At the same assumed tier responses, targeting wins for some merchant populations, and the size of the lift varies. Relative lift becomes more sensitive as uniform ROI approaches zero. A production analysis should estimate responses for predefined traffic tiers and use measured opportunity costs. The 22% ROI benchmark remains independently unverified.
