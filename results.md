# Merchant-Level Traffic Boost Experiment

**Synthetic data generated with a fixed random seed.**

## Primary outcome

Each arm contains 6,000 merchants. All assigned merchants enter the 14-day paid-order analysis under their original assignment.
The unadjusted, stratum-weighted difference is +2.95 paid orders per merchant.
The regression-adjusted difference is **+2.83 paid orders per merchant** (nominal 95% CI [2.19, 3.47]), or +24.8% of the control mean.

## Metrics and experiment checks

| Metric | Control | Treatment |
| --- | ---: | ---: |
| Mean 14-day impressions | 2078.1 | 2773.0 |
| Mean 14-day unique visitors | 216.7 | 277.9 |
| Mean 14-day paid orders | 11.43 | 14.39 |
| Mean 14-day paid GMV (simulated currency units) | 564.58 | 714.13 |
| Merchants with zero visitors | 2.23% | 2.17% |
| Mean orders per unique visitor among merchants with visitors | 5.39% | 5.23% |
| Refunded orders / paid orders | 7.13% | 7.18% |
| Log historical visits standardized mean difference (treatment minus control) | -0.004 | |
| Historical CVR standardized mean difference (treatment minus control) | +0.001 | |

## Power planning and traffic tiers

Using the simulated 14-day historical order standard deviation, a two-sided 5% significance level, and 80% power, 12,000 merchants yield a planning MDE of about 1.32 orders per merchant (10.0% of the historical mean). A target relative MDE of 8% would require about 18,574 merchants with simple 1:1 allocation. This approximation assumes independent observations and excludes precision gains from stratification and traffic interference.

| Pre-experiment traffic tier | Adjusted paid-order difference per merchant | Nominal 95% CI |
| --- | ---: | ---: |
| Low | +0.45 | [0.33, 0.56] |
| Middle | +1.50 | [1.28, 1.72] |
| High | +6.40 | [4.85, 7.96] |

## Rollout decision

Merchants share an exposure pool. Extra exposure for the treatment group leaves less for other merchants. The order contrast applies at roughly 50% treatment saturation. The merchant-level robust interval does not account for interference. Keep the rollout limited and randomize policies across demonstrably isolated recommendation pools. Evaluate incremental paid orders and GMV at the pool level before expanding. The traffic-tier findings are exploratory. A targeting decision requires evidence of differences across tiers and an estimate of traffic costs.

Orders per unique visitor are computed among merchants with visitors. Assignment can change which merchants appear in that subset, so the metric describes conversion efficiency. Repeat purchases can contribute multiple orders per visitor.
