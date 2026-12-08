# Phase 2: Incrementality Across Isolated Traffic Pools

**This experiment uses synthetic data. Results depend on the model assumptions.**

We match 120 independent pools of 100 merchants into 60 pairs by historical visitor volume. Within each pair, one pool is randomized to the boost policy and one keeps the original policy. In enabled pools, half of merchants receive a 30% ranking weight boost. The experiment runs for 14 days. Each pool has a fixed exposure budget and cannot exchange exposure with other pools. As in phase 1, the model multiplies the per-visit purchase probability for boosted merchants by 0.95.

## Pool-wide outcomes

We measure each pool's change from a 14-day baseline, then compare the policy and control pools within each pair. Intervals use the standard error of the paired differences and an approximate t critical value. Randomization p-values use 30,000 within-pair label swaps. Paid orders are primary. GMV is secondary.

| Metric | Adjusted difference per pool | 95% CI | Share of control mean | Two-sided p-value |
| --- | ---: | ---: | ---: | ---: |
| Paid orders | -50.6 | [-70.1, -31.1] | -3.24% | 3.333e-05 |
| Paid GMV | -2,514.3 | [-3,502.8, -1,525.8] | -3.25% | 3.333e-05 |

## Checks and rollout decision

- Every pool had the same total impressions before and during the experiment. There were 60 matched pairs and exactly 50 boosted merchants per enabled pool. The average paired difference in historical visits was +127.
- In enabled pools, impressions changed relative to baseline as follows: Boosted merchants +13.0%; Unboosted merchants in the same pools -13.1%. The exposure budget was redistributed within pools.
- This scenario provides no evidence of higher total paid orders per pool. Hold off on expanding the policy.
- This result depends on pool isolation, fixed exposure budgets, and the assumed change in purchase probability. A production test should check cross-pool visitor and merchant overlap and measure conversion response and opportunity cost. The 22% ROI benchmark refers to a separate allocation policy and remains unverified.

## Sensitivity to purchase response

Expected orders are computed for the same enabled pools to remove random transaction variation.

| Relative change in purchase probability for boosted merchants | Expected change in pool-wide orders |
| --- | ---: |
| +5% | +3.03% |
| +0% | +0.16% |
| -5% | -2.71% |
| -10% | -5.57% |
