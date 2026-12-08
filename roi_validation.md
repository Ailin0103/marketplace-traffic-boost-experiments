# Phase 3: Merchant Allocation and ROI

**Synthetic data. The 20% gross margin rate and purchase response are model assumptions.**

We match 180 independent recommendation pools of 100 merchants into 60 groups of three by historical visitor volume. Within each matched group, one pool is randomized to each policy: original, uniform allocation, or middle-tier targeting. Both boost policies give 50 merchants the same 30% ranking weight boost over 14 days. Each pool has a fixed exposure budget. Uniform allocation selects one merchant at random from each adjacent pair of historical traffic ranks. Middle-tier targeting selects the middle 50 merchants by historical traffic.

## Incremental gross profit and ROI

Incremental gross profit is the change in a policy pool minus the change in its matched original-policy pool. We estimate gross profit as 20% of paid GMV. Opportunity cost values displaced impressions at their original recipients' baseline expected gross profit per impression. ROI is total incremental gross profit divided by total opportunity cost. Incremental gross profit captures gains and losses across the entire pool. Opportunity cost measures resource use. We bootstrap intervals by resampling matched groups.

| Policy | Mean incremental gross profit per pool | Mean opportunity cost per pool | ROI | 95% CI |
| --- | ---: | ---: | ---: | ---: |
| Uniform allocation | -367.8 | 936.6 | -39.3% | [-60.7%, -18.1%] |
| Middle-tier targeting | -246.5 | 844.4 | -29.2% | [-53.2%, -4.8%] |

Middle-tier targeting minus uniform allocation yields an ROI difference of **+10.1 percentage points** (95% CI [-14.7, +34.1] percentage points). Uniform allocation has a negative ROI, so we report the absolute difference in percentage points.

## Sensitivity to purchase response

We recompute expected ROI under shared purchase response assumptions. Each pool serves as its own original-policy baseline.

| Relative change in purchase probability for boosted merchants | Expected ROI: uniform | Expected ROI: middle-tier |
| --- | ---: | ---: |
| -5% | -41.8% | -33.1% |
| +0% | +2.9% | -2.5% |
| +5% | +47.6% | +28.2% |

## Business decision

Under these assumptions, both policies have negative incremental gross profit, and the ROI difference interval spans zero. Retain the original policy. 
Before expanding, validate pool-wide incremental gross profit, the difference in ROI, and the appropriate boost intensity at a common budget. Both policies boost the same number of merchants by the same amount, but they can displace different exposure volumes and opportunity costs. A production analysis needs measured purchase response, gross profit, and traffic opportunity cost. The 22% ROI benchmark remains independently unverified.
