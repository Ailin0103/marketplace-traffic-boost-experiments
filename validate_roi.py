"""Compare traffic allocation policies in a matched, randomized pool experiment."""
import csv

import numpy as np

from validate_pools import DAYS, MERCHANTS_PER_POOL, ROOT

SEED = 8502
BLOCKS = 60
MARGIN_RATE = 0.20
VISIT_RATE = 0.12
WEIGHT_BOOST = 0.30
PURCHASE_CHANGE = -0.05
ARMS = ("Original policy", "Uniform allocation", "Middle-tier targeting")


def simulate():
    rng = np.random.default_rng(SEED)
    shape = (BLOCKS * len(ARMS), MERCHANTS_PER_POOL)
    audience = rng.lognormal(2.5, 1.1, shape) * rng.lognormal(0, 0.28, (shape[0], 1))
    industry = rng.integers(0, 8, shape)
    cvr = np.clip(rng.beta(3, 68, shape) + industry * 0.001, 0, 0.35)
    profit_per_order = (35 + 4 * industry) * MARGIN_RATE
    historical_uv = rng.poisson(28 * audience)

    # Match on pre-period traffic, then randomize one pool to each arm per block.
    blocks = np.argsort(historical_uv.sum(axis=1)).reshape(BLOCKS, len(ARMS))
    for block in blocks:
        rng.shuffle(block)
    ranks = np.argsort(historical_uv, axis=1)
    middle = np.zeros(shape, dtype=bool)
    width = MERCHANTS_PER_POOL // 2
    start = (MERCHANTS_PER_POOL - width) // 2
    np.put_along_axis(middle, ranks[:, start:start + width], True, axis=1)
    uniform = np.zeros(shape, dtype=bool)
    pairs = ranks.reshape(shape[0], width, 2)
    selection = np.take_along_axis(pairs, rng.integers(0, 2, (shape[0], width, 1)), axis=2)
    np.put_along_axis(uniform, selection.reshape(shape[0], width), True, axis=1)

    boosted = np.zeros(shape, dtype=bool)
    boosted[blocks[:, 1]] = uniform[blocks[:, 1]]
    boosted[blocks[:, 2]] = middle[blocks[:, 2]]
    assert np.array_equal(boosted.sum(axis=1)[blocks], np.tile([0, width, width], (BLOCKS, 1)))

    volumes = audience.sum(axis=1)
    budgets = sum(
        np.rint(8 * volumes * (1.18 if day % 7 in (5, 6) else 1)).astype(int)
        for day in range(DAYS)
    )
    base_shares = audience / volumes[:, None]
    weights = audience * (1 + WEIGHT_BOOST * boosted)
    policy_shares = weights / weights.sum(axis=1, keepdims=True)

    def draw(shares, rates):
        expected_order_probability = VISIT_RATE * rates
        impressions = np.stack([rng.multinomial(budget, p) for budget, p in zip(budgets, shares)])
        assert np.array_equal(impressions.sum(axis=1), budgets)
        return rng.binomial(impressions, expected_order_probability)

    pre = draw(base_shares, cvr)
    post = draw(policy_shares, cvr * (1 + PURCHASE_CHANGE * boosted))
    observed_margin_change = ((post - pre) * profit_per_order).sum(axis=1)[blocks]
    incremental_margin = observed_margin_change[:, 1:] - observed_margin_change[:, :1]

    # Value exposures displaced from other merchants at their baseline expected margin.
    lost_exposures = budgets[:, None] * np.maximum(base_shares - policy_shares, 0)
    opportunity_cost = (lost_exposures * VISIT_RATE * cvr * profit_per_order).sum(axis=1)
    assert np.all(opportunity_cost[blocks[:, 1:]] > 0)
    costs = opportunity_cost[blocks[:, 1:]]
    roi = incremental_margin.sum(axis=0) / costs.sum(axis=0)
    indices = rng.integers(0, BLOCKS, (12_000, BLOCKS))
    boot_roi = incremental_margin[indices].sum(axis=1) / costs[indices].sum(axis=1)
    intervals = np.quantile(boot_roi, [0.025, 0.975], axis=0)
    delta_ci = np.quantile(boot_roi[:, 1] - boot_roi[:, 0], [0.025, 0.975])

    with (ROOT / "roi_validation.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["block_id", "pool_id", "arm", "boosted_merchants", "exposure_budget",
                         "baseline_orders", "experiment_orders", "baseline_margin",
                         "experiment_margin", "opportunity_cost"])
        for block_id, block in enumerate(blocks, 1):
            for arm, pool in zip(("control", "uniform", "middle"), block):
                writer.writerow([block_id, pool, arm, boosted[pool].sum(), budgets[pool],
                                 pre[pool].sum(), post[pool].sum(), pre[pool] @ profit_per_order[pool],
                                 post[pool] @ profit_per_order[pool], opportunity_cost[pool]])

    lines = [
        "# Phase 3: Merchant Allocation and ROI", "",
        "**Synthetic data. The 20% gross margin rate and purchase response are model assumptions.**", "",
        "We match 180 independent recommendation pools of 100 merchants into 60 groups of three by historical visitor volume. "
        "Within each matched group, one pool is randomized to each policy: original, uniform allocation, or middle-tier targeting. "
        "Both boost policies give 50 merchants the same 30% ranking weight boost over 14 days. "
        "Each pool has a fixed exposure budget. Uniform allocation selects one merchant at random from each adjacent pair of historical traffic ranks. "
        "Middle-tier targeting selects the middle 50 merchants by historical traffic.", "",
        "## Incremental gross profit and ROI", "",
        "Incremental gross profit is the change in a policy pool minus the change in its matched original-policy pool. "
        "We estimate gross profit as 20% of paid GMV. Opportunity cost values displaced impressions at their original recipients' baseline expected gross profit per impression. "
        "ROI is total incremental gross profit divided by total opportunity cost. Incremental gross profit captures gains and losses across the entire pool. "
        "Opportunity cost measures resource use. We bootstrap intervals by resampling matched groups.", "",
        "| Policy | Mean incremental gross profit per pool | Mean opportunity cost per pool | ROI | 95% CI |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for j, label in enumerate(ARMS[1:]):
        lines.append(f"| {label} | {incremental_margin[:, j].mean():+,.1f} | {costs[:, j].mean():,.1f} | {roi[j]:+.1%} | [{intervals[0, j]:+.1%}, {intervals[1, j]:+.1%}] |")
    lines.extend([
        "",
        f"Middle-tier targeting minus uniform allocation yields an ROI difference of **{(roi[1] - roi[0]) * 100:+.1f} percentage points** "
        f"(95% CI [{delta_ci[0]*100:+.1f}, {delta_ci[1]*100:+.1f}] percentage points). "
        + ("Uniform allocation has a negative ROI, so we report the absolute difference in percentage points." if roi[0] <= 0 else ""), "",
        "## Sensitivity to purchase response", "",
        "We recompute expected ROI under shared purchase response assumptions. "
        "Each pool serves as its own original-policy baseline.", "",
        "| Relative change in purchase probability for boosted merchants | Expected ROI: uniform | Expected ROI: middle-tier |",
        "| --- | ---: | ---: |",
    ])
    baseline_margin = budgets * VISIT_RATE * (base_shares * cvr * profit_per_order).sum(axis=1)
    for response in (-0.05, 0, 0.05):
        adjusted_cvr = cvr * (1 + response * boosted)
        policy_margin = budgets * VISIT_RATE * (policy_shares * adjusted_cvr * profit_per_order).sum(axis=1)
        expected = (policy_margin - baseline_margin)[blocks[:, 1:]].sum(axis=0) / costs.sum(axis=0)
        lines.append(f"| {response:+.0%} | {expected[0]:+.1%} | {expected[1]:+.1%} |")
    lines.extend([
        "", "## Business decision", "",
        "Under these assumptions, both policies have negative incremental gross profit, and the ROI difference interval spans zero. Retain the original policy. ",
        "Before expanding, validate pool-wide incremental gross profit, the difference in ROI, and the appropriate boost intensity at a common budget. "
        "Both policies boost the same number of merchants by the same amount, but they can displace different exposure volumes and opportunity costs. "
        "A production analysis needs measured purchase response, gross profit, and traffic opportunity cost. The 22% ROI benchmark remains independently unverified.",
    ])
    (ROOT / "roi_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    simulate()
