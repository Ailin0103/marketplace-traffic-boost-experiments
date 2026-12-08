"""Validate pool-wide outcomes with a paired, pool-randomized simulation."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
POOLS = 120
MERCHANTS_PER_POOL = 100
DAYS = 14
SEED = 2481


def simulate():
    rng = np.random.default_rng(SEED)
    size = rng.lognormal(0, 0.28, (POOLS, 1))
    audience = rng.lognormal(2.5, 1.1, (POOLS, MERCHANTS_PER_POOL)) * size
    industry = rng.integers(0, 8, audience.shape)
    cvr = np.clip(rng.beta(3, 68, audience.shape) + industry * 0.001, 0, 0.35)
    price = 35 + 4 * industry
    historical_uv = rng.poisson(28 * audience)
    volumes = audience.sum(axis=1)
    order = np.argsort(historical_uv.sum(axis=1))
    pairs = order.reshape(-1, 2)
    selected = rng.integers(0, 2, len(pairs))
    enabled = pairs[np.arange(len(pairs)), selected]
    disabled = pairs[np.arange(len(pairs)), 1 - selected]

    # Each pool has a 50% candidate set, balanced across historical traffic ranks.
    ranks = np.argsort(historical_uv, axis=1).reshape(POOLS, -1, 2)
    candidates = np.zeros_like(audience, dtype=bool)
    choice = np.take_along_axis(ranks, rng.integers(0, 2, (*ranks.shape[:2], 1)), axis=2)
    np.put_along_axis(candidates, choice.reshape(POOLS, -1), True, axis=1)
    boosted = np.zeros_like(candidates)
    boosted[enabled] = candidates[enabled]

    def run(mask):
        weights = audience * (1 + 0.30 * mask)
        rates = cvr * (1 - 0.05 * mask)
        exposures = np.zeros_like(audience, dtype=int)
        orders = exposures.copy()
        for day in range(DAYS):
            weekend = 1.18 if day % 7 in (5, 6) else 1.0
            budgets = np.rint(8 * volumes * weekend).astype(int)
            for pool, budget in enumerate(budgets):
                impressions = rng.multinomial(budget, weights[pool] / weights[pool].sum())
                visits = rng.binomial(impressions, 0.12)
                exposures[pool] += impressions
                orders[pool] += rng.binomial(visits, rates[pool])
        return exposures, orders

    pre_exp, pre_orders = run(np.zeros_like(boosted))
    post_exp, post_orders = run(boosted)
    assert np.array_equal(pre_exp.sum(axis=1), post_exp.sum(axis=1))
    assert np.all(boosted[enabled].sum(axis=1) == MERCHANTS_PER_POOL // 2)
    assert not boosted[disabled].any()

    # Independent baseline period improves matching on outcomes via change scores.
    def paired_changes(pre, post):
        changes = (post - pre).sum(axis=1)
        return changes[enabled] - changes[disabled]

    effects = {
        "Paid orders": paired_changes(pre_orders, post_orders),
        "Paid GMV": paired_changes(pre_orders * price, post_orders * price),
    }
    with (ROOT / "pool_validation.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pair_id", "pool_id", "policy_enabled", "merchants",
                         "baseline_exposures", "experiment_exposures", "baseline_orders",
                         "experiment_orders", "baseline_gmv", "experiment_gmv",
                         "baseline_candidate_exposures", "experiment_candidate_exposures"])
        for pair_id, (test, control) in enumerate(zip(enabled, disabled), start=1):
            for pool, flag in ((test, 1), (control, 0)):
                writer.writerow([pair_id, pool, flag, MERCHANTS_PER_POOL, pre_exp[pool].sum(),
                                 post_exp[pool].sum(), pre_orders[pool].sum(), post_orders[pool].sum(),
                                 pre_orders[pool] @ price[pool], post_orders[pool] @ price[pool],
                                 pre_exp[pool, candidates[pool]].sum(),
                                 post_exp[pool, candidates[pool]].sum()])
    baseline_uv_diff = historical_uv.sum(axis=1)[enabled] - historical_uv.sum(axis=1)[disabled]
    comparison = [("Paid orders", post_orders[disabled].sum(axis=1).mean()),
                  ("Paid GMV", (post_orders[disabled] * price[disabled]).sum(axis=1).mean())]
    signs = rng.choice([-1, 1], size=(30_000, len(pairs)))
    lines = [
        "# Phase 2: Incrementality Across Isolated Traffic Pools", "",
        "**This experiment uses synthetic data. Results depend on the model assumptions.**", "",
        "We match 120 independent pools of 100 merchants into 60 pairs by historical visitor volume. "
        "Within each pair, one pool is randomized to the boost policy and one keeps the original policy. In enabled pools, half of merchants receive a 30% ranking weight boost. "
        "The experiment runs for 14 days. Each pool has a fixed exposure budget and cannot exchange exposure with other pools. "
        "As in phase 1, the model multiplies the per-visit purchase probability for boosted merchants by 0.95.", "",
        "## Pool-wide outcomes", "",
        "We measure each pool's change from a 14-day baseline, then compare the policy and control pools within each pair. "
        "Intervals use the standard error of the paired differences and an approximate t critical value. "
        "Randomization p-values use 30,000 within-pair label swaps. Paid orders are primary. GMV is secondary.", "",
        "| Metric | Adjusted difference per pool | 95% CI | Share of control mean | Two-sided p-value |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, control_mean in comparison:
        differences = effects[label]
        mean = differences.mean()
        half_width = 2.001 * differences.std(ddof=1) / np.sqrt(len(pairs))
        null = signs @ differences / len(pairs)
        pvalue = (1 + np.count_nonzero(np.abs(null) >= abs(mean) - 1e-12)) / (len(null) + 1)
        lines.append(f"| {label} | {mean:+,.1f} | [{mean-half_width:,.1f}, {mean+half_width:,.1f}] | {mean/control_mean:+.2%} | {pvalue:.4g} |")

    def slice_exposure(exposure, cohort):
        return exposure[enabled][cohort[enabled]].sum()

    diffusion = []
    for label, mask in (("Boosted merchants", candidates), ("Unboosted merchants in the same pools", ~candidates)):
        growth = slice_exposure(post_exp, mask) / slice_exposure(pre_exp, mask) - 1
        diffusion.append(f"{label} {growth:+.1%}")
    lower = effects["Paid orders"].mean() - 2.001 * effects["Paid orders"].std(ddof=1) / np.sqrt(len(pairs))
    lines.extend([
        "", "## Checks and rollout decision", "",
        "- Every pool had the same total impressions before and during the experiment. There were 60 matched pairs and exactly 50 boosted merchants per enabled pool. "
        f"The average paired difference in historical visits was {baseline_uv_diff.mean():+,.0f}.",
        f"- In enabled pools, impressions changed relative to baseline as follows: {'; '.join(diffusion)}. "
        "The exposure budget was redistributed within pools.",
        "- " + ("The order interval is above zero in this scenario, supporting further policy validation."
                        if lower > 0 else "This scenario provides no evidence of higher total paid orders per pool. Hold off on expanding the policy."),
        "- This result depends on pool isolation, fixed exposure budgets, and the assumed change in purchase probability. "
        "A production test should check cross-pool visitor and merchant overlap and measure conversion response and opportunity cost. "
        "The 22% ROI benchmark refers to a separate allocation policy and remains unverified.",
    ])
    # Compare the same enabled pools under both policies at fixed exposure.
    lines.extend(["", "## Sensitivity to purchase response", "",
                                "Expected orders are computed for the same enabled pools to remove random transaction variation.", "",
                                "| Relative change in purchase probability for boosted merchants | Expected change in pool-wide orders |",
                  "| --- | ---: |"])
    budgets = post_exp.sum(axis=1)
    base_shares = audience / audience.sum(axis=1, keepdims=True)
    changed_weights = audience * (1 + 0.30 * boosted)
    changed_shares = changed_weights / changed_weights.sum(axis=1, keepdims=True)
    base_orders = np.sum(budgets[enabled, None] * base_shares[enabled] * 0.12 * cvr[enabled])
    for relative_change in (0.05, 0.0, -0.05, -0.10):
        rates = cvr * (1 + relative_change * boosted)
        changed_orders = np.sum(budgets[enabled, None] * changed_shares[enabled] * 0.12 * rates[enabled])
        lines.append(f"| {relative_change:+.0%} | {changed_orders/base_orders-1:+.2%} |")
    (ROOT / "pool_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    simulate()
