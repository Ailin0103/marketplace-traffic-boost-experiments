"""Simulate and analyze a merchant-randomized recommendation experiment."""
import csv
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 731
MERCHANTS = 12_000
DAYS = 14


def simulate():
    rng = np.random.default_rng(SEED)
    industry = rng.integers(0, 8, MERCHANTS)
    audience = rng.lognormal(2.5, 1.1, MERCHANTS)
    audience[rng.random(MERCHANTS) < 0.04] *= 0.003
    conversion = np.clip(rng.beta(3, 68, MERCHANTS) + industry * 0.001, 0, 0.35)
    historical_uv = rng.poisson(28 * audience)
    historical_orders = rng.binomial(historical_uv, conversion)
    historical_cvr = historical_orders / np.maximum(historical_uv, 1)
    traffic_band = np.digitize(historical_uv, np.quantile(historical_uv, [1 / 3, 2 / 3]))
    cvr_band = np.digitize(historical_cvr, np.quantile(historical_cvr, [1 / 3, 2 / 3]))
    strata = industry * 9 + traffic_band * 3 + cvr_band
    treatment = np.zeros(MERCHANTS, dtype=int)
    odd_strata = rng.permutation(np.flatnonzero(np.bincount(strata) % 2))
    extra_treatment = set(odd_strata[:len(odd_strata) // 2])
    for layer in np.unique(strata):
        members = rng.permutation(np.flatnonzero(strata == layer))
        treatment[members[:len(members) // 2 + (layer in extra_treatment)]] = 1

    # Both arms draw from the same finite daily recommendation budget.
    weights = audience * (1 + 0.30 * treatment)
    shares = weights / weights.sum()
    daily = ROOT / "merchant_day.csv"
    visits = np.zeros(MERCHANTS, dtype=int)
    orders = visits.copy()
    refunds = visits.copy()
    exposures = visits.copy()
    gmv = visits.astype(float)
    with daily.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["merchant_id", "day", "exposures", "merchant_day_uv",
                         "paid_orders", "refunds", "paid_gmv"])
        for day in range(DAYS):
            weekend = 1.18 if day % 7 in (5, 6) else 1.0
            budget = round(audience.sum() * 8 * weekend)
            impressions = rng.multinomial(budget, shares)
            # Each merchant's latent visitor pool is partitioned into new and
            # returning visitors. UV is deduplicated over the full window.
            daily_uv = rng.binomial(impressions, 0.12)
            if day == 0:
                visitors_seen = np.zeros(MERCHANTS, dtype=int)
                visitor_pool = np.maximum(np.ceil(audience * 40).astype(int), 1)
            new_uv = np.minimum(
                rng.binomial(daily_uv, 1 - visitors_seen / visitor_pool),
                visitor_pool - visitors_seen,
            )
            visitors_seen += new_uv
            daily_orders = rng.binomial(daily_uv, conversion * (1 - 0.05 * treatment))
            daily_refunds = rng.binomial(daily_orders, 0.07)
            daily_gmv = daily_orders * (35 + 4 * industry)
            exposures += impressions
            visits += daily_uv
            orders += daily_orders
            refunds += daily_refunds
            gmv += daily_gmv
            writer.writerows(zip(range(1, MERCHANTS + 1), [day + 1] * MERCHANTS,
                                 impressions, daily_uv, daily_orders, daily_refunds, daily_gmv))

    assert np.array_equal(np.bincount(treatment), [MERCHANTS // 2] * 2)
    for layer in np.unique(strata):
        counts = np.bincount(treatment[strata == layer], minlength=2)
        assert counts.min() > 0 and abs(counts[0] - counts[1]) <= 1
    merchant = ROOT / "merchants.csv"
    with merchant.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["merchant_id", "industry", "traffic_band", "cvr_band", "stratum",
                         "treatment", "historical_uv", "historical_paid_orders", "historical_cvr",
                         "exposures", "visitor_days", "window_uv", "paid_orders", "refunds", "paid_gmv"])
        writer.writerows(zip(range(1, MERCHANTS + 1), industry, traffic_band, cvr_band,
                             strata, treatment, historical_uv, historical_orders, historical_cvr,
                             exposures, visits, visitors_seen, orders, refunds, gmv))
    return historical_orders, historical_uv, historical_cvr, strata, treatment, visitors_seen, exposures, orders, refunds, gmv


def estimate(outcome, treatment, strata, *covariates):
    controls = (strata[:, None] == np.unique(strata)[1:]).astype(float)
    design = np.column_stack([np.ones(len(outcome)), treatment, controls, *covariates])
    beta, *_ = np.linalg.lstsq(design, outcome, rcond=None)
    residual = outcome - design @ beta
    # HC1 standard error for the treatment coefficient.
    influence = design @ np.linalg.solve(design.T @ design, np.eye(design.shape[1])[:, 1])
    se = np.sqrt(np.sum((influence * residual) ** 2) * len(outcome) / (len(outcome) - design.shape[1]))
    return beta[1], beta[1] - 1.96 * se, beta[1] + 1.96 * se


def main():
    history, uv, cvr, strata, treatment, visitors, exposures, orders, refunds, gmv = simulate()
    control = treatment == 0
    adjusted = estimate(orders, treatment, strata, np.log1p(history), np.log1p(uv))
    raw = sum(
        mask.mean() * (orders[mask & ~control].mean() - orders[mask & control].mean())
        for layer in np.unique(strata)
        if (mask := strata == layer).any()
    )
    control_mean = orders[control].mean()
    history_14d = np.random.default_rng(SEED + 1).binomial(history, 0.5)
    z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.80)
    mde = z * history_14d.std(ddof=1) * np.sqrt(4 / MERCHANTS)
    target = 0.08 * history_14d.mean()
    needed = 2 * int(np.ceil(2 * (z * history_14d.std(ddof=1) / target) ** 2))

    lines = [
        "# Merchant-Level Traffic Boost Experiment", "",
        "**Synthetic data generated with a fixed random seed.**", "",
        "## Primary outcome", "",
        f"Each arm contains {control.sum():,} merchants. All assigned merchants enter the 14-day paid-order analysis under their original assignment.",
        f"The unadjusted, stratum-weighted difference is {raw:+.2f} paid orders per merchant.",
        f"The regression-adjusted difference is **{adjusted[0]:+.2f} paid orders per merchant** "
        f"(nominal 95% CI [{adjusted[1]:.2f}, {adjusted[2]:.2f}]), "
        f"or {adjusted[0] / control_mean:+.1%} of the control mean.", "",
        "## Metrics and experiment checks", "",
        "| Metric | Control | Treatment |", "| --- | ---: | ---: |",
    ]
    for label, outcome, fmt in [
        ("Mean 14-day impressions", exposures, ".1f"),
        ("Mean 14-day unique visitors", visitors, ".1f"),
        ("Mean 14-day paid orders", orders, ".2f"),
        ("Mean 14-day paid GMV (simulated currency units)", gmv, ".2f"),
        ("Merchants with zero visitors", visitors == 0, ".2%"),
    ]:
        lines.append(f"| {label} | {outcome[control].mean():{fmt}} | {outcome[~control].mean():{fmt}} |")
    eligible = visitors > 0
    rates = orders[eligible] / visitors[eligible]
    lines.append(f"| Mean orders per unique visitor among merchants with visitors | {rates[control[eligible]].mean():.2%} | {rates[~control[eligible]].mean():.2%} |")
    lines.append(f"| Refunded orders / paid orders | {refunds[control].sum() / orders[control].sum():.2%} | {refunds[~control].sum() / orders[~control].sum():.2%} |")
    for label, outcome in [("Log historical visits", np.log1p(uv)), ("Historical CVR", cvr)]:
        sd = np.sqrt((outcome[control].var() + outcome[~control].var()) / 2)
        smd = (outcome[~control].mean() - outcome[control].mean()) / sd
        lines.append(f"| {label} standardized mean difference (treatment minus control) | {smd:+.3f} | |")
    lines.extend([
        "", "## Power planning and traffic tiers", "",
        "Using the simulated 14-day historical order standard deviation, a two-sided 5% significance level, and 80% power, "
        f"12,000 merchants yield a planning MDE of about {mde:.2f} orders per merchant ({mde / history_14d.mean():.1%} of the historical mean). "
        f"A target relative MDE of 8% would require about {needed:,} merchants with simple 1:1 allocation. "
        "This approximation assumes independent observations and excludes precision gains from stratification and traffic interference.", "",
        "| Pre-experiment traffic tier | Adjusted paid-order difference per merchant | Nominal 95% CI |",
        "| --- | ---: | ---: |",
    ])
    for band, label in enumerate(["Low", "Middle", "High"]):
        mask = strata // 3 % 3 == band
        effect = estimate(orders[mask], treatment[mask], strata[mask],
                          np.log1p(history[mask]), np.log1p(uv[mask]))
        lines.append(f"| {label} | {effect[0]:+.2f} | [{effect[1]:.2f}, {effect[2]:.2f}] |")
    lines.extend([
        "", "## Rollout decision", "",
        "Merchants share an exposure pool. Extra exposure for the treatment group leaves less for other merchants. "
        "The order contrast applies at roughly 50% treatment saturation. The merchant-level robust interval does not account for interference. "
        "Keep the rollout limited and randomize policies across demonstrably isolated recommendation pools. "
        "Evaluate incremental paid orders and GMV at the pool level before expanding. "
        "The traffic-tier findings are exploratory. A targeting decision requires evidence of differences across tiers and an estimate of traffic costs.", "",
        "Orders per unique visitor are computed among merchants with visitors. Assignment can change which merchants appear in that subset, "
        "so the metric describes conversion efficiency. Repeat purchases can contribute multiple orders per visitor.",
    ])
    (ROOT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
