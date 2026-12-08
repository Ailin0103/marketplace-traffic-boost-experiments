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
        "# 推荐流量扶持实验结果", "",
        "**模拟数据。所有结果由固定种子运行生成。**", "",
        "## 主结果", "",
        f"两组各 {control.sum():,} 家，所有商家均按原随机分组进入 14 天支付订单分析。",
        f"按层加权的原始差异为每商家 {raw:+.2f} 单。",
        f"回归调整后的差异为 **{adjusted[0]:+.2f} 单/商家**，"
        f"名义 95% CI [{adjusted[1]:.2f}, {adjusted[2]:.2f}]，"
        f"约为对照组平均订单量的 {adjusted[0] / control_mean:+.1%}。", "",
        "## 指标与实验检查", "",
        "| 指标 | 对照组 | 实验组 |", "| --- | ---: | ---: |",
    ]
    for label, outcome, fmt in [
        ("14 天平均曝光", exposures, ".1f"),
        ("14 天平均去重访客", visitors, ".1f"),
        ("14 天平均支付订单", orders, ".2f"),
        ("14 天平均支付 GMV（模拟货币单位）", gmv, ".2f"),
        ("零访客商家占比", visitors == 0, ".2%"),
    ]:
        lines.append(f"| {label} | {outcome[control].mean():{fmt}} | {outcome[~control].mean():{fmt}} |")
    eligible = visitors > 0
    rates = orders[eligible] / visitors[eligible]
    lines.append(f"| 有访客商家平均订单/去重访客 | {rates[control[eligible]].mean():.2%} | {rates[~control[eligible]].mean():.2%} |")
    lines.append(f"| 退款订单/支付订单 | {refunds[control].sum() / orders[control].sum():.2%} | {refunds[~control].sum() / orders[~control].sum():.2%} |")
    for label, outcome in [("历史访客", np.log1p(uv)), ("历史 CVR", cvr)]:
        sd = np.sqrt((outcome[control].var() + outcome[~control].var()) / 2)
        smd = (outcome[~control].mean() - outcome[control].mean()) / sd
        lines.append(f"| {label}标准化均值差（实验减对照） | {smd:+.3f} | |")
    lines.extend([
        "", "## 样本量与分层结果", "",
        f"按模拟历史 14 天商家订单标准差、双侧 5% 显著性和 80% 功效，"
        f"12,000 家的规划 MDE 约为 {mde:.2f} 单/商家（历史均值的 {mde / history_14d.mean():.1%}）。"
        f"若目标是 8% 相对 MDE，简单 1:1 规划约需 {needed:,} 家。"
        "该近似基于独立观测，未计入分层收益或流量干扰。", "",
        "| 实验前流量档 | 调整后订单差（单/商家） | 名义 95% CI |",
        "| --- | ---: | ---: |",
    ])
    for band, label in enumerate(["低", "中", "高"]):
        mask = strata // 3 % 3 == band
        effect = estimate(orders[mask], treatment[mask], strata[mask],
                          np.log1p(history[mask]), np.log1p(uv[mask]))
        lines.append(f"| {label} | {effect[0]:+.2f} | [{effect[1]:.2f}, {effect[2]:.2f}] |")
    lines.extend([
        "", "## 灰度决策", "",
        "共享曝光池下，实验组拿到更多曝光的同时，其他商家可分得的曝光减少。"
        "组间订单差适用于本次约 50% 商家开启加权的场景。常规商家级稳健区间未针对这种干扰校准。"
        "建议维持灰度，在可验证相互隔离的推荐流量池中随机分配不同策略，"
        "使用流量池级总支付订单和 GMV 评估净增量，再决定是否放量。"
        "流量档结果属探索性比较，资源倾斜决策还需验证组间效果差异和单位流量成本。", "",
        "订单/去重访客仅在有访客商家中计算。分组可能改变进入该样本的商家组成，"
        "所以该指标用于描述转化效率。累计订单可能包含复购，口径是每访客订单数。",
    ])
    (ROOT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
