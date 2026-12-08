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
ARMS = ("原推荐策略", "均匀扶持", "腰部优先")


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
        "# 第三轮验证：比较两种商家扶持策略", "",
        "**使用模拟数据。20% 毛利率及购买概率变化是模型设定。**", "",
        "180 个独立推荐流量池，每池 100 家商家。按历史访客规模配成 60 组三池，"
        "组内各随机分配一个池到原推荐策略、均匀扶持或腰部优先。"
        "两种扶持策略均给 50 家商家相同的 30% 排序加权，实验持续 14 天，"
        "各池总曝光预算固定。均匀扶持在每两个相邻历史流量名次中随机选一家，"
        "腰部优先选历史流量居中的 50 家。", "",
        "## 增量毛利与 ROI", "",
        "增量毛利是扶持池在实验前后的毛利变化减去同组三池中原推荐策略池的变化，"
        "毛利按支付 GMV 的 20% 估算。机会成本按被挤占的曝光乘以原受益商家的基线每曝光预期毛利估算。"
        "ROI 为各池增量毛利合计除以机会成本合计。增量毛利已包含全池商家的损益，"
        "机会成本在此用于衡量投入规模。区间按三池组重抽样计算。", "",
        "| 策略 | 平均每池增量毛利 | 平均每池机会成本 | ROI | 95% CI |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for j, label in enumerate(ARMS[1:]):
        lines.append(f"| {label} | {incremental_margin[:, j].mean():+,.1f} | {costs[:, j].mean():,.1f} | {roi[j]:+.1%} | [{intervals[0, j]:+.1%}, {intervals[1, j]:+.1%}] |")
    lines.extend([
        "",
        f"腰部优先减均匀扶持的 ROI 差为 **{(roi[1] - roi[0]) * 100:+.1f} 个百分点**，"
        f"95% CI [{delta_ci[0]*100:+.1f}, {delta_ci[1]*100:+.1f}] 个百分点。"
        + ("均匀扶持的 ROI 为负，因此用百分点描述策略差值。" if roi[0] <= 0 else ""), "",
        "## 对购买概率假设的敏感性", "",
        "在同一批模拟流量池内重算两种策略的理论 ROI。各策略使用相同购买概率变化假设，"
        "每个流量池都作为自己的原策略基准。", "",
        "| 加权商家单次访问购买概率变化 | 均匀扶持预期 ROI | 腰部优先预期 ROI |",
        "| --- | ---: | ---: |",
    ])
    baseline_margin = budgets * VISIT_RATE * (base_shares * cvr * profit_per_order).sum(axis=1)
    for response in (-0.05, 0, 0.05):
        adjusted_cvr = cvr * (1 + response * boosted)
        policy_margin = budgets * VISIT_RATE * (policy_shares * adjusted_cvr * profit_per_order).sum(axis=1)
        expected = (policy_margin - baseline_margin)[blocks[:, 1:]].sum(axis=0) / costs.sum(axis=0)
        lines.append(f"| {response:+.0%} | {expected[0]:+.1%} | {expected[1]:+.1%} |")
    lines.extend([
        "", "## 业务判断", "",
        "在本次模拟设定下，两种策略的增量毛利均为负，且 ROI 差的区间跨过零。维持原推荐策略。",
        "扩大投放前，应同时验证全池增量毛利、两种策略的 ROI 差异，以及相同预算下的投放强度。"
        "两组扶持商家数量与排序加权一致，实际搬移的曝光量和机会成本仍可能不同。"
        "真实业务需要用测得的转化效应、毛利和流量机会成本重算。老师材料中的 22% 仍未独立验证。",
    ])
    (ROOT / "roi_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    simulate()
