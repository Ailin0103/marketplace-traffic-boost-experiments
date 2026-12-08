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
        "支付订单": paired_changes(pre_orders, post_orders),
        "支付 GMV": paired_changes(pre_orders * price, post_orders * price),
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
    comparison = [("支付订单", post_orders[disabled].sum(axis=1).mean()),
                  ("支付 GMV", (post_orders[disabled] * price[disabled]).sum(axis=1).mean())]
    signs = rng.choice([-1, 1], size=(30_000, len(pairs)))
    lines = [
        "# 第二轮验证：独立推荐流量池", "",
        "**模拟实验。数字只描述本模型设定。**", "",
        "共 120 个独立流量池，每池 100 家商家。按历史访客规模组成 60 对，"
        "每对随机一个池开启策略，另一个维持原策略。开启时，预选的半数商家获得 30% 排序权重加成。"
        "实验 14 天，各池曝光预算固定且互不交换。模型沿用首轮的设定："
        "加权商家的单次访问购买概率乘以 0.95。", "",
        "## 流量池总量", "",
        "先算每池总量相对 14 天基线的变化，再在每对内比较开启池与对照池。"
        "统计单位是流量池配对，区间基于配对差的标准误和近似 t 临界值。"
        "随机化 p 值用 30,000 次配对内交换标签估计。订单是主指标，GMV 是辅助指标。", "",
        "| 指标 | 每池调整后差异 | 95% CI | 占对照池均值 | 双侧 p 值 |",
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
    for label, mask in (("加权商家", candidates), ("同池未加权商家", ~candidates)):
        growth = slice_exposure(post_exp, mask) / slice_exposure(pre_exp, mask) - 1
        diffusion.append(f"{label} {growth:+.1%}")
    lower = effects["支付订单"].mean() - 2.001 * effects["支付订单"].std(ddof=1) / np.sqrt(len(pairs))
    lines.extend([
        "", "## 验证与决策", "",
        f"- 每池实验前后曝光总量一致，组间固定为 60 对，开策略池每池恰有 50 家获加权。"
        f"历史访客数平均配对差为 {baseline_uv_diff.mean():+,.0f}。",
        f"- 开启池内，曝光相对基线变化为{'，'.join(diffusion)}。"
        "这是流量在池内重新分配的直接证据。",
        "- " + ("此场景下订单区间下界为正，可以进一步验证政策收益。"
                if lower > 0 else "此场景下没有得到流量池总支付订单增加的证据，暂缓扩大投放。"),
        "- 这个验证依赖流量池确实隔离、总曝光预算固定，以及预设的购买概率变化。"
        "真实环境需检查跨池访客和商家重叠，并重新估算购买转化与机会成本。"
        "22% ROI 对应另一种资源分配策略，仍未验证。",
    ])
    # Compare the same enabled pools under both policies at fixed exposure.
    lines.extend(["", "## 对购买概率假设的敏感性", "",
                  "在同一批开启池中，用模型期望计算全池订单，排除随机交易波动。", "",
                  "| 加权商家单次访问购买概率变化 | 预期全池订单变化 |",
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
