"""Find ROI break-even and relative-lift thresholds under shared tier responses."""
import csv

import numpy as np

from validate_pools import DAYS, MERCHANTS_PER_POOL, ROOT
from validate_roi import MARGIN_RATE, VISIT_RATE, WEIGHT_BOOST

TARGET = 1.22
RANGE = (-0.10, 0.15)
REFERENCE_SEED = 8502
SCENARIOS = (
    ("头尾响应较弱", -0.08, -0.02),
    ("头部小幅受益", -0.05, 0.03),
    ("头部明显受益", -0.02, 0.08),
)


def policy_coefficients(seed):
    """Return pooled ROI intercepts and slopes for tail, middle, and head."""
    rng = np.random.default_rng(seed)
    shape = (180, MERCHANTS_PER_POOL)
    audience = rng.lognormal(2.5, 1.1, shape) * rng.lognormal(0, 0.28, (shape[0], 1))
    industry = rng.integers(0, 8, shape)
    cvr = np.clip(rng.beta(3, 68, shape) + industry * 0.001, 0, 0.35)
    baseline_uv = rng.poisson(28 * audience)
    ranks = np.argsort(baseline_uv, axis=1)
    tiers = np.empty(shape, dtype=int)
    tier_by_rank = np.repeat([0, 1, 2], [25, 50, 25])
    np.put_along_axis(tiers, ranks, np.broadcast_to(tier_by_rank, shape), axis=1)
    middle = tiers == 1
    pairs = ranks.reshape(shape[0], -1, 2)
    selected = np.take_along_axis(pairs, rng.integers(0, 2, (*pairs.shape[:2], 1)), axis=2)
    uniform = np.zeros(shape, dtype=bool)
    np.put_along_axis(uniform, selected.reshape(shape[0], -1), True, axis=1)
    assert np.all(middle.sum(axis=1) == uniform.sum(axis=1))
    volume = audience.sum(axis=1)
    budget = sum(np.rint(8 * volume * (1.18 if d % 7 in (5, 6) else 1)) for d in range(DAYS))
    baseline = audience / volume[:, None]
    margin_per_impression = VISIT_RATE * cvr * (35 + 4 * industry) * MARGIN_RATE
    values = budget[:, None] * margin_per_impression

    intercepts, slopes = [], []
    for mask in (uniform, middle):
        weights = audience * (1 + WEIGHT_BOOST * mask)
        shares = weights / weights.sum(axis=1, keepdims=True)
        cost = np.sum(np.maximum(baseline - shares, 0) * values)
        assert cost > 0
        intercepts.append(np.sum((shares - baseline) * values) / cost)
        slopes.append([np.sum(shares * values * mask * (tiers == t)) / cost for t in range(3)])
    return np.array(intercepts), np.array(slopes)


def evaluate(intercepts, slopes, tail, head):
    base = intercepts + slopes[:, 0] * tail + slopes[:, 2] * head
    midpoint = slopes[:, 1]
    break_even = -base[1] / midpoint[1]
    equal_roi = (base[0] - base[1]) / (midpoint[1] - midpoint[0])
    target = (TARGET * base[0] - base[1]) / (midpoint[1] - TARGET * midpoint[0])
    rois = base + midpoint * target
    valid = RANGE[0] <= target <= RANGE[1] and rois[0] > 0
    if valid:
        assert np.isclose(rois[1] / rois[0], TARGET)
    return break_even, equal_roi, target, rois, valid


def main():
    intercepts, slopes = policy_coefficients(REFERENCE_SEED)
    samples = [policy_coefficients(seed) for seed in range(9000, 9100)]
    lines = [
        "# 商家分层响应与 ROI 临界点", "",
        "**这是模拟敏感性分析。22% 是用来求解的案例目标。**", "",
        "沿用第三轮的曝光预算、扶持名额、30% 排序加权及 ROI 口径。"
        "在同一批流量池计算两种策略的期望结果，以便看清转化假设的影响。"
        "历史流量最低四分之一为尾部、中间一半为腰部、最高四分之一为头部。"
        "同一层级的购买概率相对变化在两种策略中一致，未扶持商家维持原概率。", "",
        "## 参考种子的临界点", "",
        "扫描范围是腰部商家的单次访问购买概率相对变化 −10% 至 +15%。"
        "两个策略使用同样的模型假设。仅当均匀扶持的 ROI 为正时，计算 22% 相对提升。", "",
        "| 情景 | 尾部响应 | 头部响应 | 腰部优先盈亏平衡所需响应 | 两策略 ROI 相等所需响应 | 达到 22% 所需腰部响应 | 两组 ROI（均匀 / 腰部） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    valid_profiles = []
    for label, tail, head in SCENARIOS:
        breakeven, equal, target, rois, valid = evaluate(intercepts, slopes, tail, head)
        target_text = f"{target:+.2%}" if valid else "范围内无有效解"
        roi_text = f"{rois[0]:.2%} / {rois[1]:.2%}" if valid else "—"
        lines.append(f"| {label} | {tail:+.0%} | {head:+.0%} | {breakeven:+.2%} | {equal:+.2%} | {target_text} | {roi_text} |")
        if valid:
            valid_profiles.append((label, tail, head, target, rois))

    lines.extend([
        "", "## 固定假设后换种子", "",
        "冻结参考种子求得的腰部响应，在另外 100 个种子上重算，不逐次校准。"
        "分位区间描述模拟结果跨种子的波动。", "",
        "| 情景 | 固定腰部响应 | 腰部优先 ROI 为正 | 腰部优先 ROI 更高 | 对照 ROI 为正且腰部至少高 22% | 相对提升中位数及 5%–95% 分位（对照 ROI 为正） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, tail, head, target, _ in valid_profiles:
        response = np.array([tail, target, head])
        rois = np.array([base + coefficients @ response for base, coefficients in samples])
        positive = rois[:, 0] > 0
        relative = rois[positive, 1] / rois[positive, 0] - 1
        quantiles = np.quantile(relative, [0.05, 0.50, 0.95])
        hit = positive & (rois[:, 1] >= TARGET * rois[:, 0])
        lines.append(f"| {label} | {target:+.2%} | {(rois[:, 1] > 0).sum()}/100 | "
                     f"{(rois[:, 1] > rois[:, 0]).sum()}/100 | {hit.sum()}/100 | "
                     f"{quantiles[1]:+.1%} [{quantiles[0]:+.1%}, {quantiles[2]:+.1%}] |")

    with (ROOT / "response_sensitivity.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["scenario", "seed", "tail_response", "middle_response", "head_response",
                         "uniform_roi", "middle_roi", "relative_roi_lift"])
        for label, tail, head in SCENARIOS:
            for mid in np.linspace(*RANGE, 101):
                uniform, middle = intercepts + slopes @ [tail, mid, head]
                writer.writerow([label, REFERENCE_SEED, tail, mid, head, uniform, middle,
                                 middle / uniform - 1 if uniform > 0 else ""])
        for label, tail, head, target, _ in valid_profiles:
            for seed, (base, coefficients) in zip(range(9000, 9100), samples):
                uniform, middle = base + coefficients @ [tail, target, head]
                writer.writerow([label, seed, tail, target, head, uniform, middle,
                                 middle / uniform - 1 if uniform > 0 else ""])
    lines.extend([
        "", "## 如何解释", "",
        "策略收益取决于腰部商家相对其他层的转化响应，也取决于流量被挤占商家的机会成本。"
        "同一组转化假设下，腰部优先在部分商家结构下占优，但超过 22% 的幅度会随商家结构波动。"
        "对照 ROI 越接近零，相对增幅越敏感。真实业务应按预先确定的流量层级估计转化响应，"
        "并使用实际机会成本。老师的 22% 仍未独立验证。",
    ])
    (ROOT / "response_sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
