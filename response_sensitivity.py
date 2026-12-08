"""Find ROI break-even and relative-lift thresholds under shared tier responses."""
import csv

import numpy as np

from validate_pools import DAYS, MERCHANTS_PER_POOL, ROOT
from validate_roi import MARGIN_RATE, VISIT_RATE, WEIGHT_BOOST

TARGET = 1.22
RANGE = (-0.10, 0.15)
REFERENCE_SEED = 8502
SCENARIOS = (
    ("Weak head and tail response", -0.08, -0.02),
    ("Modest head-tier gain", -0.05, 0.03),
    ("Strong head-tier gain", -0.02, 0.08),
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
        "# Tier-Specific Purchase Response and ROI Thresholds", "",
        "**Synthetic sensitivity analysis. The 22% lift is a calibration target.**", "",
        "We keep the phase 3 exposure budget, number of boosted merchants, 30% ranking boost, and ROI definition. "
        "We calculate expected results for both policies on the same traffic pools to isolate the impact of the purchase response assumptions. "
        "Historical traffic ranks define the bottom quarter, middle half, and top quarter as the tail, middle, and head tiers. "
        "Both policies apply the same relative purchase response within each tier. Unboosted merchants retain their baseline purchase probabilities.", "",
        "## Thresholds for the reference seed", "",
        "We consider relative changes in middle-tier purchase probability per visit from −10% to +15%. "
        "We calculate a 22% relative ROI lift only when uniform allocation has a positive ROI.", "",
        "| Scenario | Tail response | Head response | Middle response for break-even | Middle response for equal ROI | Middle response for 22% lift | ROI: uniform / middle-tier |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    valid_profiles = []
    for label, tail, head in SCENARIOS:
        breakeven, equal, target, rois, valid = evaluate(intercepts, slopes, tail, head)
        target_text = f"{target:+.2%}" if valid else "No valid solution in range"
        roi_text = f"{rois[0]:.2%} / {rois[1]:.2%}" if valid else "—"
        lines.append(f"| {label} | {tail:+.0%} | {head:+.0%} | {breakeven:+.2%} | {equal:+.2%} | {target_text} | {roi_text} |")
        if valid:
            valid_profiles.append((label, tail, head, target, rois))

    lines.extend([
        "", "## Stability across random seeds", "",
        "We hold the calibrated middle-tier response fixed and recompute results for 100 additional seeds. "
        "The percentile range summarizes variation across simulated merchant populations.", "",
        "| Scenario | Fixed middle response | Middle-tier ROI positive | Middle-tier ROI higher | Uniform ROI positive and lift at least 22% | Median lift [5th–95th percentile] when uniform ROI is positive |",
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
        "", "## Interpretation", "",
        "Returns depend on how middle-tier merchants respond relative to other tiers and on the opportunity cost of displaced impressions. "
        "At the same assumed tier responses, targeting wins for some merchant populations, and the size of the lift varies. "
        "Relative lift becomes more sensitive as uniform ROI approaches zero. A production analysis should estimate responses for predefined traffic tiers "
        "and use measured opportunity costs. The 22% ROI benchmark remains independently unverified.",
    ])
    (ROOT / "response_sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
