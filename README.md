# Marketplace Traffic Boost Experiments

**Research question:** When marketplace recommendation traffic is limited, does boosting selected merchants increase their sales, create marketplace-wide incremental sales, and improve the return on traffic allocation?

This portfolio project uses synthetic merchant data and a stylized recommendation simulator. All reported estimates are simulated. The simulator assumes a fixed exposure budget, a simplified purchase model, and, for the ROI experiment, a 20% gross margin. The real-world values of these parameters are open empirical questions.

## Results

| Experiment | Design | Finding |
| --- | --- | --- |
| 1. Merchant A/B test | 12,000 merchants, stratified assignment, 14 days | Boosted merchants gained 2.83 paid orders per merchant after adjustment. Orders per unique visitor fell from 5.39% to 5.23% among merchants with visitors. |
| 2. Marketplace incrementality | 120 isolated traffic pools, randomized in 60 pairs | Under the simulated response and fixed exposure budget, adjusted pool-wide orders fell 3.24%. Exposure moved from unboosted to boosted merchants. |
| 3. Allocation and ROI | 180 traffic pools, randomized in 60 groups of three | Uniform allocation and middle-tier targeting had negative incremental gross profit. Targeting had a 10.1 percentage point higher ROI estimate, with a 95% interval of −14.7 to +34.1 points. |
| 4. Sensitivity analysis | Shared tier-specific purchase responses and 100 additional seeds | A calibrated scenario gave 22% relative ROI lift. With assumptions held fixed across seeds, targeting beat uniform allocation in 81/100 cases, reached 22% in 9/100, and had a median relative lift of 7.3%. |

**Decision in the baseline simulation:** retain the original recommendation policy. Observed merchant-level gains can coexist with a marketplace-wide decline when merchants compete for the same exposures. To assess targeting with production data, estimate tier-specific purchase response and displaced traffic value at the pool level.

## Reproduce

Requires Python 3.10+ and NumPy. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
python validate_pools.py
python validate_roi.py
python response_sensitivity.py
```

Each script uses fixed random seeds and writes its own CSV and Markdown report. The checked-in reports are in Chinese. CSV files are generated locally.

| Entry point | Report | Generated data |
| --- | --- | --- |
| `experiment.py` | [Merchant A/B results](results.md) | `merchants.csv`, `merchant_day.csv` |
| `validate_pools.py` | [Pool-level validation](pool_validation.md) | `pool_validation.csv` |
| `validate_roi.py` | [Allocation and ROI](roi_validation.md) | `roi_validation.csv` |
| `response_sensitivity.py` | [Tier-response sensitivity](response_sensitivity.md) | `response_sensitivity.csv` |

## Method and interpretation

- **Merchant randomization:** industry, historical visits, and historical conversion define strata. All assigned merchants enter the paid-order analysis. Conversion efficiency is reported for merchants with visitors. That subset can change with treatment.
- **Interference:** merchants share a limited recommendation pool. The first experiment estimates a group difference at roughly 50% treatment saturation. Its merchant-level interval does not account for interference. The second and third experiments assign policy at the isolated-pool level.
- **Resource economics:** ROI is incremental gross profit divided by the estimated opportunity cost of displaced exposures. Both targeting arms use the same exposure budget, number of supported merchants, and ranking boost. They can redirect different amounts of exposure.
- **Sensitivity:** the 22% scenario is calibrated to a target on one reference seed. The additional seeds measure how that result varies with simulated merchant composition under fixed response assumptions.
