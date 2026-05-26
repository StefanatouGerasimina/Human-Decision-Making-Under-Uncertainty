# Human Decision Making Under Uncertainty

## Overview

This notebook models **human decision-making behavior** in gambling scenarios using the CPC18 (Choice Prediction Competition) dataset. The goal is to predict `bRate` — the proportion of people who choose Gamble B over Gamble A — using tree-based ensemble methods.

The analysis covers EDA, feature engineering grounded in behavioral economics (prospect theory, loss aversion, expected value), and a comparison of three ML models: Random Forest, XGBoost, and LightGBM.

---

## Data

| File | Description |
|---|---|
| `data/c13k_selections.csv` | Per-problem behavioral data: gamble parameters, choice rates (`bRate`), feedback/ambiguity conditions |
| `data/c13k_problems.json` | Full outcome distributions for Gamble B (multi-outcome lotteries not captured in the CSV) |

### Key Columns

| Column | Description |
|---|---|
| `bRate` | Target — proportion of participants choosing Gamble B (0–1) |
| `Ha`, `La`, `pHa` | High/low outcome and probability for Gamble A |
| `Hb`, `pHb`, `Lb` | High/low outcome and probability for Gamble B |
| `LotShapeB` | Shape of Gamble B's lottery (0=undefined, 1=symmetric, 2=right-skewed, 3=left-skewed) |
| `LotNumB` | Number of outcomes in Gamble B's lottery |
| `Amb` | Whether probabilities are ambiguous (hidden) |
| `Feedback` | Whether participants received feedback after each choice |

---

## Structure

### 1. EDA

- Distribution of `bRate`: mean ~0.5, with extreme cases (always A or always B).
- Key findings:
  - **Ambiguity** significantly affects choices: people choose B ~4.9% more when probabilities are known (t-test significant, p ≈ 0).
  - **Feedback** has no meaningful effect (0.2% difference, p not significant).
  - **LotShapeB**: right-skewed lotteries attract more B choices — people overweight small probabilities of large wins.
  - **Loss presence in A**: when Gamble A can result in a loss, B rate increases by ~9.2%.
- Correlation heatmap of raw features: no single feature has strong linear correlation with `bRate`; EV-based engineered features are needed.

### 2. Feature Engineering

Features are engineered from both the CSV and JSON data, inspired by **Expected Utility Theory** and **Prospect Theory**:

**Expected Value features**
- `EV_A`, `EV_B_total` — expected value of each gamble
- `EV_diff` — how much better B is than A on average (r = +0.628 with bRate)
- `EV_ratio` — proportional EV advantage of B
- `EV_B_advantage` — binary flag: does B have higher EV?

**Risk / Variance features**
- `Var_A`, `Std_A`, `Std_B`, `Std_diff` — uncertainty measures
- `sharpe_A`, `sharpe_B` — risk-adjusted return (EV / Std)
- `B_Range`, `B_Var` — spread of Gamble B outcomes (from JSON)

**Loss Aversion features** (Prospect Theory: losses hurt ~2× more than equivalent gains)
- `loss_adj_EV_A`, `loss_adj_EV_B` — EVs penalized for losses
- `loss_adj_EV_diff` — loss-adjusted comparative advantage of B
- `has_Loss_A`, `has_Loss_B` — binary loss flags
- `loss_advantage` — B has no loss but A does
- `expected_loss_A`, `B_expected_loss` — expected magnitude of losses

**Relative / Ratio features**
- `Hb_over_Ha`, `Lb_over_La`, `pHb_over_pHa` — proportional comparisons between options

**Interaction features**
- `loss_A_X_EV_bad` — A has a loss AND worse EV (double aversion)
- `amb_X_loss_A` — ambiguity combined with loss in A

In total **25 engineered features** are selected based on correlation with `bRate`.

### 3. Modelling

All models use **5-fold stratified cross-validation** with **Optuna** for hyperparameter tuning (20 trials each).

#### Results Summary

| Model | MAE | R² | RMSE |
|---|---|---|---|
| Random Forest | 0.0715 | 0.827 | 0.0924 |
| XGBoost | 0.0660 | 0.843 | 0.0877 |
| **LightGBM** | **0.0650** | **0.849** | **0.0860** |

#### Top Features per Model

**Random Forest** — favors rich continuous features:
`EV_diff` > `loss_adj_EV_diff` > `bRate_std` > `EV_B_advantage` > `EV_ratio`

**XGBoost** — starts with binary splits, adds nuance:
`EV_B_advantage` > `B_all_losses` > `EV_diff` > `loss_advantage` > `amb_X_loss_A`

**LightGBM** — prioritizes information gain directly:
`bRate_std` > `EV_diff` > `loss_adj_EV_diff` > `Hb_over_Ha` > `Lb_over_La`

---

## Key Findings

- **Expected value is the main driver** of human choices, but it alone explains only ~39% of variance — people use more complex rules.
- **Loss aversion is real**: loss-adjusted EV features consistently rank in top 5 across all models.
- **Human disagreement (`bRate_std`) carries signal**: problems where people disagree strongly are inherently harder to predict and require different decision logic.
- **People think in ratios**: proportional features (Hb_over_Ha, EV_ratio) outperform absolute difference features in LightGBM.
- **LightGBM wins** due to its leaf-wise growth strategy, which directly maximizes information gain and handles behavioral regime shifts (e.g., all-loss scenarios) more effectively.

---

## Dependencies

```
pandas
numpy
scipy
matplotlib
seaborn
sklearn
xgboost
lightgbm
optuna
tqdm
```

---

## Best Model

**LightGBM** with Optuna-tuned hyperparameters:

```python
n_estimators     = 393
max_depth        = 10
learning_rate    = 0.0618
num_leaves       = 53
min_child_samples= 20
reg_alpha        = 0.806
reg_lambda       = 0.368
subsample        = 0.572
colsample_bytree = 0.508
```
