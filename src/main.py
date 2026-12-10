import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from dataloader import build_dataset, calc_all_factor_ic
from datasplit import time_train_test_split, purge_train_by_horizon
from regime import (
    build_regime_features,
    fit_hmm_model,
    predict_hmm_model,
    add_regime_into_ic,
    ic_matrix_by_regime,
    build_regime_factor_loadings
)
from config import factor_cols

from strategy import (
    attach_weights_to_panel,
    add_dynamic_score,
    rebalance_long_short_backtest,
    performance_summary
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_dir = os.path.join(BASE_DIR, "output")
os.makedirs(output_dir, exist_ok=True)


FORWARD_HORIZON = 20
TARGET_COL = f"forward_{FORWARD_HORIZON}_d_return"
REBALANCE_FREQ = 20
   # "soft" or "hard"

# 1. Build full dataset
df, ret, _ = build_dataset(
    forward_horizon=FORWARD_HORIZON,
    calc_ic=False
)


# 2. Split panel data
train_df, test_df, split_date = time_train_test_split(
    df,
    date_col="Date",
    train_ratio=0.7
)

train_df_purged = purge_train_by_horizon(
    train_df,
    horizon=FORWARD_HORIZON,
    date_col="Date"
)


# 3. Calculate train IC only
train_ic = calc_all_factor_ic(
    train_df_purged,
    factor_cols=factor_cols,
    target_col=TARGET_COL,
    min_obs=100
)


# 4. Build regime features from full ret, then split regime_X
regime_X = build_regime_features(ret)

train_regime_X = regime_X[regime_X.index < split_date].copy()
test_regime_X = regime_X[regime_X.index >= split_date].copy()


# 5. Fit HMM on train only
model, scaler = fit_hmm_model(
    train_regime_X,
    n_components=3
)


# 6. Predict train regime and test posterior
train_regime_df, train_posterior_df = predict_hmm_model(
    train_regime_X,
    model,
    scaler
)

train_prob_cols = [
    f"Prob_Regime_{i}" for i in range(model.n_components)
]
last_train_posterior = train_posterior_df[train_prob_cols].iloc[-1].to_numpy()
test_state_prior = last_train_posterior @ model.transmat_

test_regime_df, test_posterior_df = predict_hmm_model(
    test_regime_X,
    model,
    scaler,
    initial_state_probs=test_state_prior
)


# 7. Use train IC + train regime to learn regime IC matrix
train_ic_regime = add_regime_into_ic(
    train_ic,
    train_regime_df
)



ic_matrix, ic_stats = ic_matrix_by_regime(train_ic_regime)


# 8. Use test posterior to generate daily factor weights
all_summaries = {}
all_bt = {}
all_holdings = {}

for method in ["soft", "hard"]:

    print(f"\n==============================")
    print(f"Running loading method: {method}")
    print(f"==============================")

    # 8. Use test posterior to generate daily factor loadings
    test_weights_df = build_regime_factor_loadings(
        ic_matrix,
        test_posterior_df,
        method=method,
        normalize_ic=True
    )

    # 9. Attach loadings to panel
    test_scored_df, usable_factors = attach_weights_to_panel(
        test_df,
        test_weights_df,
        factor_cols=factor_cols,
        date_col="Date"
    )

    print("usable_factors:")
    print(usable_factors)

    # 10. Add score
    test_scored_df = add_dynamic_score(
        test_scored_df,
        factor_cols=usable_factors,
        score_col="score"
    )

    print("test_scored_df:")
    print(test_scored_df[["Date", "Stock", "score", TARGET_COL]].head())

    # 11. Backtest
    bt, holdings = rebalance_long_short_backtest(
        test_scored_df,
        target_col=TARGET_COL,
        score_col="score",
        date_col="Date",
        stock_col="Stock",
        rebalance_freq=REBALANCE_FREQ,
        top_n=50,
        q=0.2,
        min_obs=100,
        long_short=False
    )

    # 12. Performance summary
    summary = performance_summary(
        bt,
        ret_col="strategy_simple_ret",
        nav_col="nav",
        periods_per_year=252 / REBALANCE_FREQ
    )

    print(f"\nsummary ({method}):")
    print(summary)

    all_summaries[method] = summary
    all_bt[method] = bt
    all_holdings[method] = holdings

    # save individual nav
    plt.figure(figsize=(10, 5))
    plt.plot(bt["Date"], bt["nav"])
    plt.title(f"HMM Regime-Aware Factor Strategy NAV ({method})")
    plt.xlabel("Date")
    plt.ylabel("NAV")
    plt.grid(True)
    plt.savefig(
        os.path.join(output_dir, f"hmm_factor_nav_{method}.png"),
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()


plt.figure(figsize=(10, 5))

for method, bt in all_bt.items():
    plt.plot(bt["Date"], bt["nav"], label=method)

plt.title("Soft vs Hard Regime Factor Strategy NAV")
plt.xlabel("Date")
plt.ylabel("NAV")
plt.legend()
plt.grid(True)
plt.savefig(
    os.path.join(output_dir, "hmm_factor_nav_soft_vs_hard.png"),
    dpi=150,
    bbox_inches="tight"
)
plt.show()


all_bt["soft"].to_parquet(
    os.path.join(output_dir, "soft_bt.parquet")
)

all_bt["hard"].to_parquet(
    os.path.join(output_dir, "hard_bt.parquet")
)

all_holdings["soft"].to_parquet(
    os.path.join(output_dir, "soft_holdings.parquet")
)

all_holdings["hard"].to_parquet(
    os.path.join(output_dir, "hard_holdings.parquet")
)

summary_compare = pd.DataFrame(all_summaries).T

summary_compare.to_csv(
    os.path.join(output_dir, "summary_soft_vs_hard.csv")
)

print("Saved files to:", output_dir)
print(os.listdir(output_dir))