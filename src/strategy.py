import pandas as pd
import numpy as np


def ensure_datetime_series(x):
    """
    Robust datetime converter.
    Handles:
    - 20210104
    - '20210104'
    - '2021-01-04'
    - Timestamp
    """
    s = pd.Series(x).copy()

    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s).dt.normalize()

    ss = s.astype(str).str.strip()
    ss = ss.str.replace(r"\.0$", "", regex=True)

    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    mask_yyyymmdd = ss.str.fullmatch(r"\d{8}")

    out.loc[mask_yyyymmdd] = pd.to_datetime(
        ss.loc[mask_yyyymmdd],
        format="%Y%m%d",
        errors="coerce"
    )

    out.loc[~mask_yyyymmdd] = pd.to_datetime(
        ss.loc[~mask_yyyymmdd],
        errors="coerce"
    )

    return out.dt.normalize()


def attach_weights_to_panel(test_df, weights_df, factor_cols, date_col="Date"):
    """
    Merge daily factor weights into Date-Stock panel data.

    test_df:
        Date | Stock | factor columns | forward return

    weights_df:
        index = Date
        columns = factor names

    return:
        test_df with weight columns:
        w_ROE, w_PE, w_10_d_momentum, ...
    """

    df = test_df.copy()
    weights = weights_df.copy()

    df[date_col] = ensure_datetime_series(df[date_col])

    # weights_df usually has Date as index
    if "Date" in weights.columns:
        weights["Date"] = ensure_datetime_series(weights["Date"])
    else:
        weights = weights.reset_index()
        weights = weights.rename(columns={weights.columns[0]: "Date"})
        weights["Date"] = ensure_datetime_series(weights["Date"])

    usable_factors = [f for f in factor_cols if f in df.columns and f in weights.columns]

    if len(usable_factors) == 0:
        raise ValueError("No common factors between test_df and weights_df.")

    weights = weights[["Date"] + usable_factors].copy()

    weight_rename = {f: f"w_{f}" for f in usable_factors}
    weights = weights.rename(columns=weight_rename)

    df = df.merge(weights, left_on=date_col, right_on="Date", how="left")

    if "Date_y" in df.columns:
        df = df.drop(columns=["Date_y"])
        df = df.rename(columns={"Date_x": "Date"})

    return df, usable_factors


def add_dynamic_score(df, factor_cols, score_col="score"):
    """
    score_i,t = sum_k factor_i,t,k * weight_t,k
    """

    out = df.copy()

    score = pd.Series(0.0, index=out.index)

    used_factors = []

    for f in factor_cols:
        w_col = f"w_{f}"

        if f not in out.columns or w_col not in out.columns:
            continue

        score += out[f].fillna(0) * out[w_col].fillna(0)
        used_factors.append(f)

    if len(used_factors) == 0:
        raise ValueError("No valid factor-weight pairs found for scoring.")

    out[score_col] = score

    return out


def rebalance_long_short_backtest(
    df,
    target_col="forward_20_d_return",
    score_col="score",
    date_col="Date",
    stock_col="Stock",
    rebalance_freq=20,
    q=0.2,
    top_n=None,
    bottom_n=None,
    min_obs=100,
    long_short=True
):
    """
    Non-overlapping 20-day backtest.

    Every rebalance_freq trading days:
        - rank stocks by score
        - long top q
        - short bottom q if long_short=True
        - use forward_20_d_return as holding-period log return

    Since target_col is log return:
        NAV = exp(cumsum(strategy_log_return))
    """

    data = df.copy()
    data[date_col] = ensure_datetime_series(data[date_col])

    dates = sorted(data[date_col].dropna().unique())
    rebalance_dates = dates[::rebalance_freq]

    bt_records = []
    holding_records = []

    for date in rebalance_dates:
        g = data[data[date_col] == date].copy()

        tmp = g[[stock_col, score_col, target_col]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if len(tmp) < min_obs:
            continue

        tmp = tmp.sort_values(score_col, ascending=False)

        if top_n is not None:
            long_book = tmp.head(top_n).copy()
        else:
            long_cutoff = tmp[score_col].quantile(1 - q)
            long_book = tmp[tmp[score_col] >= long_cutoff].copy()

        if long_short:
            if bottom_n is not None:
                short_book = tmp.tail(bottom_n).copy()
            else:
                short_cutoff = tmp[score_col].quantile(q)
                short_book = tmp[tmp[score_col] <= short_cutoff].copy()
        else:
            short_book = pd.DataFrame()

        long_log_ret = long_book[target_col].mean()

        if long_short:
            short_log_ret = short_book[target_col].mean()
            strategy_log_ret = long_log_ret - short_log_ret
        else:
            short_log_ret = np.nan
            strategy_log_ret = long_log_ret

        bt_records.append({
                "Date": date,
                "n_universe": len(tmp),
                "n_long": len(long_book),
                "n_short": len(short_book) if long_short else 0,
                "long_log_ret": long_log_ret,
                "short_log_ret": short_log_ret if long_short else np.nan,
                "strategy_log_ret": strategy_log_ret,
                "strategy_simple_ret": np.exp(strategy_log_ret) - 1
        })

        long_book["Date"] = date
        long_book["side"] = "long"
        holding_records.append(long_book)

        if long_short:
            short_book["Date"] = date
            short_book["side"] = "short"
            holding_records.append(short_book)

    bt = pd.DataFrame(bt_records)

    if len(bt) > 0:
        bt["nav"] = np.exp(bt["strategy_log_ret"].fillna(0).cumsum())
        bt["cum_simple_ret"] = bt["nav"] - 1

    holdings = pd.concat(holding_records, ignore_index=True) if len(holding_records) > 0 else pd.DataFrame()

    return bt, holdings


def performance_summary(bt, ret_col="strategy_simple_ret", nav_col="nav", periods_per_year=252 / 20):
    """
    Simple performance summary for non-overlapping 20-day strategy.
    """

    if len(bt) == 0:
        return pd.Series(dtype=float)

    r = bt[ret_col].dropna()

    ann_ret = bt[nav_col].iloc[-1] ** (periods_per_year / len(bt)) - 1
    ann_vol = r.std() * np.sqrt(periods_per_year)

    sharpe = np.nan
    if ann_vol != 0 and not np.isnan(ann_vol):
        sharpe = ann_ret / ann_vol

    drawdown = bt[nav_col] / bt[nav_col].cummax() - 1
    max_dd = drawdown.min()

    summary = pd.Series({
        "Total Return": bt[nav_col].iloc[-1] - 1,
        "Annualized Return": ann_ret,
        "Annualized Vol": ann_vol,
        "Sharpe-like": sharpe,
        "Max Drawdown": max_dd,
        "Num Rebalance": len(bt)
    })

    return summary