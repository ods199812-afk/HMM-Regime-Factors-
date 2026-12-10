import pandas as pd


def time_train_test_split(df, date_col="Date", train_ratio=0.7):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col].astype(str), format="%Y%m%d", errors="coerce")

    dates = sorted(df[date_col].dropna().unique())
    split_idx = int(len(dates) * train_ratio)

    train_dates = dates[:split_idx]
    test_dates = dates[split_idx:]

    train_df = df[df[date_col].isin(train_dates)].copy()
    test_df = df[df[date_col].isin(test_dates)].copy()

    split_date = test_dates[0]

    return train_df, test_df, split_date


def purge_train_by_horizon(train_df, horizon=20, date_col="Date"):
    """
    Remove last horizon dates from train set to avoid label leakage.
    """
    df = train_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    train_dates = sorted(df[date_col].dropna().unique())

    if len(train_dates) <= horizon:
        raise ValueError("Train period is too short for purge horizon.")

    safe_train_dates = train_dates[:-horizon]

    purged_train_df = df[df[date_col].isin(safe_train_dates)].copy()

    return purged_train_df


def split_ret_by_date(ret, split_date):
    """
    Split wide return matrix into train/test by split date.
    """
    ret_copy = ret.copy()
    ret_copy.index = pd.to_datetime(ret_copy.index.astype(str), format="%Y%m%d", errors="coerce")

    train_ret = ret_copy[ret_copy.index < split_date].copy()
    test_ret = ret_copy[ret_copy.index >= split_date].copy()

    return train_ret, test_ret