import os
import pandas as pd
import numpy as np 
from scipy.stats import spearmanr
from config import factor_cols,  factor_list_str

def get_base_dir():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def dataload(data_path):
    # for certain data_path, import & rename & set index 
    df = pd.read_excel(data_path)
    df.rename(columns = {'Unnamed: 0':'Date'}, inplace = True)
    df.set_index('Date', inplace = True)

    return df

def WidetoLong(df, value_name):
    # given dataframe, convert it to long-format
    df = df.copy().reset_index()
    df_long = pd.melt(df, id_vars='Date', var_name='Stock', value_name=value_name)
    return df_long

def datamerge(base_df, DataFrame_list, cols_to_ffill):
    # given list of dataframe(not in type of string), merge them to data, then forward fill those columns.
    df = base_df.copy()
    for factor in DataFrame_list:
        df = df.merge(factor, on=['Date','Stock'], how='left')

    if cols_to_ffill is not None:
        df = df.sort_values(['Stock', 'Date'])
        df[cols_to_ffill] = df.groupby('Stock')[cols_to_ffill].ffill()
    return df

def add_momentum(df, window):
    df = df.copy()
    df[f'{window}_d_momentum'] = (
        df.groupby('Stock')['Return']
        .transform(lambda x: x.shift(1).rolling(window).sum())
    )

    return df

def add_volatility(df, window):
    df = df.copy()
    df[f'{window}_d_sigma'] = (
        df.groupby('Stock')['Return']
        .transform(lambda x: x.shift(1).rolling(window).std())
    )

    return df

def add_forward_return(df, horizon):
    # target --> "forward_time_d_return" --> "forward_20_d_return"
    df = df.copy()
    df[f'forward_{horizon}_d_return'] = df.groupby('Stock')['Return'].transform(lambda x: (x.shift(-1).rolling(int(horizon)).sum().shift(horizon-1)))
    
    return df

def winsorize_and_zscore(data, factor_cols):
    df = data.copy()

    def winsorize(x):
        q1 = x.quantile(0.01)
        q99 = x.quantile(0.99)
        return x.clip(q1, q99)

    def zscore(x):
        std = x.std()
        if std == 0 or np.isnan(std):
            return x * 0
        return (x - x.mean()) / std

    for col in factor_cols:
        if col == "Market_Cap":
            continue
        # cross-sectional winsorize
        df[col] = df.groupby('Date')[col].transform(winsorize)
        # cross-sectional z-score
        df[col] = df.groupby('Date')[col].transform(zscore)

    return df


def calc_factor_ic(data, factor, target_col="forward_20_d_return", min_obs=100):
    df = data.copy()
    ic_records = []

    for date, g in df.groupby("Date"):
        tmp = g[[factor, target_col]].copy()
        tmp = tmp.replace([np.inf, -np.inf], np.nan).dropna()

        if len(tmp) < min_obs:
            continue

        ic, pvalue = spearmanr(tmp[factor], tmp[target_col])

        ic_records.append({
            "Date": date,
            "Factor": factor,
            "IC": ic,
            "PValue": pvalue,
            "N": len(tmp)
        })

    return pd.DataFrame(ic_records)

def calc_all_factor_ic(df, factor_cols, target_col="forward_20_d_return", min_obs=100):
    ic_list = []

    for f in factor_cols:
        if f not in df.columns:
            print(f"Skipping missing factor: {f}")
            continue

        tmp = calc_factor_ic(
            df,
            factor=f,
            target_col=target_col,
            min_obs=min_obs
        )

        ic_list.append(tmp)

    if len(ic_list) == 0:
        return pd.DataFrame()

    ic = pd.concat(ic_list, axis=0, ignore_index=True)

    return ic

def build_dataset(
    momentum_windows=(10, 20),
    vol_windows=(10, 20),
    forward_horizon=20,
    calc_ic=True
):
    """
    This is the only function main.py needs to call.

    Returns:
        df  : panel dataframe, Date-Stock level
        ret : wide return dataframe, Date x Stock, used by HMM
        ic  : IC dataframe
    """

    print("Building dataset from:", __file__)

    BASE_DIR = get_base_dir()

    def path(p):
        return os.path.join(BASE_DIR, p)

    # -----------------------------
    # Load raw wide data
    # -----------------------------
    net_profit_growth = dataload(path('data/raw/profit_growth_ttm.xlsx'))
    pe = dataload(path('data/raw/pe_ttm.xlsx'))
    pb_lf = dataload(path('data/raw/pb_lf.xlsx'))
    mv = dataload(path('data/raw/mv.xlsx'))
    hbeta = dataload(path('data/raw/hbeta.xlsx'))
    fore_sale_growth = dataload(path('data/raw/fore_sales_growth_fy1.xlsx'))
    dividend = dataload(path('data/raw/dividendyield_ttm.xlsx'))
    close = dataload(path('data/raw/adjclose.xlsx'))
    roe = dataload(path('data/raw/roe_ttm.xlsx'))
    gross_profit = dataload(path('data/raw/gross_profit_margin_ttm.xlsx'))
    sales_growth = dataload(path('data/raw/sales_growth_ttm.xlsx'))

    # -----------------------------
    # Wide return for both panel and HMM
    # close is Date index x Stock columns
    # DataFrame.shift(1) 默认按 index 方向移动，所以这里是时间序列 return
    # -----------------------------
    ret = np.log(close / close.shift(1))

    # -----------------------------
    # Convert wide to long
    # -----------------------------
    ret_long = WidetoLong(ret, 'Return')
    roe_long = WidetoLong(roe, 'ROE')
    gross_profit_long = WidetoLong(gross_profit, 'Gross_Profit_Margin')
    sales_growth_long = WidetoLong(sales_growth, 'Sales_Growth')
    net_profit_growth_long = WidetoLong(net_profit_growth, 'Net_Profit_Growth')
    pb_lf_long = WidetoLong(pb_lf, 'PB_LF')
    pe_long = WidetoLong(pe, 'PE')
    dividend_long = WidetoLong(dividend, 'Dividend_Yield')
    hbeta_long = WidetoLong(hbeta, 'Hbeta')
    mv_long = WidetoLong(mv, 'Market_Cap')
    fore_sale_growth_long = WidetoLong(fore_sale_growth, 'Fore_Sale_Growth')

    factor_list = [
        roe_long,
        gross_profit_long,
        sales_growth_long,
        net_profit_growth_long,
        pb_lf_long,
        pe_long,
        dividend_long,
        hbeta_long,
        mv_long,
        fore_sale_growth_long
    ]

    # -----------------------------
    # Merge panel
    # -----------------------------
    df = datamerge(
        ret_long,
        factor_list,
        cols_to_ffill=factor_list_str
    )

    # -----------------------------
    # Add artificial features
    # -----------------------------
    for w in momentum_windows:
        df = add_momentum(df, w)

    for w in vol_windows:
        df = add_volatility(df, w)

    # -----------------------------
    # Add target
    # -----------------------------
    df = add_forward_return(df, forward_horizon)

    # -----------------------------
    # Normalize factors
    # -----------------------------
    df = winsorize_and_zscore(df, factor_cols)

    # -----------------------------
    # Calculate IC
    # -----------------------------
    if calc_ic:
        ic = calc_all_factor_ic(
            df,
            factor_cols=factor_cols,
            target_col=f'forward_{forward_horizon}_d_return',
            min_obs=100
        )
    else:
        ic = pd.DataFrame()

    print("Dataset built.")
    print("df shape:", df.shape)
    print("ret shape:", ret.shape)
    print("ic shape:", ic.shape)

    return df, ret, ic


if __name__ == "__main__":
    df, ret, ic = build_dataset()
    print(df.head())
    print(ic.head())