import pandas as pd 
import numpy as np 
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from scipy.special import logsumexp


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


def ensure_datetime_index(index):
    s = ensure_datetime_series(pd.Series(index))
    return pd.DatetimeIndex(s.values)


def _to_datetime_index(index):
    """
    Convert index like 20210104 / '20210104' / datetime to datetime.
    """
    return pd.to_datetime(index.astype(str), format="%Y%m%d", errors="coerce")

def build_regime_features(ret):
    """
    Build Date-level regime features from wide return dataframe.

    Parameters
    ----------
    ret : DataFrame
        Wide return matrix.
        index = Date
        columns = Stock

    Returns
    -------
    X_clean : DataFrame
        Date-level HMM feature matrix.
        index = datetime Date
    """

    X = pd.DataFrame({
        "breadth": (ret > 0).mean(axis=1),
        "vol": ret.std(axis=1),
        "ret": ret.mean(axis=1),
        "abs_ret": ret.abs().mean(axis=1),

        "ret_5d_roll": ret.mean(axis=1).rolling(5).mean(),
        "ret_20d_roll": ret.mean(axis=1).rolling(20).mean(),

        "ret_5d_vol": ret.std(axis=1).rolling(5).mean(),
        "ret_20d_vol": ret.std(axis=1).rolling(20).mean(),

        "ret_abs_5d_roll": ret.abs().mean(axis=1).rolling(5).mean(),
        "ret_abs_20d_roll": ret.abs().mean(axis=1).rolling(20).mean()
    })

    X.index = ensure_datetime_index(ret.index)
    X_clean = X.replace([np.inf, -np.inf], np.nan).dropna().copy()

    return X_clean

def fit_predict_hmm(regime_X, n_components=3, covariance_type="full", n_iter=200, random_state=42):
    """Fit a Gaussian HMM and return causal filtered state probabilities."""
    model, scaler = fit_hmm_model(
        regime_X,
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state
    )
    regime_df, posterior_df = predict_hmm_model(regime_X, model, scaler)
    return regime_df, posterior_df, model, scaler

def build_regime_pipeline(ret, n_components=3, covariance_type="full", n_iter=200, random_state=42):
    """
    One-stop regime pipeline:
        ret -> regime_X -> HMM -> regime_df + posterior_df
    """

    regime_X = build_regime_features(ret)

    regime_df, posterior_df, model, scaler = fit_predict_hmm(
        regime_X,
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state
    )

    return regime_X, regime_df, posterior_df, model, scaler

def add_regime_into_ic(ic, regime_df):
    """
    Merge daily IC result with daily regime label.

    Parameters
    ----------
    ic : DataFrame
        Date | Factor | IC | PValue | N

    regime_df : DataFrame
        Date | regime

    Returns
    -------
    ic_regime : DataFrame
        Date | Factor | IC | PValue | N | regime
    """

    ic_df = ic.copy()
    reg = regime_df.copy()

    ic_df["Date"] = ensure_datetime_series(ic_df["Date"])
    reg["Date"] = ensure_datetime_series(reg["Date"])

    ic_regime = ic_df.merge(
        reg[["Date", "regime"]],
        on="Date",
        how="inner"
    )

    return ic_regime

def ic_matrix_by_regime(ic_regime):
    """
    Calculate factor IC statistics under each regime.

    Parameters
    ----------
    ic_regime : DataFrame
        Date | Factor | IC | PValue | N | regime

    Returns
    -------
    ic_matrix : DataFrame
        index = Factor
        columns = regime
        values = IC_Mean

    ic_stats : DataFrame
        detailed IC statistics
    """

    df = ic_regime.copy()

    ic_stats = (
        df.groupby(["regime", "Factor"])
        .agg(
            IC_Mean=("IC", "mean"),
            IC_Std=("IC", "std"),
            IC_Positive_Ratio=("IC", lambda x: (x > 0).mean()),
            IC_Count=("IC", "count")
        )
        .reset_index()
    )

    ic_stats["ICIR"] = ic_stats["IC_Mean"] / ic_stats["IC_Std"]

    ic_matrix = ic_stats.pivot(
        index="Factor",
        columns="regime",
        values="IC_Mean"
    )

    return ic_matrix, ic_stats

def build_regime_factor_loadings(ic_matrix, posterior_df, method="soft", normalize_ic=True):
    """
    Convert regime posterior probabilities + regime IC matrix into daily factor loadings.

    Parameters
    ----------
    ic_matrix : DataFrame
        index = factor names
        columns = regime labels, e.g. 0, 1, 2
        values = mean IC under each regime

    posterior_df : DataFrame
        Date | Prob_Regime_0 | Prob_Regime_1 | Prob_Regime_2

    method : str
        "soft" : posterior-weighted IC loading
        "hard" : choose max-posterior regime, then use that regime's IC loading

    normalize_ic : bool
        Whether to normalize IC within each regime by abs sum.

    Returns
    -------
    loadings_df : DataFrame
        index = Date
        columns = factor names
        values = daily factor loading
    """

    ic = ic_matrix.copy()
    prob = posterior_df.copy()

    prob["Date"] = pd.to_datetime(prob["Date"])
    prob = prob.set_index("Date")

    prob_cols = [c for c in prob.columns if c.startswith("Prob_Regime_")]
    prob = prob[prob_cols].copy()

    # Prob_Regime_0 -> 0
    prob.columns = [int(c.replace("Prob_Regime_", "")) for c in prob.columns]

    # align regime columns
    ic.columns = ic.columns.astype(int)
    common_regimes = [c for c in prob.columns if c in ic.columns]

    ic = ic[common_regimes].copy()
    prob = prob[common_regimes].copy()

    if normalize_ic:
        ic_used = ic.div(ic.abs().sum(axis=0), axis=1).fillna(0)
    else:
        ic_used = ic.fillna(0)

    if method == "soft":
        regime_weight = prob

    elif method == "hard":
        regime_weight = prob.apply(
            lambda row: (row == row.max()).astype(int),
            axis=1
        )

    else:
        raise ValueError("method must be either 'soft' or 'hard'")

    loadings_array = regime_weight.values @ ic_used.T.values

    loadings_df = pd.DataFrame(
        loadings_array,
        index=prob.index,
        columns=ic_used.index
    )

    return loadings_df


'''
def soft_regime_weights(ic_matrix, posterior_df):
    """
    Convert regime posterior probabilities + regime IC matrix into daily factor weights.

    Parameters
    ----------
    ic_matrix : DataFrame
        index = factor names
        columns = regime labels, e.g. 0, 1, 2
        values = mean IC under each regime

    posterior_df : DataFrame
        Date | Prob_Regime_0 | Prob_Regime_1 | Prob_Regime_2

    Returns
    -------
    weights_df : DataFrame
        index = Date
        columns = factor names
        values = daily factor weight
    """

    ic = ic_matrix.copy()
    prob = posterior_df.copy()

    prob["Date"] = pd.to_datetime(prob["Date"])
    prob = prob.set_index("Date")

    prob_cols = [c for c in prob.columns if c.startswith("Prob_Regime_")]
    prob = prob[prob_cols].copy()

    # Prob_Regime_0 -> 0, Prob_Regime_1 -> 1, ...
    prob.columns = [int(c.replace("Prob_Regime_", "")) for c in prob.columns]

    # 保证 ic_matrix 和 posterior 的 regime columns 对齐
    common_regimes = [c for c in prob.columns if c in ic.columns]

    ic = ic[common_regimes].copy()
    prob = prob[common_regimes].copy()

    # 每个 regime 下，把 factor IC 归一化成权重
    ic_norm = ic.div(ic.abs().sum(axis=0), axis=1).fillna(0)

    weights_array = prob.values @ ic_norm.T.values

    weights_df = pd.DataFrame(
        weights_array,
        index=prob.index,
        columns=ic_norm.index
    )

    return weights_df
'''
def attach_regime_to_panel(df, regime_df):
    """
    Attach regime label to Date-Stock panel dataframe.
    """

    panel = df.copy()
    reg = regime_df.copy()

    panel["Date"] = ensure_datetime_series(panel["Date"])
    reg["Date"] = ensure_datetime_series(reg["Date"])

    panel = panel.merge(reg[["Date", "regime"]], on="Date", how="left")

    return panel


def fit_hmm_model(
    train_X,
    n_components=3,
    covariance_type="full",
    n_iter=200,
    random_state=42
):
    """
    Fit HMM using train regime features only.

    Parameters
    ----------
    train_X : DataFrame
        Date-level regime features from training period.

    Returns
    -------
    model : fitted GaussianHMM
    scaler : fitted StandardScaler
    """

    X = train_X.copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = GaussianHMM(
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state
    )

    model.fit(X_scaled)

    return model, scaler


def predict_hmm_model(X, model, scaler, initial_state_probs=None):
    """Return causal, filtered HMM state probabilities for each date.

    Each row uses only observations up to and including that row. For a
    continuation after a training sample, pass the one-step-ahead state prior
    derived from the final training posterior and ``model.transmat_``.
    """
    X_copy = X.copy()
    if X_copy.empty:
        raise ValueError("X must contain at least one observation.")

    X_scaled = scaler.transform(X_copy)
    log_emissions = model._compute_log_likelihood(X_scaled)

    if initial_state_probs is None:
        initial_state_probs = model.startprob_
    initial_state_probs = np.asarray(initial_state_probs, dtype=float)
    if initial_state_probs.shape != (model.n_components,):
        raise ValueError("initial_state_probs must have one value per HMM state.")
    if np.any(initial_state_probs < 0) or not np.isfinite(initial_state_probs).all():
        raise ValueError("initial_state_probs must be finite and non-negative.")
    total = initial_state_probs.sum()
    if total <= 0:
        raise ValueError("initial_state_probs must sum to a positive value.")
    initial_state_probs = initial_state_probs / total

    with np.errstate(divide="ignore"):
        log_start = np.log(initial_state_probs)
        log_trans = np.log(model.transmat_)

    log_filtered = np.empty_like(log_emissions)
    log_filtered[0] = log_start + log_emissions[0]
    log_filtered[0] -= logsumexp(log_filtered[0])

    for t in range(1, len(X_scaled)):
        log_filtered[t] = log_emissions[t] + logsumexp(
            log_filtered[t - 1][:, None] + log_trans,
            axis=0
        )
        log_filtered[t] -= logsumexp(log_filtered[t])

    posterior = np.exp(log_filtered)
    regimes = posterior.argmax(axis=1)

    regime_df = pd.DataFrame({
        "Date": X_copy.index,
        "regime": regimes
    })

    posterior_df = pd.DataFrame(
        posterior,
        columns=[f"Prob_Regime_{i}" for i in range(model.n_components)]
    )
    posterior_df.insert(0, "Date", X_copy.index)

    return regime_df, posterior_df

"""
def HiddenMarkov(ret):
    
    X = pd.DataFrame({
    "breadth": (ret > 0).mean(axis=1),
    "vol": ret.std(axis=1),
    "ret": ret.mean(axis=1),
    'abs_ret': ret.abs().mean(axis = 1),
    'ret_5d_roll':ret.mean(axis =1).rolling(5).mean(),
    'ret_20d_roll':ret.mean(axis = 1).rolling(20).mean(),   
    'ret_5d_vol': ret.std(axis = 1).rolling(5).mean(),
    'ret_20d_vol': ret.std(axis = 1).rolling(20).mean(),
    'ret_abs_5d_roll': ret.abs().mean(axis = 1).rolling(5).mean(),
    'ret_abs_20d_roll' : ret.abs().mean(axis = 1).rolling(20).mean()
})
    
    X.index = pd.to_datetime(ret.index.astype(str),format="%Y%m%d",errors="coerce")
    X_clean = X.dropna().copy() 
    X_scaled = StandardScaler().fit_transform(X_clean)

    GaussianHMM(random_state= 42)
    model = GaussianHMM(n_components = 3, covariance_type = 'full', n_iter = 200)
    model.fit(X_scaled)
    
    regime = model.predict(X_scaled)
    regime_df = X_clean.copy()
    regime_df['regime'] = regime
    
    posterior  = model.predict_proba(X_scaled)
    posterior_df = pd.DataFrame(posterior, columns=[f"Prob_Regime_{i}" for i in range(model.n_components)], index=X_clean.index)

    return posterior_df, regime_df

def add_regime_into_ic(ic, regime):
    df = ic.copy()
    df['Date'] = pd.to_datetime(df['Date'], format = '%Y%m%d', errors = 'coerce')
    return df.merge(regime[["Date", "Regime"]], on="Date", how="inner")

def ic_matrix_by_regime(ic_regime):
    df = ic_regime.copy()
    df = (
    df.groupby(["Regime", "Factor"]).agg(
        IC_Mean=("IC", "mean"),
        IC_Std=("IC", "std"),
        IC_Positive_Ratio=("IC", lambda x: (x > 0).mean()),
        IC_Count=("IC", "count")
    ).reset_index()
    )

    df["ICIR"] = (df["IC_Mean"]/ df["IC_Std"])
    
    ic_matrix_by_regime = df.pivot(index="Factor", columns="Regime",values="IC_Mean")
    return ic_matrix_by_regime

def soft_regime_weights(ic_matrix, posterior_df):

    posterior_df.set_index('Date', inplace = True)
    ic = ic_matrix.copy()
    prob = posterior_df.copy()
    ic.columns = [0, 1, 2]
    prob = prob[['Prob_Regime_0', 'Prob_Regime_1', 'Prob_Regime_2']]
    prob.columns = [0, 1, 2]
    ic = ic.div(ic.abs().sum(axis=0), axis=1)
    weights_array = prob.values @ ic.T.values
    weights_df = pd.DataFrame(
        weights_array,
        index=prob.index,      # Date
        columns=ic.index       # factor names
    )
    return weights_df
"""