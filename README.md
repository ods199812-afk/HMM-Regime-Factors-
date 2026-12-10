# Regime-Conditioned Equity Factor Allocation

A research project that uses a Gaussian Hidden Markov Model (HMM) to identify latent market regimes, then studies whether equity-factor information coefficients (ICs) differ across regimes. The project turns regime probabilities into daily factor weights and evaluates a simple cross-sectional strategy on a chronological holdout period.

## Research workflow

1. Build daily market features from cross-sectional returns: market breadth, equal-weight return, volatility, absolute return, and rolling summaries.
2. Fit a three-state Gaussian HMM and infer state probabilities. The state count is a modeling choice, not a known number of true market regimes.
3. Estimate factor ICs within training-period regimes for 13 technical and fundamental factors.
4. Form soft (posterior-weighted) and hard (most likely state) factor weights, rank stocks, and evaluate a held-out long-only portfolio.

The main workflow in `src/main.py` uses a chronological train/test split, purges training labels by the forward-return horizon, fits the scaler and HMM on training data only, and uses forward-filtered state probabilities for sequential inference. At the train/test boundary, the last training posterior is propagated through the transition matrix to initialize the test filter.

## Project layout

- `src/` — reusable data loading, date splitting, HMM regime inference, factor weighting, and backtest code.
- `notebooks/` — exploratory analysis and step-by-step research notebooks. Notebook outputs have been cleared; run them with the required data files in place.
- `data/README.md` — expected inputs and notes on data handling.
- `reports/` — placeholder for locally generated figures and reports. Generated results are not included in this repository snapshot.

## Setup

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place the required source workbooks under `data/raw/`, following `data/README.md`, then run:

```bash
python src/main.py
```

The script writes generated backtest files and figures to `output/`, which is ignored by Git. Raw and processed market data are not included; confirm your data provider's terms before using or sharing any data-derived files.

## Notebooks

Open notebooks from the `notebooks/` directory so their relative `../data/` paths resolve. The regime-detection notebook is exploratory and fits an HMM across its sample to inspect state characteristics; it is not an out-of-sample evaluation. The final chronological holdout workflow is in `src/main.py`.

## Modeling caveats

- HMM states are latent statistical clusters. Their numeric labels are arbitrary and do not establish that a state is a stable or economically meaningful market regime.
- The three-state specification is a modeling choice. Results can depend on the number of states, initialization, feature selection, and sample period.
- Gaussian emissions and first-order Markov transitions are simplifying assumptions. Real market dynamics may violate them.
- Regime-conditioned factor ICs and the illustrative backtest can be sensitive to data quality, universe construction, survivorship, execution assumptions, and transaction costs. The supplied workflow is for research and is not evidence of deployable performance.

## License

No license is currently included. All rights remain with the author unless a license is added.
