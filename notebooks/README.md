# Research Notebooks

Suggested reading order:

1. `01_EDA.ipynb` — inspect and combine raw market and factor data.
2. `02_Feature_Analysis.ipynb` — analyze cross-sectional factors and information coefficients.
3. `03_regime_detection_exploratory.ipynb` — explore HMM states and their relationship to factor ICs. This notebook fits on its full sample and is exploratory, not an out-of-sample evaluation.
4. `04_soft_weight_backtest.ipynb` and `05_hard_weight_backtest.ipynb` — inspect soft and hard regime-weighted backtests.
5. `06_result_analysis.ipynb` — compare holdings and posterior uncertainty.

Notebook outputs were cleared before publication. The notebooks expect the raw workbooks and intermediate Parquet files described in `../data/README.md`; those data files are not included. For the train/test workflow, use `../src/main.py`.
