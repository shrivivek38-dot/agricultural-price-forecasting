# Agricultural Price Forecasting and Spike Detection

Course project analysing **42,132 historical price records** for wheat, rice, maize, jowar and bajra across five Indian states. The project compares CatBoost, XGBoost and LightGBM for modal-price regression and price-spike classification. The Streamlit app explores historical prices and generates estimates from the supplied fold-7 models.

[Project report](reports/Agricultural_Price_Forecasting_Report.pdf) · [Analysis notebook](notebooks/01_price_forecasting_review.ipynb) · [Data dictionary](data/README.md) · [Model and evaluation notes](models/README.md)

![Fold-by-fold RMSE, R², F1 and PR AUC for three boosting models](figures/02_fold_performance.png)

## Results

Unweighted means across the seven folds in the supplied evaluation files. Each row represents one model.

| Model | Regression MAE ↓ | RMSE ↓ | R² ↑ | Spike precision ↑ | Recall ↑ | F1 ↑ | PR AUC ↑ | ROC AUC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | **83.56** | **218.80** | **0.930** | 0.516 | 0.345 | 0.380 | **0.426** | **0.797** |
| XGBoost | 96.32 | 241.53 | 0.916 | **0.519** | 0.321 | 0.372 | 0.418 | 0.795 |
| LightGBM | 84.02 | 232.06 | 0.921 | 0.405 | **0.467** | **0.400** | 0.420 | 0.788 |

CatBoost had the lowest average regression error and the highest average precision–recall AUC. LightGBM had the highest recall and F1 at the operating points in the supplied results. CatBoost fold 7 reached R² **0.972** and PR AUC **0.624**. The seven-fold averages show the variation in performance across the supplied evaluation.

## Data and features

- One row per observed date, commodity and state, from **January 2016 to October 2025**. The panel covers 17 distinct commodity–state series. Several series end earlier, including all five Karnataka series in February 2025.
- The fold-7 models use 41 inputs, including commodity and state IDs, the three price fields, calendar and cyclical terms, price lags, rolling statistics, momentum, volatility and historical price spreads.
- Lags and rolling windows use **observation counts** within a series. The rolling inputs exclude the current row. `days_since_previous` records the elapsed time between observations, so gaps stay visible.
- The app creates a feature row from the observed or simulated history, uses the latest three prices as proxies for unavailable future prices and feeds each model’s predictions back into its own history for multiday forecasts.

## Run locally

Use Python 3.12. Open a terminal in the repository root and activate a virtual environment (`source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in PowerShell).

```bash
python -m venv .venv
# Activate the environment before continuing.
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Choose a state and commodity, then select the date immediately after the last recorded observation to reproduce a one-step example. The app includes a historical chart, model estimates and CSV download. No dataset or model downloads are required after installing dependencies.

```bash
python analysis.py
python build_report.py
python -m nbconvert --to notebook --execute --inplace notebooks/01_price_forecasting_review.ipynb
```

| Path | Contents |
| --- | --- |
| `app.py`, `forecasting.py` | Streamlit entry point and native-model inference |
| `feature_engineering.py`, `config.py` | Grouped historical feature calculations and paths |
| `data/` | Historical price snapshot and ID lookups |
| `models/` | Six native fold-7 models and a conversion manifest |
| `results/` | Original per-fold results, computed summaries, coverage and dataset checks |
| `figures/` | Data-coverage and model-performance charts in PNG and SVG |
| `notebooks/`, `reports/` | Executed analysis notebook and PDF project report |

## Scope and limitations

The package reproduces analysis of the exported results and executes inference with the supplied estimators. Fold dates, training code, benchmark predictions, original spike target construction and calibration were unavailable. The data export also omits the original market-level aggregation and denomination metadata. Price error metrics therefore use the original data units. The work does not establish a deployment-time or long-horizon performance estimate, and a spike score should be read as experimental. The price thresholds in the app show the supplied +10% and +20% reference levels.
