"""Audit the price panel and summarize the supplied model evaluation tables."""

from hashlib import sha256
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from config import DATA, MODEL_NAMES, RESULTS, ROOT
from feature_engineering import KEY, PRICES

FIGURES = ROOT / 'figures'
METRICS = {'regression': ['MAE', 'RMSE', 'R2'],
           'classification': ['Precision', 'Recall', 'F1', 'PR_AUC', 'ROC_AUC']}
COLORS = {'CatBoost': '#087b70', 'XGBoost': '#b74b32', 'LightGBM': '#42628f'}
NAVY, SLATE, GRID = '#182d3b', '#4b606c', '#dee9e8'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': NAVY,
                     'axes.labelcolor': SLATE, 'xtick.color': SLATE, 'ytick.color': SLATE,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'axes.spines.bottom': False,
                     'svg.hashsalt': 'agricultural-price-forecasting'})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_history():
    history = pd.read_csv(DATA / 'historical_prices.csv', parse_dates=['date'])
    required = ['date', *KEY, *PRICES]
    require(set(history.columns) == set(required), 'Unexpected historical price columns')
    require(not history[required].isna().any().any(), 'Unexpected missing cell in the snapshot')
    require(not history.duplicated(['date', *KEY]).any(), 'Duplicate crop-state-date key')
    require(np.isfinite(history[PRICES]).all().all() and history[PRICES].gt(0).all().all(),
            'Non-positive or non-finite price')
    require((history['min_price'].le(history['modal_price']) &
             history['modal_price'].le(history['max_price'])).all(), 'Price ordering violation')
    states = pd.read_csv(DATA / 'states.csv')
    crops = pd.read_csv(DATA / 'commodities.csv')
    history = history.merge(states, on='census_state_id', how='left', validate='many_to_one')
    history = history.merge(crops, on='commodity_id', how='left', validate='many_to_one')
    require(not history[['state_name', 'commodity_name']].isna().any().any(), 'Unmapped ID')
    return history.sort_values([*KEY, 'date'])


def build_coverage(history):
    labels = ['state_name', 'commodity_name']
    by_series = history.groupby(labels)
    coverage = by_series['date'].agg(observations='size', first_date='min', last_date='max')
    gaps = by_series['date'].diff().dt.days
    coverage['max_gap_days'] = gaps.groupby([history[label] for label in labels]).max().astype(int)
    coverage['period_calendar_days'] = (coverage['last_date'] - coverage['first_date']).dt.days + 1
    coverage['observed_days_pct'] = 100 * coverage['observations'] / coverage['period_calendar_days']
    return coverage.reset_index()


def read_scores(kind):
    data = pd.read_csv(RESULTS / f'{kind}_results.csv')
    columns = METRICS[kind]
    require(list(data.columns) == ['Fold', 'Model', *columns] and np.isfinite(data[columns]).all().all(),
            f'Unexpected {kind} score columns or missing values')
    expected = {(fold, model) for fold in range(1, 8) for model in MODEL_NAMES}
    require(len(data) == len(expected) and set(zip(data['Fold'], data['Model'])) == expected,
            f'Incomplete or repeated evaluation fold in {kind}')
    if kind == 'classification':
        require((data[columns].ge(0) & data[columns].le(1)).all().all(), 'Classification score outside [0, 1]')
    else:
        require(data[['MAE', 'RMSE']].ge(0).all().all() and data['R2'].le(1).all(), 'Invalid regression metric')
    return data


def summarize_scores(scores):
    summaries = []
    for kind, data in scores.items():
        ordered = data.melt(id_vars=['Fold', 'Model'], var_name='metric', value_name='score')
        summary = ordered.groupby(['Model', 'metric'])['score'].agg(
            mean='mean', std='std', minimum='min', maximum='max', folds='size').reset_index()
        summaries.append(summary.assign(task=kind))
    return pd.concat(summaries, ignore_index=True)[['task', 'Model', 'metric', 'folds', 'mean', 'std', 'minimum', 'maximum']]


def analyze():
    history = read_history()
    coverage = build_coverage(history)
    scores = {kind: read_scores(kind) for kind in METRICS}
    summary = summarize_scores(scores)
    receipt = {
        'observations': len(history), 'commodities': history['commodity_id'].nunique(),
        'states': history['census_state_id'].nunique(), 'series': len(coverage),
        'first_date': str(history['date'].min().date()), 'last_date': str(history['date'].max().date()),
        'calendar_coverage_low_pct': float(coverage['observed_days_pct'].min()),
        'calendar_coverage_high_pct': float(coverage['observed_days_pct'].max()),
        'folds': int(scores['regression']['Fold'].nunique()),
        'historical_prices_sha256': sha256((DATA / 'historical_prices.csv').read_bytes()).hexdigest(),
    }
    return history, coverage, scores, summary, receipt


def write_tables(coverage, summary, receipt):
    coverage.to_csv(RESULTS / 'series_coverage.csv', index=False, float_format='%.6f')
    summary.to_csv(RESULTS / 'fold_summary.csv', index=False, float_format='%.8f')
    (RESULTS / 'data_audit.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')


def start_figure(title, subheading, note, height=6.6):
    figure = plt.figure(figsize=(12, height), facecolor='white')
    figure.text(.073, .941, title, fontsize=21, fontweight='bold', va='top')
    figure.text(.073, .871, subheading, fontsize=10.5, color=SLATE, va='top')
    figure.add_artist(Line2D([.073, .94], [.109, .109], linewidth=.8, color=GRID,
                             transform=figure.transFigure))
    figure.text(.073, .065, note, fontsize=8.4, color=SLATE, va='center')
    return figure


def save_figure(figure, stem):
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / f'{stem}.png', dpi=260)
    figure.savefig(FIGURES / f'{stem}.svg', metadata={'Date': None})
    plt.close(figure)


def coverage_figure(history, coverage):
    fig = start_figure('Price coverage varies across crops and states',
                       'Historical panel · 42,132 observations across 17 commodity–state series',
                       'Calendar coverage uses each series’ own first and last observed dates. Monthly medians use available wheat records only.')
    left = fig.add_axes([.16, .245, .315, .49])
    right = fig.add_axes([.575, .245, .355, .49])
    labels = ['Wheat', 'Rice', 'Maize', 'Jowar', 'Bajra']
    matrix = coverage.pivot(index='state_name', columns='commodity_name', values='observed_days_pct').reindex(columns=labels)
    palette = matplotlib.colormaps['GnBu'].copy()
    palette.set_bad('#eeeeee')
    left.imshow(matrix.to_numpy(dtype=float), cmap=palette, vmin=50, vmax=100, aspect='auto')
    left.set_title('Observed dates within each series span', loc='left', fontsize=12, fontweight='bold', pad=10)
    left.set_xticks(np.arange(len(labels)), labels)
    left.set_yticks(np.arange(len(matrix.index)), matrix.index)
    left.tick_params(length=0, pad=6)
    for y, (_, row) in enumerate(matrix.iterrows()):
        for x, number in enumerate(row):
            value = f'{number:.0f}%' if pd.notna(number) else '—'
            left.text(x, y, value, ha='center', va='center',
                      color='white' if pd.notna(number) and number >= 83 else NAVY, fontsize=9)

    colors = ['#087b70', '#42628f', '#a94231', '#786099', '#a36c07']
    wheat = history.loc[history['commodity_name'].eq('Wheat')].set_index('date')
    for (state, prices), color in zip(wheat.groupby('state_name'), colors, strict=True):
        monthly = prices['modal_price'].resample('MS').median()
        right.plot(monthly, label=state, color=color, linewidth=1.5)
    right.set_title('Monthly median wheat price', loc='left', fontsize=12, fontweight='bold', pad=10)
    right.set_ylabel('Modal price (source units)')
    right.grid(axis='y', color=GRID, linewidth=.75)
    right.tick_params(length=0, pad=6)
    right.xaxis.set_major_locator(mdates.YearLocator(2))
    right.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    right.legend(loc='upper left', bbox_to_anchor=(-.07, -.145), ncol=3, frameon=False,
                 columnspacing=.8, handlelength=1.2, fontsize=8.4)
    save_figure(fig, '01_data_coverage')


def metrics_figure(scores):
    fig = start_figure('Performance varies across the seven saved folds',
                       'Modal-price regression and spike classification · Metrics reproduced from the supplied result tables',
                       'Unweighted means are in results/fold_summary.csv. PR AUC uses the metric name supplied in the original results.', height=7.2)
    axes = fig.subplots(2, 2, gridspec_kw={'left': .088, 'right': .925, 'top': .75, 'bottom': .215,
                                           'wspace': .28, 'hspace': .55})
    fields = [('regression', 'RMSE', 'RMSE · source units'), ('regression', 'R2', 'R²'),
              ('classification', 'F1', 'F1 · spike classification'),
              ('classification', 'PR_AUC', 'PR AUC · spike classification')]
    for ax, (kind, field, label) in zip(axes.flat, fields, strict=True):
        for name in MODEL_NAMES:
            rows = scores[kind].loc[scores[kind]['Model'].eq(name)].sort_values('Fold')
            ax.plot(rows['Fold'], rows[field], marker='o', markersize=3.5, linewidth=1.6,
                    color=COLORS[name], label=name)
        ax.set_title(label, loc='left', fontsize=11.7, fontweight='bold', pad=10)
        ax.set_xticks(range(1, 8))
        ax.set_xlabel('Fold')
        ax.tick_params(length=0, pad=5)
        ax.grid(axis='y', color=GRID, linewidth=.75)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc='lower left', bbox_to_anchor=(.068, .122), frameon=False)
    save_figure(fig, '02_fold_performance')


def build_analysis():
    history, coverage, scores, summary, receipt = analyze()
    write_tables(coverage, summary, receipt)
    coverage_figure(history, coverage)
    metrics_figure(scores)
    return history, coverage, scores, summary, receipt


if __name__ == '__main__':
    *_, audit = build_analysis()
    print(json.dumps(audit, indent=2))
