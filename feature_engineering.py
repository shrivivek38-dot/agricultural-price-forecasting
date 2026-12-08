"""Reconstruct the historical features used by the supplied fold-7 models."""

import numpy as np
import pandas as pd

KEY = ['commodity_id', 'census_state_id']
PRICES = ['min_price', 'max_price', 'modal_price']
LAGS = (1, 7, 30, 90, 180, 365)
WINDOWS = (7, 30, 90)


def create_features(history):
    """Build features within each commodity-state series in observation order."""
    data = history.copy()
    data['date'] = pd.to_datetime(data['date'], utc=True).dt.tz_localize(None)
    data = data.sort_values(KEY + ['date']).reset_index(drop=True)
    group = data.groupby(KEY, sort=False)
    dates = data['date'].dt

    data['year'] = dates.year
    data['month'] = dates.month
    data['quarter'] = dates.quarter
    data['day_of_week'] = dates.dayofweek
    data['day_of_year'] = dates.dayofyear
    data['week_of_year'] = dates.isocalendar().week.astype(int)
    data['is_weekend'] = (data['day_of_week'] >= 5).astype(int)
    month_phase = 2 * np.pi * data['month'] / 12
    day_phase = 2 * np.pi * data['day_of_year'] / 365.25
    data['month_sin'], data['month_cos'] = np.sin(month_phase), np.cos(month_phase)
    data['day_sin'], data['day_cos'] = np.sin(day_phase), np.cos(day_phase)
    data['days_since_previous'] = group['date'].diff().dt.days

    for lag in LAGS:
        data[f'lag_{lag}'] = group['modal_price'].shift(lag)
    for window in WINDOWS:
        for statistic in ('mean', 'std', 'min', 'max'):
            data[f'rolling_{statistic}_{window}'] = group['modal_price'].transform(
                lambda series: series.shift(1).rolling(window, min_periods=3).agg(statistic)
            )
    data['momentum_7'] = (data['lag_1'] / data['lag_7'] - 1) * 100
    data['momentum_30'] = (data['lag_1'] / data['lag_30'] - 1) * 100
    data['momentum_acceleration'] = data['momentum_7'] - data['momentum_30']
    data['relative_volatility'] = data['rolling_std_30'] / data['rolling_mean_30'].replace(0, np.nan)
    data['price_spread'] = group['max_price'].shift(1) - group['min_price'].shift(1)
    data['price_range_pct'] = (data['price_spread'] / data['lag_1'].replace(0, np.nan)) * 100
    return data


def forecast_row(history, date):
    """Create a future feature row using only observed or earlier simulated values."""
    latest = history.iloc[-1]
    future = {column: latest[column] for column in KEY}
    future['date'] = date
    future.update(dict.fromkeys(PRICES, np.nan))
    # The longest lookup is 365 observations; older rows cannot affect this row.
    recent = history.tail(max(LAGS))
    values = create_features(pd.concat([recent, pd.DataFrame([future])], ignore_index=True)).tail(1).copy()
    for column in PRICES:
        values[column] = latest[column]
    return values.replace([np.inf, -np.inf], np.nan)
