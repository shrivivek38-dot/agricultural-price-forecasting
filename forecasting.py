"""Load native estimators and run the supplied recursive inference method."""

from dataclasses import dataclass
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import catboost
import lightgbm
import numpy as np
import pandas as pd
import xgboost

from config import MODEL_FOLD, MODEL_NAMES, MODELS
from feature_engineering import KEY, LAGS, PRICES, forecast_row


@dataclass(frozen=True)
class Predictor:
    features: tuple[str, ...]
    evaluate: Callable[[pd.DataFrame], float]

    def __call__(self, features):
        return self.evaluate(features.loc[:, self.features])


def load_predictor(name, task, model_dir):
    classification = task == 'classification'
    stem = model_dir / task / f'{name}_fold_{MODEL_FOLD}'
    if name == 'CatBoost':
        model = catboost.CatBoostClassifier() if classification else catboost.CatBoostRegressor()
        content = gzip.decompress(stem.with_suffix('.cbm.gz').read_bytes())
        with TemporaryDirectory() as directory:
            native = Path(directory) / 'model.cbm'
            native.write_bytes(content)
            model.load_model(str(native))

        def evaluate(values):
            if classification:
                return float(model.predict_proba(values, thread_count=1)[0, 1])
            return float(model.predict(values, thread_count=1)[0])

        return Predictor(tuple(model.feature_names_), evaluate)
    if name == 'XGBoost':
        content = bytearray(gzip.decompress(stem.with_suffix('.ubj.gz').read_bytes()))
        model = xgboost.Booster(params={'nthread': 1}, model_file=content)

        def evaluate(values):
            return float(model.predict(xgboost.DMatrix(values, nthread=1))[0])

        return Predictor(tuple(model.feature_names), evaluate)

    content = gzip.decompress(stem.with_suffix('.txt.gz').read_bytes()).decode('utf-8')
    model = lightgbm.Booster(model_str=content)

    def evaluate(values):
        return float(model.predict(values, num_threads=1)[0])

    return Predictor(tuple(model.feature_name()), evaluate)


def load_models(model_dir=MODELS):
    return {task: {name: load_predictor(name, task, model_dir) for name in MODEL_NAMES}
            for task in ('regression', 'classification')}


def forecast(history, target_date, models):
    """Forecast the requested day, using a separate simulated history per model."""
    if history.empty:
        raise ValueError('Select a crop and state with recorded prices.')
    history = history[['date', *KEY, *PRICES]].copy()
    history['date'] = pd.to_datetime(history['date'], utc=True).dt.tz_localize(None)
    history = history.sort_values('date')
    if history[KEY].drop_duplicates().shape[0] != 1 or history['date'].duplicated().any():
        raise ValueError('Expected one commodity-state series with unique dates.')
    if len(history) < max(LAGS):
        raise ValueError(f'At least {max(LAGS)} prior observations are needed for the supplied models.')
    latest = history['date'].iloc[-1]
    target = pd.Timestamp(target_date).normalize()
    if not latest < target <= latest + pd.DateOffset(years=5):
        raise ValueError('Select a date after the latest available record, within five calendar years.')
    future_dates = pd.date_range(latest + pd.Timedelta(days=1), target, freq='D')
    simulated = {name: history.tail(max(LAGS)) for name in MODEL_NAMES}
    result = []
    for date in future_dates:
        for name in MODEL_NAMES:
            recent = simulated[name]
            row = forecast_row(recent, date)
            price = models['regression'][name](row)
            if not np.isfinite(price):
                raise ValueError(f'{name} returned a non-finite price on {date.date()}.')
            if date == target:
                score = models['classification'][name](row)
                if not np.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f'{name} returned an invalid class score.')
                result.append({'Model': name, 'Predicted modal price': price,
                               'Spike score': score})
            else:
                new = {'date': date, **recent.iloc[-1][KEY].to_dict(), **dict.fromkeys(PRICES, price)}
                simulated[name] = pd.concat([recent.iloc[1:], pd.DataFrame([new])], ignore_index=True)
    return pd.DataFrame(result)
