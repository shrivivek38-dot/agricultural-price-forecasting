"""Interactive demo for Indian commodity modal prices and spike scores."""

import pandas as pd
import streamlit as st

from config import DATA, SPIKE_7D_THRESHOLD, SPIKE_30D_THRESHOLD
from forecasting import forecast, load_models

st.set_page_config(page_title='Agricultural Price Forecasting', layout='wide')
st.title('Agricultural Price Forecasting')
st.write('Explore historical modal prices and compare CatBoost, XGBoost, and LightGBM forecasts.')


@st.cache_data
def load_data():
    history = pd.read_csv(DATA / 'historical_prices.csv', parse_dates=['date'])
    states = pd.read_csv(DATA / 'states.csv').set_index('census_state_id')['state_name']
    crops = pd.read_csv(DATA / 'commodities.csv').set_index('commodity_id')['commodity_name']
    return history, states, crops


@st.cache_resource
def get_models():
    return load_models()


history, states, crops = load_data()
with st.sidebar:
    st.header('Forecast inputs')
    state_id = st.selectbox('State', history['census_state_id'].unique().tolist(), format_func=states.get)
    state_history = history.loc[history['census_state_id'].eq(state_id)]
    crop_id = st.selectbox('Commodity', state_history['commodity_id'].unique().tolist(), format_func=crops.get)
    series = state_history.loc[state_history['commodity_id'].eq(crop_id)].sort_values('date')
    latest = series['date'].iloc[-1]
    first_future = (latest + pd.Timedelta(days=1)).date()
    date = st.date_input('Forecast date', first_future, min_value=first_future,
                         max_value=(latest + pd.DateOffset(years=5)).date(), key=f'date_{state_id}_{crop_id}')
    horizon = (date - latest.date()).days
    st.caption(f'Latest record {latest:%d %b %Y} · Forecast horizon {horizon:,} days')
    run = st.button('Generate forecast', type='primary')

st.subheader(f'{crops[crop_id]} in {states[state_id]}')
st.caption(f'{len(series):,} observations · {series["date"].iloc[0]:%d %b %Y} to {latest:%d %b %Y}')
st.line_chart(series.set_index('date')['modal_price'], y_label='Modal price (source units)')
st.caption('The series contains gaps between observed dates. The chart connects the available observations.')

selection = (state_id, crop_id, date)
if run:
    try:
        with st.spinner('Running the fold-7 models…'):
            estimates = forecast(series, date, get_models())
            st.session_state['last_forecast'] = (selection, estimates)
    except (OSError, ValueError, RuntimeError) as error:
        st.error(f'Unable to generate the forecast. {error}')

last = st.session_state.get('last_forecast')
if last and last[0] == selection:
    estimates = last[1].copy()
    st.subheader(f'Model estimates for {date:%d %b %Y}')
    st.dataframe(estimates.style.format({'Predicted modal price': '{:,.2f}', 'Spike score': '{:.2%}'}),
                 hide_index=True, width='stretch')
    st.caption('Spike scores are experimental. The original training-label construction and calibration were unavailable. '
               'Multiday forecasts feed earlier predictions back into the inputs.')
    with st.expander('Indicative price thresholds'):
        levels = estimates[['Model', 'Predicted modal price']].copy()
        levels['7-day reference (+10%)'] = levels['Predicted modal price'] * (1 + SPIKE_7D_THRESHOLD)
        levels['30-day reference (+20%)'] = levels['Predicted modal price'] * (1 + SPIKE_30D_THRESHOLD)
        st.dataframe(levels.style.format(precision=2), hide_index=True, width='stretch')
        st.caption('These levels apply the specified percentages to the model estimate.')
    export = estimates.assign(State=states[state_id], Commodity=crops[crop_id],
                              Forecast_date=date.isoformat(), Horizon_days=horizon)
    st.download_button('Download forecast CSV', export.to_csv(index=False), 'commodity_forecast.csv', 'text/csv')
