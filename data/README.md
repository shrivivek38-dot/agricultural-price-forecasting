# Data dictionary

The source is the supplied course-project historical price snapshot. The uploaded `cleaned_data_2.csv` and `historical_prices.csv` are byte-identical. This repository keeps the latter unchanged and reduces the separate state lookup to the five states present in the data. Commodity IDs and labels come from the supplied `commodities.csv`.

| Field | Meaning |
| --- | --- |
| `date` | Observed date in ISO year-month-day format |
| `commodity_id` | Commodity key mapped to Wheat, Rice, Maize, Jowar or Bajra |
| `census_state_id` | State key mapped to Uttar Pradesh, Madhya Pradesh, Gujarat, Maharashtra or Karnataka |
| `min_price`, `max_price` | Recorded lower and upper price fields, in the source scale |
| `modal_price` | Recorded modal price field and regression quantity of interest |

Each row represents one date, commodity and state. The supplied export lacks a documented provider, price denomination, market IDs and aggregation procedure. A missing calendar date has no observation in this snapshot. It could reflect reporting coverage or non-trading dates. No missing timestamps or values were filled in this release. The audit checks unique keys, valid IDs, complete fields, finite positive prices, and `min_price ≤ modal_price ≤ max_price`.

`results/series_coverage.csv` reports coverage between the first and last observed dates of each series, inclusive. `max_gap_days` is the largest difference between consecutive recorded dates within the series. It excludes days before the series starts or after it ends. `results/data_audit.json` records snapshot counts and the CSV checksum.
