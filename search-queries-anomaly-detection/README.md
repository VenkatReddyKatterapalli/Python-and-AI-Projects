# Search Queries Anomaly Detection

An unsupervised machine learning project that identifies unusual search-engine performance patterns with Isolation Forest, Pandas, and interactive Plotly charts.

## Overview

The project explores clicks, impressions, CTR, and average search position to identify queries that merit further investigation. It includes data cleaning, keyword frequency analysis, exploratory visualizations, feature selection, model training, anomaly scoring, and CSV exports.

## Results

| Metric | Value |
|---|---:|
| Queries analyzed | 1,000 |
| Normal observations | 990 |
| Anomalous observations | 10 |
| Contamination setting | 1% |
| Isolation trees | 100 |
| Random seed | 42 |

The query with the lowest decision score was `python projects with source code` (73,380 impressions, 2.83% CTR). These are model flags, not confirmed errors or a measured accuracy rate.

## Project files

- [Queries.ipynb](Queries.ipynb) — guided notebook with Python, Markdown explanations, and saved charts.
- [Queries.csv](Queries.csv) — original search-query data.
- [Search_Query_Analysis.csv](Search_Query_Analysis.csv) — processed data and predictions.
- [Detected_Anomalies.csv](Detected_Anomalies.csv) — flagged queries sorted by decision score.
- [requirements.txt](requirements.txt) — Python dependencies.

## Run locally

Install dependencies from the project directory:

```bash
python -m pip install -r requirements.txt
jupyter notebook Queries.ipynb
```

Select the Python kernel and run cells in order. Plotly charts become interactive in Jupyter.

## Limitations

No labeled ground truth is available. Contamination is an assumed fraction, not a validation metric. Search performance must be interpreted in context, and the data does not include time-series information.

## References

Guided implementation and dataset source: [Aman Kharwal — Search Queries Anomaly Detection Using Python](https://amanxai.com/2023/11/20/search-queries-anomaly-detection-using-python/).

**Implemented by:** Venkat Reddy
