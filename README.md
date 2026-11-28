# 🚗 Traffic Volume Prediction Using Machine Learning

Predicts hourly traffic volume on westbound I-94 (Minneapolis-St Paul) from time, weather and holiday features, and serves the best model through a Streamlit web app.

**Live app:** 
Local URL: http://localhost:8501
Network URL: http://192.168.50.186:8501

## Problem
Traffic changes with hour, weekday, weather and holidays. Accurate short-term prediction helps signal timing, congestion alerts and route planning. This is a supervised regression task: target = `traffic_volume`.

## Dataset
UCI Metro Interstate Traffic Volume (Hogue, 2019), DOI 10.24432/C5X60B. About 48k hourly records, 2012-2018.

## Approach
1. Cleaning: duplicate timestamps, 0 K temperature errors, extreme rain outlier removed
2. Features: hour, day of week, month, weekend, holiday, temperature (C), rain, snow, clouds, weather type
3. Chronological 80/20 split (no shuffling)
4. Models: Linear Regression, Random Forest, Hist Gradient Boosting
5. Metrics: MAE, RMSE, R2

## Results
| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Linear Regression | 1350.4 | 1690.8 | 0.27 |
| Random Forest | 325.1 | 501.7 | 0.93 |
| Hist Gradient Boosting | 310.5 | 480.2 | 0.94 |

![Actual vs predicted](images/actual_vs_pred.png)
![Feature importance](images/feature_importance.png)

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure
`app.py` (web app), `model.pkl` (trained pipeline), `notebooks/` (full workflow), `data/` (dataset), `images/` (plots)

## Authors
- Subhra Chinmay, SIC 24BCSG07
- Soumya Ranjan Bhuyan, SIC 24BCSJ25

## References
Hogue, J. (2019). Metro Interstate Traffic Volume. UCI Machine Learning Repository.
