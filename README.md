# 🇳🇵 NEPSE Stock Forecasting

A deep learning system that learns from Nepal Stock Exchange (NEPSE) hourly price data and forecasts stock prices up to **14 trading days** ahead — with confidence intervals so you know how certain the model is.

Built with PyTorch LSTM networks, trained on 390+ companies, and wrapped in an interactive Streamlit dashboard.

---

## What it does

You point it at your NEPSE hourly CSV data, it trains a stacked LSTM model per company, and gives you back:

- **Price forecasts** for the next 14 trading days (56 hourly steps)
- **Confidence bands** that widen the further out you forecast
- **Evaluation metrics** (RMSE, MAE, MAPE, R²) comparing train vs test accuracy
- **An interactive web dashboard** to explore charts, indicators, and forecasts visually

---

## Project layout

```
├── data/company-wise-hourly/   ← your NEPSE hourly CSVs go here
├── src/
│   ├── data_loader.py          ← reads & cleans the CSVs
│   ├── indicators.py           ← computes RSI, MACD, Bollinger Bands, etc.
│   ├── preprocessing.py        ← splits data & scales features
│   ├── model.py                ← the PyTorch LSTM network
│   ├── train.py                ← trains the model, saves checkpoints
│   ├── predict.py              ← generates future price forecasts
│   └── utils.py                ← logging, metrics, helpers
├── app/streamlit_app.py        ← the web dashboard
├── models/                     ← saved models (.pt) and scalers (.pkl)
├── outputs/                    ← forecast CSVs and evaluation results
├── config.yaml                 ← all tunable settings in one place
└── main.py                     ← CLI entry point
```

---

## Getting started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

You need Python 3.9–3.13. A GPU speeds things up but everything runs on CPU too.

### 2. Train the models

```bash
# Train every company in your data folder
python main.py --all --epochs 25

# Train just one company
python main.py --symbol ADBL --epochs 25

# Train a handful of specific companies
python train_all.py --symbols ADBL,NABIL,NTC --epochs 25
```

Trained models land in `models/` and forecast CSVs go to `outputs/`.

### 3. Open the dashboard

```bash
streamlit run app/streamlit_app.py
```

Then open [http://localhost:8501](http://localhost:8501).

---

## Understanding the forecast

The model forecasts **56 hourly steps**, which maps to 14 NEPSE trading days:

| | |
|---|---|
| Trading days | Sunday – Thursday |
| Trading hours | 11:00 AM – 3:00 PM |
| Hours per day | 4 |
| **14 days total** | **14 × 4 = 56 steps** |

The confidence bands (lower/upper bound) grow wider over time — that's intentional. Short-term forecasts are tighter; longer-term ones are more uncertain.

You can change the horizon at runtime:

```bash
python main.py --symbol ADBL --horizon 56   # 14 days (default)
python main.py --symbol ADBL --horizon 20   # 5 days
```

---

## How the model works

Each company gets its own model trained on its own historical data. Here's the pipeline:

1. **Load** — hourly OHLCV bars are read and cleaned (zero-volume bars dropped, timestamps sorted)
2. **Feature engineering** — 17 features computed: OHLCV + SMA, EMA, RSI, MACD, Bollinger Bands, Stochastic, ATR, OBV
3. **Split** — data is split chronologically: 70% train / 15% validation / 15% test (no data leakage)
4. **Scale** — MinMax scaling per feature
5. **Train** — a 2-layer stacked LSTM with Huber loss, Adam optimizer, early stopping, and learning rate decay
6. **Evaluate** — metrics computed on both train and test sets so you can spot overfitting
7. **Forecast** — autoregressive rollout: each predicted step feeds back in as input for the next

---

## Evaluation metrics

After training you'll see a table like this:

```
============================================================
 MODEL EVALUATION METRICS — ADBL
============================================================
  METRIC              TRAIN              TEST
------------------------------------------------------------
  RMSE               12.3456            18.7890
  MAE                 9.1234            14.5678
  MAPE                0.8901             1.2345
  R2                  0.9712             0.9234
============================================================
```

- **RMSE** — error in NPR, penalises large misses more
- **MAE** — average absolute error in NPR
- **MAPE** — error as a percentage of actual price
- **R²** — how much of the price variance the model explains (1.0 = perfect)

If train metrics are much better than test, the model is overfitting — try reducing `epochs` or increasing `dropout` in `config.yaml`.

---

## Tuning via `config.yaml`

All the key knobs are in one file:

```yaml
preprocessing:
  lookback_window: 40     # how many past hours the model sees
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15

model:
  hidden_dim: 64          # LSTM hidden size — increase for more capacity
  num_layers: 2           # stacked LSTM depth
  dropout: 0.2            # regularization

training:
  epochs: 40
  batch_size: 64
  learning_rate: 0.001
  patience: 8             # early stopping patience

forecast:
  default_horizon: 56     # 14 trading days
  confidence_level: 0.95
```

---

## Dashboard features

The Streamlit app gives you:

- **Price chart** — candlesticks with volume, SMA/EMA overlays, Bollinger Bands, VWAP
- **Technical indicators** — RSI, MACD, Stochastic, ATR, OBV in dedicated subplots
- **Forecast view** — 14-day price projection with confidence bands, downloadable as CSV
- **Model performance** — train/val loss curves, metric cards, residual plots
- **Multi-company comparison** — normalized return index and correlation matrix across companies

---

## License

Open-source, intended for research and education. Not financial advice.
# lstm
