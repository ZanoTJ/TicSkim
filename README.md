# TicSkim: Does Reddit Sentiment Improve Next-Day Stock Price Prediction?

TicSkim is a small research project that tests whether **public sentiment from Reddit** adds predictive signal for a stock's **next-day closing price** beyond historical price and volume data. It combines a pretrained transformer sentiment model (RoBERTa) with a bidirectional LSTM (BiLSTM) forecaster, and compares two otherwise identical models: one trained **with** a daily sentiment feature and one trained **without** it.

> **Current finding (TSLA, data through 2026-12-08):** under the same train/test split, the model **with** sentiment reached a test RMSE of **$7.93**, and the model **without** sentiment reached **$7.55**. In this experiment, adding the sentiment feature did **not** reduce prediction error. See [Results](#results) and [Limitations](#limitations-and-threats-to-validity) before drawing conclusions. These are single runs, the two models were trained for different numbers of rounds, and no naive baseline has been computed yet.

---

## Contents

- [Research question](#research-question)
- [Repository structure](#repository-structure)
- [Data](#data)
- [Method](#method)
- [Experimental setup](#experimental-setup)
- [Results](#results)
- [Limitations and threats to validity](#limitations-and-threats-to-validity)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Roadmap](#roadmap)
- [Disclaimer](#disclaimer)

---

## Research question

**RQ:** Given the previous five trading days of open, high, low, and volume, does adding a daily Reddit sentiment score lower the error of a neural network that predicts the next day's closing price?

**Hypothesis:** If online investor communities carry information that the market hasn't yet priced in, then a model with a sentiment feature should have lower out-of-sample error than the same model without it.

**Case study:** Tesla (TSLA), one of the most widely discussed stocks on retail-investing forums.

---

## Repository structure

| Path | Description |
| --- | --- |
| `Ticker_Stock_Predictor.ipynb` | **Sentiment model.** Full pipeline: price data, Reddit collection, RoBERTa sentiment scoring, daily aggregation, merge, BiLSTM training and evaluation. Inputs: Open, High, Low, Volume, **sentiment**. |
| `Regular_Stock_Predictor.ipynb` | **Baseline (no sentiment).** Same price preprocessing, windowing, split and BiLSTM architecture. Inputs: Open, High, Low, Volume. |
| `test/Ticker_Stock_Predictor.html` | Rendered output of the sentiment run on TSLA (2026-12-08). |
| `test/Regular_Stock_Predictor.html` | Rendered output of the no-sentiment run on TSLA (2026-12-08). |
| `historical.py` | Collects ticker-matching Reddit posts from 17 investing subreddits with PRAW and writes `<TICKER>_reddit_data.csv`. |
| `createDF.py` | Reusable module that builds the merged price + sentiment table and caches it (`<TICKER>_df.pkl`), refreshing cached data only when its latest record is more than five days old. |
| `spot.py` | Watchlist of tickers used for experiments. |
| `train.py` | Entry point that runs `createDF.run()`. |
| `AAPL_reddit_data.csv`, `AAPL_df.csv`, `AAPL_df.pkl` | Cached example data for Apple (AAPL): raw Reddit posts and the merged daily table. |

---

## Data

### Market data

Daily OHLCV prices come from Yahoo Finance via `yfinance` (`period="max"`, split-adjusted). The pipeline requires at least 100 trading days.

| Ticker | Trading days | Date range | Close price range |
| --- | --- | --- | --- |
| TSLA | 4,137 | 2010-06-29 to 2026-12-08 | $1.05 to $489.88 |

### Reddit data

`historical.py` searches each of the following subreddits for the ticker, sorted by top score:

`wallstreetbets, finance, investing, stocks, StockMarket, SecurityAnalysis, options, daytrading, pennystocks, algotrading, dividends, stockpicks, ValueInvesting, robinhood, stocktwits, weedstocks, cryptocurrencies`

A post is kept if a whitespace-separated token of its title, after removing a leading `$` and punctuation, matches the ticker exactly. For each post it records the **title**, the **posting date (UTC)**, and the **score (upvotes)**.

| Ticker | Posts collected | Date range | Days with sentiment (after cleaning) |
| --- | --- | --- | --- |
| TSLA | 472 | 2012-10-04 to 2026-12-07 | 352 (at most 8.5% of trading days) |

---

## Method

```text
Reddit titles ──► RoBERTa sentiment ──► daily mean × log(upvotes) ──┐
                                                                     ├─► merge by date ──► z-score ──► 5-day windows ──► BiLSTM ──► next-day Close
Yahoo Finance OHLCV ─────────────────────────────────────────────────┘
```

### 1. Sentiment scoring

Each title is classified by [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest), which returns a label and a confidence score `c`. The label is mapped to a signed value:

| Label | Value |
| --- | --- |
| positive | `+c` |
| negative | `-c` |
| neutral | `c - 0.5` |

### 2. Daily aggregation

Posts with missing upvote counts are dropped. For each posting date, the sentiment values and upvote counts are averaged, and the daily feature is

```text
sentiment_d = mean_sentiment_d × log(mean_upvotes_d)
```

so days whose posts drew more attention get larger-magnitude sentiment, with diminishing returns.

### 3. Merge and preprocessing

Sentiment is left-joined onto trading days by calendar date. Trading days with no posts get `sentiment = 0`, and posts dated on non-trading days are dropped. Open, High, Low and Volume are converted to z-scores; `Close` (the target) and `sentiment` stay in their original units.

### 4. Windowing

A 5-day sliding window produces input–target pairs. The input is the features of days `d-4 … d`, and the target is the **Close of day `d+1`**. Closing prices are not model inputs.

### 5. Model

| Layer | Configuration |
| --- | --- |
| Bidirectional LSTM | 64 units per direction, ReLU, `return_sequences=True` |
| Bidirectional LSTM | 32 units per direction |
| Dense | 32, ReLU |
| Dense | 16, ReLU |
| Dense (output) | 1, linear (predicted Close in USD) |

The sentiment model has 79,681 parameters (5 input features). The baseline is identical except that it has 4 input features.

---

## Experimental setup

Both notebooks use the same settings unless noted.

| Setting | Value |
| --- | --- |
| Ticker | TSLA |
| Windows | 4,131 (window length 5) |
| Split | Random 75/25, `random_state=42` → 3,098 train / 1,033 test. The windows count is the same in both notebooks, so **both models are evaluated on the same test windows**. |
| Loss / optimizer | MSE / Adam (`lr = 5e-4`), batch size 32 |
| Early stopping | Monitors `val_loss`, `patience=5`, `min_delta=1e-3`, restores best checkpoint |
| Metric | RMSE in USD on the test windows |
| Training rounds | **Sentiment model: 1 round** (stopped at epoch 24). **Baseline: 5 consecutive rounds**, each resuming from the best checkpoint (23 + 14 + 7 + 8 + 6 = 58 epochs). |

---

## Results

### Test RMSE (TSLA, 1,033 test windows, run on 2026-12-08)

| Model | Inputs | Training | Test RMSE (USD) |
| --- | --- | --- | --- |
| Baseline (`Regular_Stock_Predictor`) | Open, High, Low, Volume | 5 rounds, 58 epochs | **7.55** |
| Sentiment (`Ticker_Stock_Predictor`) | Open, High, Low, Volume, sentiment | 1 round, 24 epochs | 7.93 |
| Persistence (predict tomorrow = today's close) | none | none | *not yet computed* |

In this run, the model with sentiment had about **5% higher** RMSE than the model without it. That difference is small compared with run-to-run variation, and the baseline got more training, so the experiment does **not** support the hypothesis that the sentiment feature lowers error. It also does not show that sentiment hurts.

> An earlier run (TSLA data through March 2025) produced a test RMSE of $7.16 for the sentiment model. The matching no-sentiment result from that run was not saved, so it is not reported here.

### Single-day example: forecast for 2026-12-08

Both notebooks predict the most recent trading day from the five days before it (2026-12-01 to 2026-12-07).

| Forecast | Predicted Close | Error vs. actual ($364.70) |
| --- | --- | --- |
| Persistence (Dec 7 close) | $368.12 | +$3.42 |
| Baseline | $387.06 | +$22.36 |
| Sentiment | $401.26 | +$36.56 |

TSLA fell about 10% on Dec 7 (from $410.65 to $368.12), and both models overshot the next day's close. Because the split is random, this window may also have been part of the training data, so this example is only illustrative.

---

## Limitations and threats to validity

These issues limit what the current numbers can show, and fixing them is the next step of the project.

1. **Random split of overlapping windows.** Neighboring windows share four of five days, so a random split lets the model interpolate between near-identical training samples instead of forecasting the future. A **chronological split** (train on the past, test on the future) is required for a forecasting claim.
2. **Test set also used for validation.** Early stopping and checkpoint selection use the test windows, which biases the reported RMSE downward.
3. **Unequal training.** The baseline trains for 5 rounds; the sentiment model trains for 1. A fair ablation needs an identical training procedure.
4. **No naive baseline.** Predicting raw prices lets a model get a low dollar RMSE just by tracking the current price. The persistence forecast is the standard reference point, and a model that doesn't beat it hasn't shown forecasting skill.
5. **Single runs.** Each configuration was trained once. Results should be averaged over several random seeds and compared with a significance test (e.g., Diebold–Mariano).
6. **Normalization leakage.** Z-score statistics are computed on the full dataset before splitting. They should be fit on training data only.
7. **Sparse sentiment.** Only about 8.5% of TSLA trading days have any posts. Filling the rest with `0` makes "no posts" look the same as "neutral posts."
8. **Sentiment construction.** The neutral mapping (`c − 0.5`) is mostly positive. `log(upvotes)` is zero at 1 upvote and negative below it. Searching by top score favors popular posts and is limited by Reddit's search API. Posts that mention several tickers are counted for each.
9. **Scale-dependent metric.** TSLA prices span $1 to $490, so dollar RMSE is dominated by recent, high-priced years. Return-based targets and scale-free metrics (MAPE, directional accuracy) would make results comparable over time and across tickers.

---

## Reproducing the experiments

### Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn yfinance praw transformers torch tensorflow
```

The notebooks were run in **Google Colab** (GPU runtime). The CSV upload option uses `google.colab.files`.

### API credentials

Create `config.py` in the project root (it is git-ignored):

```python
# Alpha Vantage API (used by historical.get_historic_data)
API_KEY = "your_alphavantage_api_key"

# Reddit API (used by historical.get_posts)
CLIENT_ID = "your_reddit_client_id"
CLIENT_SECRET = "your_reddit_client_secret"
```

### Steps

1. Create the checkpoint folder: `mkdir dnn`
2. **Baseline:** open `Regular_Stock_Predictor.ipynb`, run the *Search and Load stock file by Ticker* cell, enter `TSLA`, and run the remaining cells. Skip the CSV-upload cell unless you are loading your own file.
3. **Sentiment model:** open `Ticker_Stock_Predictor.ipynb`, upload `historical.py`, `spot.py` and `config.py` to the Colab session, load `TSLA` the same way, and run the remaining cells. `historical.launch()` writes `TSLA_reddit_data.csv`.
4. Compare the `Final score (RMSE)` printed by each notebook. Rendered outputs of the reference runs are in `test/`.

Reddit search results and Yahoo Finance data change over time, so rerunning on a later date will give slightly different data and numbers.

---

## Roadmap

- [ ] Chronological train / validation / test split with walk-forward evaluation
- [ ] Persistence and linear-regression baselines
- [ ] Identical training procedure for both models, repeated over at least 10 seeds
- [ ] Predict log-returns and direction; report RMSE, MAE, MAPE and directional accuracy
- [ ] Fit normalization on training data only
- [ ] Add a "has posts" indicator so missing sentiment isn't treated as neutral
- [ ] Assign posts to the next trading session instead of dropping weekend posts
- [ ] Compare the Twitter-domain RoBERTa with a finance-domain model (e.g., FinBERT)
- [ ] Extend the study to many tickers, from retail favorites to rarely discussed large caps

---

## Tech stack

Python · pandas · NumPy · scikit-learn · TensorFlow/Keras · Hugging Face Transformers · yfinance · PRAW · Matplotlib · Seaborn · Google Colab

## Disclaimer

This project is for **education and research only** and is **not investment advice**. Stock prices are hard to predict, and these models should not be used to make trading decisions.
