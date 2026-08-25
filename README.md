# Chess Opening Advisor

Predicting the winner of a chess game from the rating gap, time control, and opening,
using logistic regression on **19,108 decisive Lichess games**.

## Result

| | Accuracy |
|---|---|
| Always guess White (baseline) | 52.3% |
| Logistic regression | **64.7%** |

## Run it

```bash
pip install -r requirements.txt
python3 src/prepare_data.py   # cleans the raw data (already done)
python3 src/simple.py         # trains and evaluates the model
```

## The model

```python
X = df[["rating_diff", "avg_rating", "is_gambit", "base_minutes"]]
y = df["y"]                                   # 1 = White won

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

model = LogisticRegression(C=1.0)
model.fit(X_train, y_train)
model.score(X_test, y_test)
```

Learned weights (on scaled features):

| Feature | Weight |
|---|---|
| `rating_diff` | 0.952 |
| `is_gambit` | 0.044 |
| `base_minutes` | 0.002 |
| `avg_rating` | −0.019 |

The rating gap does almost all the work. Everything else is close to noise — which is
itself the finding: **at club level, who you are matters far more than which opening you play.**

## Data leakage — the part that matters

The raw dataset includes `victory_status` ("mate", "resign", "outoftime"), `turns`, and
`moves`. Training on those gives over 90% accuracy and a completely useless model, because
none of them are knowable until the game is already over. They are dropped in
`prepare_data.py`. That is why the honest number here is 65% and not 95%.

## Files

```
src/prepare_data.py   cleaning, leakage removal, feature engineering
src/simple.py         the model
data/                 raw and cleaned games
```

## Data source

[Chess Game Dataset (Lichess)](https://www.kaggle.com/datasets/datasnaek/chess) — 20,058
rated games from the [Lichess open database](https://database.lichess.org/).
