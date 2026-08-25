# Chess Win Predictor

Given two players' ratings, the time control, and whether White plays a gambit,
this predicts **the probability that White wins** — before the game is played.

Trained on **19,108 real Lichess games** using logistic regression.

## What it does

Input four numbers about a game:

| Input | Example |
|---|---|
| `rating_diff` | White's rating minus Black's rating (e.g. +150) |
| `avg_rating` | how strong the two players are on average (e.g. 1500) |
| `is_gambit` | 1 if the opening is a gambit, 0 if not |
| `base_minutes` | minutes on the clock (e.g. 10) |

Output: one number between 0 and 1 — the chance White wins.

```
White 1600 vs Black 1450
P(White wins) = 65.5%
Prediction: White
```

## How it does it

Logistic regression. The model learned one weight per input, plus a bias:

| Input | Learned weight |
|---|---|
| `rating_diff` | **0.9521** |
| `is_gambit` | 0.0441 |
| `base_minutes` | 0.0021 |
| `avg_rating` | −0.0192 |
| bias | 0.1130 |

To make a prediction it multiplies each input by its weight, adds them up, and
squashes the result into a probability with the sigmoid function:

```
z = 0.9521·rating_diff + 0.0441·is_gambit + 0.0021·base_minutes − 0.0192·avg_rating + 0.1130
P(White wins) = 1 / (1 + e^(−z))
```

(The inputs are scaled to a similar range first, which is why the weights can be
compared directly.)

**The weights tell the story.** `rating_diff` is 20× larger than everything else
combined. The model is really saying: *the better player usually wins, and almost
nothing else you can see before the game matters.*

Predictions at 1500 average rating, 10 minutes, no gambit:

| White's rating advantage | P(White wins) |
|---|---|
| −300 | 25.4% |
| −150 | 37.7% |
| 0 | 51.8% |
| +150 | 65.6% |
| +300 | 77.2% |

At equal ratings the model still gives White 51.8% — it picked up White's
first-move advantage on its own, from nothing but game results.

## How good is it

| | Accuracy |
|---|---|
| Always guess White | 52.3% |
| **This model** | **64.7%** |

Measured on 3,822 games the model never saw during training.

## Why not higher?

Because the raw dataset contains three columns that give away the answer:
`victory_status` (which literally says "mate" or "resign"), `turns`, and `moves`.
Training on those reaches over 90% accuracy — and is completely useless, since
none of them exist until the game is already over.

They are removed in `prepare_data.py`. 64.7% is the honest number for predicting
a game you haven't watched yet.

## Run it

```bash
pip install -r requirements.txt
python src/simple.py     # train and see the accuracy
python src/predict.py    # predict one game (edit the numbers at the top)
```

## Files

```
src/prepare_data.py   turns the raw download into clean numbers
src/simple.py         trains the model and reports accuracy
src/predict.py        predicts a single game you choose
data/                 raw and cleaned games
```

## Data

[Chess Game Dataset (Lichess)](https://www.kaggle.com/datasets/datasnaek/chess) —
20,058 rated games from [lichess.org](https://database.lichess.org/).
Draws (4.7%) were removed so the answer is a simple yes/no: did White win?
