"""Use the trained model on a game you make up."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Train the model (same 6 steps as simple.py)
df = pd.read_csv("data/processed/chess_clean.csv")
features = ["rating_diff", "avg_rating", "is_gambit", "base_minutes"]
X_train, _, y_train, _ = train_test_split(df[features], df["y"],
                                          test_size=0.2, random_state=42)
scaler = StandardScaler()
model = LogisticRegression(C=1.0).fit(scaler.fit_transform(X_train), y_train)

# --- change these numbers and run the file again ---
white_rating  = 1600
black_rating  = 1450
minutes       = 10
gambit        = 0        # 1 if White plays a gambit
# ---------------------------------------------------

game = pd.DataFrame([[white_rating - black_rating,
                      (white_rating + black_rating) / 2,
                      gambit, minutes]], columns=features)

p = model.predict_proba(scaler.transform(game))[0, 1]
print(f"White {white_rating} vs Black {black_rating}")
print(f"P(White wins) = {p:.1%}")
print("Prediction:", "White" if p >= 0.5 else "Black")
