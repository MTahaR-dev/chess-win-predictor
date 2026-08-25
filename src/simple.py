
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Load the cleaned games
df = pd.read_csv("data/processed/chess_clean.csv")

# 2. Pick features (X) and target (y). y = 1 means White won.
X = df[["rating_diff", "avg_rating", "is_gambit", "base_minutes"]]
y = df["y"]

# 3. Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 4. Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Train logistic regression. C is the inverse of lambda.
model = LogisticRegression(C=1.0)
model.fit(X_train, y_train)

# 6. Evaluate
print("baseline (always guess White):", round(max(y.mean(), 1-y.mean()), 4))
print("train accuracy:", round(model.score(X_train, y_train), 4))
print("test accuracy: ", round(model.score(X_test, y_test), 4))
print("\nlearned weights:", dict(zip(X.columns, model.coef_[0].round(3))))
