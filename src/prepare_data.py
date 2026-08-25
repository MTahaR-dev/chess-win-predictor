import numpy as np
import pandas as pd

RAW = "data/raw/games_raw.csv"
OUT = "data/processed/chess_clean.csv"

df = pd.read_csv(RAW)
print(f"raw games: {len(df):,}")

LEAKY = ["turns", "victory_status", "moves", "last_move_at", "created_at", "id",
         "white_id", "black_id"]
df = df.drop(columns=LEAKY)

print("winner counts:\n", df["winner"].value_counts())
df = df[df["winner"].isin(["white", "black"])].copy()
df["y"] = (df["winner"] == "white").astype(int)   # 1 = white won, 0 = black won

df["rating_diff"] = df["white_rating"] - df["black_rating"]
df["avg_rating"]  = (df["white_rating"] + df["black_rating"]) / 2
df["rating_absdiff"] = df["rating_diff"].abs()
df["is_rated"] = df["rated"].astype(str).str.upper().eq("TRUE").astype(int)

tc = df["increment_code"].astype(str).str.split("+", expand=True)

df["base_minutes"] = pd.to_numeric(tc[0], errors="coerce").fillna(0)
df["increment_sec"] = pd.to_numeric(tc[1], errors="coerce").fillna(0)

df["est_time_sec"] = df["base_minutes"] * 60 + df["increment_sec"] * 40

def speed(t):
    if t < 179:  return "bullet"
    if t < 479:  return "blitz"
    if t < 1499: return "rapid"
    return "classical"
df["speed"] = df["est_time_sec"].apply(speed)

name = df["opening_name"].astype(str).str.lower()
df["is_gambit"]   = name.str.contains("gambit").astype(int)
df["is_defense"]  = name.str.contains("defense|defence").astype(int)
df["is_declined"] = name.str.contains("declined").astype(int)
df["is_accepted"] = name.str.contains("accepted").astype(int)
df["eco_letter"]  = df["opening_eco"].astype(str).str[0]   # A-E: broad opening family

KEEP = ["y", "white_rating", "black_rating", "rating_diff", "avg_rating", "rating_absdiff",
        "is_rated", "base_minutes", "increment_sec", "est_time_sec", "speed",
        "opening_eco", "eco_letter", "opening_ply", "is_gambit", "is_defense",
        "is_declined", "is_accepted", "opening_name"]
clean = df[KEEP].dropna()
clean.to_csv(OUT, index=False)
print(f"\nclean games: {len(clean):,}  ->  {OUT}")
print(f"white win rate: {clean['y'].mean():.3f}   (this is your baseline to beat)")
