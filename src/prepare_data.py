"""
Step 0 - Data preparation.
Turns the raw Lichess export into a clean, LEAK-FREE table ready for modelling.

Read the LEAKAGE notes carefully - that reasoning is the most valuable part of this file.
"""
import numpy as np
import pandas as pd

RAW = "data/raw/games_raw.csv"
OUT = "data/processed/chess_clean.csv"

df = pd.read_csv(RAW)
print(f"raw games: {len(df):,}")

# ---------------------------------------------------------------
# 1. DROP LEAKING COLUMNS
# ---------------------------------------------------------------
# A feature is "leaking" if it could only be known AFTER the game ended.
# Training on it gives fake high accuracy that collapses in the real world.
#   turns           -> number of moves played. Unknown at prediction time.
#   victory_status  -> mate/resign/outoftime. This IS the ending.
#   moves           -> the whole game. Total leak.
#   last_move_at    -> when it ended.
# We are predicting from the position of a player ~10 moves in:
# ratings, time control, and which opening is on the board are all legitimately known.
LEAKY = ["turns", "victory_status", "moves", "last_move_at", "created_at", "id",
         "white_id", "black_id"]
df = df.drop(columns=LEAKY)

# ---------------------------------------------------------------
# 2. TARGET
# ---------------------------------------------------------------
# Logistic regression is binary, so we drop draws for the baseline model.
# (Draws are only ~4.7% here. Multiclass comes later, in Course 2.)
print("winner counts:\n", df["winner"].value_counts())
df = df[df["winner"].isin(["white", "black"])].copy()
df["y"] = (df["winner"] == "white").astype(int)   # 1 = white won, 0 = black won

# ---------------------------------------------------------------
# 3. FEATURE ENGINEERING - this is where chess knowledge beats math
# ---------------------------------------------------------------
df["rating_diff"] = df["white_rating"] - df["black_rating"]
df["avg_rating"]  = (df["white_rating"] + df["black_rating"]) / 2
df["rating_absdiff"] = df["rating_diff"].abs()
df["is_rated"] = df["rated"].astype(str).str.upper().eq("TRUE").astype(int)

# increment_code looks like "15+2" = 15 base minutes + 2 seconds per move
tc = df["increment_code"].astype(str).str.split("+", expand=True)
df["base_minutes"] = pd.to_numeric(tc[0], errors="coerce").fillna(0)
df["increment_sec"] = pd.to_numeric(tc[1], errors="coerce").fillna(0)
# Standard chess estimate of total thinking time (assumes a ~40 move game)
df["est_time_sec"] = df["base_minutes"] * 60 + df["increment_sec"] * 40

# Speed category: blitz games punish deep preparation and reward tactics.
def speed(t):
    if t < 179:  return "bullet"
    if t < 479:  return "blitz"
    if t < 1499: return "rapid"
    return "classical"
df["speed"] = df["est_time_sec"].apply(speed)

# Chess-domain opening flags. A gambit sacrifices material for initiative -
# it should behave differently from a solid defense, especially at low ratings.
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
