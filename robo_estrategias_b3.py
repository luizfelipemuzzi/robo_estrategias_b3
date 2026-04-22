# =============================================================
# 🤖 Robô B3 — VERSÃO 4.1 (CARTEIRA + IA)
# =============================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

TICKERS = ["PETR4", "VALE3", "ITUB4", "BBAS3", "WEGE3"]

# ─────────────────────────────
# 📡 DADOS
# ─────────────────────────────

def fetch_data(ticker):
    df = yf.download(f"{ticker}.SA", period="1y", progress=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    return df

# ─────────────────────────────
# 📊 INDICADORES
# ─────────────────────────────

def add_indicators(df):
    close = df["Close"]

    df["MA50"] = close.rolling(50).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    df["ATR"] = (df["High"] - df["Low"]).rolling(14).mean()

    return df

# ─────────────────────────────
# 🧠 SCORE TÉCNICO
# ─────────────────────────────

def score(df):
    row = df.iloc[-1]

    try:
        rsi = float(row["RSI"])
        close = float(row["Close"])
        ma50 = float(row["MA50"])
    except:
        return 0

    s = 50

    if rsi < 40:
        s += 10
    if close > ma50:
        s += 20

    return s

# ─────────────────────────────
# 🤖 IA (Machine Learning)
# ─────────────────────────────

def prepare_ml_data(df):
    df = df.copy()

    df["Return"] = df["Close"].pct_change()
    df["Target"] = (df["Return"].shift(-5) > 0).astype(int)

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    df["MA50"] = df["Close"].rolling(50).mean()

    df = df.dropna()

    X = df[["RSI", "MA50", "Volume"]]
    y = df["Target"]

    return X, y


def train_model(df):
    X, y = prepare_ml_data(df)

    if len(X) < 50:
        return None, 0

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)

    return model, acc


def predict(df, model):
    X, _ = prepare_ml_data(df)

    if model is None or len(X) == 0:
        return 0

    last = X.iloc[-1:]
    prob = model.predict_proba(last)[0][1]

    return prob

# ─────────────────────────────
# 📊 VOLATILIDADE
# ─────────────────────────────

def volatility(df):
    return df["Close"].pct_change().std()

# ─────────────────────────────
# 💰 CARTEIRA INTELIGENTE
# ─────────────────────────────

def build_portfolio():
    results = []

    for tk in TICKERS:
        df = fetch_data(tk)

        if df.empty:
            continue

        df = add_indicators(df)

        # 🔥 SCORE TÉCNICO
        s = score(df)

        # 🔥 IA
        model, acc = train_model(df)
        prob = predict(df, model)

        # 🔥 VOLATILIDADE
        vol = volatility(df)

        # 🔥 SCORE FINAL (misto)
        score_final = (s * 0.5) + (prob * 100 * 0.4) - (vol * 100)

        results.append({
            "ticker": tk,
            "score": s,
            "probabilidade": round(prob * 100, 2),
            "acuracia_modelo": round(acc * 100, 2),
            "volatilidade": round(vol * 100, 2),
            "score_final": round(score_final, 2)
        })

    df_res = pd.DataFrame(results)

    # 🔥 PESO FINAL
    df_res["weight"] = df_res["score_final"].clip(lower=0)
    df_res["weight"] = df_res["weight"] / df_res["weight"].sum()

    return df_res.sort_values("weight", ascending=False)

# ─────────────────────────────
# 🎨 UI
# ─────────────────────────────

st.title("🤖 Robô B3 — Versão 4.1 (Carteira + IA)")

if st.button("🚀 Montar Carteira Inteligente"):
    portfolio = build_portfolio()

    st.subheader("🏆 Ranking com IA")
    st.dataframe(portfolio)

    st.subheader("📊 Alocação sugerida")

    for _, row in portfolio.iterrows():
        st.write(
            f"{row['ticker']} → {row['weight']*100:.2f}% | "
            f"Prob: {row['probabilidade']}% | "
            f"Score: {row['score_final']}"
        )
