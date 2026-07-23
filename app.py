import streamlit as st
import yfinance as yf

st.title("📈 Portfolio Analytics Dashboard")

action = st.selectbox(
    "Choisissez une action",
    ["AAPL", "MSFT", "NVDA", "TSLA"]
)

data = yf.download(action, start="2020-01-01")

st.subheader(f"Données de {action}")

st.dataframe(data.tail())

st.subheader("Évolution du prix")

st.line_chart(data["Close"])
