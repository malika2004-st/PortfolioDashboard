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
import numpy as np

# Rendements journaliers
data["Return"] = data["Close"].pct_change()

# Volatilité annuelle
volatility = data["Return"].std() * np.sqrt(252)

# Rendement annuel moyen
annual_return = data["Return"].mean() * 252

st.subheader("Indicateurs de risque et performance")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Rendement annuel moyen",
        f"{annual_return:.2%}"
    )

with col2:
    st.metric(
        "Volatilité annuelle",
        f"{volatility:.2%}"
    )
sharpe = annual_return / volatility

st.metric(
    "Sharpe Ratio",
    f"{sharpe:.2f}"
)
# VaR à 95%
VaR_95 = data["Return"].quantile(0.05)

st.metric(
    "VaR (95%)",
    f"{VaR_95:.2%}"
)
CVaR_95 = data[data["Return"] <= VaR_95]["Return"].mean()

st.metric(
    "CVaR (95%)",
    f"{CVaR_95:.2%}"
)
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Rendement", f"{annual_return:.2%}")

with col2:
    st.metric("Volatilité", f"{volatility:.2%}")

with col3:
    st.metric("Sharpe", f"{sharpe:.2f}")

with col4:
    st.metric("VaR 95%", f"{VaR_95:.2%}")

with col5:
    st.metric("CVaR 95%", f"{CVaR_95:.2%}")
import matplotlib.pyplot as plt

st.subheader("Distribution des rendements")

fig, ax = plt.subplots()

ax.hist(data["Return"].dropna(), bins=50)

ax.axvline(
    VaR_95,
    linestyle="--"
)

st.pyplot(fig)
st.header("📊 Analyse Multi-Actifs")

tickers = ["AAPL", "MSFT", "NVDA", "TSLA"]

prices = yf.download(
    tickers,
    start="2020-01-01"
)["Close"]

returns = prices.pct_change().dropna()
st.subheader("Matrice de corrélation")

corr_matrix = returns.corr()

st.dataframe(corr_matrix)
import seaborn as sns

st.subheader("Heatmap des corrélations")

fig, ax = plt.subplots(figsize=(8,6))

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)
st.subheader("Performance cumulée")

cumulative_returns = (1 + returns).cumprod()

st.line_chart(cumulative_returns)
import numpy as np
import pandas as pd
st.header("🎯 Optimisation de Portefeuille - Markowitz")

tickers = ["AAPL", "MSFT", "NVDA", "TSLA"]

prices = yf.download(
    tickers,
    start="2020-01-01"
)["Close"]

returns = prices.pct_change().dropna()
n_portfolios = 10000

portfolio_returns = []
portfolio_volatility = []
portfolio_sharpe = []
portfolio_weights = []
for _ in range(n_portfolios):

    weights = np.random.random(len(tickers))
    weights /= np.sum(weights)

    annual_return = np.sum(
        returns.mean() * weights
    ) * 252

    annual_volatility = np.sqrt(
        np.dot(
            weights.T,
            np.dot(
                returns.cov() * 252,
                weights
            )
        )
    )

    sharpe = annual_return / annual_volatility

    portfolio_returns.append(annual_return)
    portfolio_volatility.append(annual_volatility)
    portfolio_sharpe.append(sharpe)
    portfolio_weights.append(weights)
portfolios = pd.DataFrame({
    "Return": portfolio_returns,
    "Volatility": portfolio_volatility,
    "Sharpe": portfolio_sharpe
})
max_sharpe_idx = portfolios["Sharpe"].idxmax()

optimal_weights = portfolio_weights[max_sharpe_idx]
st.subheader("🏆 Portefeuille Optimal")

weights_df = pd.DataFrame({
    "Action": tickers,
    "Poids": optimal_weights
})

weights_df["Poids"] = (
    weights_df["Poids"] * 100
).round(2)

st.dataframe(weights_df)
st.metric(
    "Rendement Optimal",
    f"{portfolio_returns[max_sharpe_idx]:.2%}"
)

st.metric(
    "Volatilité Optimale",
    f"{portfolio_volatility[max_sharpe_idx]:.2%}"
)

st.metric(
    "Sharpe Optimal",
    f"{portfolio_sharpe[max_sharpe_idx]:.2f}"
)
st.subheader("📈 Frontière Efficiente")

fig, ax = plt.subplots(figsize=(10,6))

scatter = ax.scatter(
    portfolio_volatility,
    portfolio_returns,
    c=portfolio_sharpe,
    alpha=0.5
)

ax.scatter(
    portfolio_volatility[max_sharpe_idx],
    portfolio_returns[max_sharpe_idx],
    marker="*",
    s=300
)

ax.set_xlabel("Volatilité")

ax.set_ylabel("Rendement")

ax.set_title("Frontière Efficiente")

plt.colorbar(
    scatter,
    label="Sharpe Ratio"
)

st.pyplot(fig)
st.subheader("🥧 Répartition du Portefeuille Optimal")

fig, ax = plt.subplots()

ax.pie(
    optimal_weights,
    labels=tickers,
    autopct="%1.1f%%"
)

st.pyplot(fig)