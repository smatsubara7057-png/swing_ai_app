import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import pandas as pd
from prophet import Prophet
from datetime import timedelta

st.set_page_config(page_title="日本株スイングAI（ダーク版）", layout="wide")
st.title("📈 日本株スイングトレードAI（ダーク版）")

# ===== 銘柄入力 =====
stock_code = st.sidebar.text_input("銘柄コード（例：7203）", "7203")

# ===== 予測期間（7日～30日、±ボタンで調整） =====
if "forecast_days" not in st.session_state:
    st.session_state.forecast_days = 7

col1, col2, col3 = st.sidebar.columns([1,2,1])
if col1.button("－"):
    st.session_state.forecast_days = max(7, st.session_state.forecast_days - 1)
col2.write(f"予測期間: {st.session_state.forecast_days}日")
if col3.button("＋"):
    st.session_state.forecast_days = min(30, st.session_state.forecast_days + 1)

forecast_days = st.session_state.forecast_days
ticker = stock_code + ".T"

try:
    # ===== データ取得 =====
    stock = yf.Ticker(ticker).history(period="1y")
    nikkei = yf.Ticker("^N225").history(period="1y")
    topix = yf.Ticker("^TOPX").history(period="1y")
    usd_jpy = yf.Ticker("JPY=X").history(period="1y")

    if len(stock) > 0:
        st.success(f"{stock_code} の株価取得成功")

        # ===== AI予測（Prophet） =====
        df_prophet = stock.reset_index()[["Date","Close"]].rename(columns={"Date":"ds","Close":"y"})
        df_prophet["ds"] = df_prophet["ds"].dt.tz_localize(None)
        model = Prophet(daily_seasonality=True)
        model.fit(df_prophet)

        future = model.make_future_dataframe(periods=forecast_days)
        forecast = model.predict(future)

        future_dates = forecast["ds"].iloc[-forecast_days:]
        future_values = forecast["yhat"].iloc[-forecast_days:]
        lower_values = forecast["yhat_lower"].iloc[-forecast_days:]
        upper_values = forecast["yhat_upper"].iloc[-forecast_days:]

        # ===== タブ作成 =====
        tabs = st.tabs(["📊 チャート", "📈 予測結果"])

        with tabs[0]:
            fig = go.Figure()

            # 株価（太線）
            fig.add_trace(go.Scatter(
                x=stock.index,
                y=stock["Close"],
                name=f"{stock_code} 株価",
                yaxis="y",
                mode="lines+markers",
                line=dict(color="cyan", width=3),
                marker=dict(size=5),
                hovertemplate="株価: %{y:.2f}<br>日付: %{x|%Y-%m-%d}"
            ))

            # 最新価格マーカー（赤丸＋ラベル）
            fig.add_trace(go.Scatter(
                x=[stock.index[-1]],
                y=[stock["Close"].iloc[-1]],
                mode="markers+text",
                marker=dict(color="red", size=12),
                text=[f"{stock['Close'].iloc[-1]:.2f}"],
                textposition="top center",
                name="最新価格",
                yaxis="y"
            ))

            # 予測線（赤破線）
            fig.add_trace(go.Scatter(
                x=future_dates,
                y=future_values,
                name=f"{forecast_days}日 AI予測",
                yaxis="y",
                mode="lines",
                line=dict(color="red", dash="dash", width=3),
                hovertemplate="予測: %{y:.2f}<br>日付: %{x|%Y-%m-%d}"
            ))

            # 信頼区間（半透明赤）
            fig.add_trace(go.Scatter(
                x=pd.concat([future_dates, future_dates[::-1]]),
                y=pd.concat([upper_values, lower_values[::-1]]),
                fill='toself',
                fillcolor='rgba(255, 0, 0, 0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo="skip",
                showlegend=True,
                name="予測信頼区間",
                yaxis="y"
            ))

            # 日経平均
            fig.add_trace(go.Scatter(
                x=nikkei.index,
                y=nikkei["Close"],
                name="日経平均",
                yaxis="y2",
                line=dict(color="orange", width=2)
            ))

            # TOPIX
            fig.add_trace(go.Scatter(
                x=topix.index,
                y=topix["Close"],
                name="TOPIX",
                yaxis="y2",
                line=dict(color="green", width=2)
            ))

            # USD/JPY
            fig.add_trace(go.Scatter(
                x=usd_jpy.index,
                y=usd_jpy["Close"],
                name="USD/JPY",
                yaxis="y3",
                line=dict(color="purple", width=2)
            ))

            # ===== ダークテーマ調整 =====
            fig.update_layout(
                template="plotly_dark",
                xaxis=dict(domain=[0.1,0.85]),
                yaxis=dict(title="株価"),
                yaxis2=dict(overlaying="y", side="right", title="指数"),
                yaxis3=dict(overlaying="y", side="right", position=0.95, title="USD/JPY"),
                xaxis_rangeslider_visible=False,
                title=f"{stock_code} + AI予測 + 指数・為替",
                legend=dict(orientation="h", y=-0.2)
            )

            st.plotly_chart(fig, use_container_width=True)

        with tabs[1]:
            st.subheader("📈 予測結果")
            latest_price = stock["Close"].iloc[-1]
            future_price = future_values.iloc[-1]
            change_pct = ((future_price - latest_price) / latest_price) * 100

            st.write(f"**銘柄: {stock_code}**")
            st.write(f"現在価格: {latest_price:.2f} 円")
            st.write(f"{forecast_days}日後予測価格: {future_price:.2f} 円")
            st.write(f"予測変化率: {change_pct:.2f}%")

    else:
        st.error("株価データが空です")

except Exception as e:
    st.error(f"エラー: {e}")