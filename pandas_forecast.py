import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import timesfm

torch.set_float32_matmul_precision("high")

model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
    "google/timesfm-2.5-200m-pytorch"
)
model.compile(
    timesfm.ForecastConfig(
        max_context=1024,
        max_horizon=256,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
    )
)

# サンプルデータの作成（ランダムウォーク）
dates = pd.date_range(start="2024-01-01", periods=100, freq="D")
np.random.seed(42)
values = np.cumsum(np.random.randn(100)) + 50

df = pd.DataFrame({
    "ds": dates,
    "y": values,
})

# DataFrameからNumPy配列を取り出して予測
point_forecast, quantile_forecast = model.forecast(
    horizon=12,
    inputs=[df["y"].values],
)

# 予測結果をDataFrameにまとめる
last_date = df["ds"].max()
forecast_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1), periods=12, freq="D"
)

# グラフの作成
fig, ax = plt.subplots(figsize=(12, 5))

# 入力データ（実績） - 直近30日分を表示
display_start = 70
ax.plot(dates[display_start:], values[display_start:],
        color="#2563eb", linewidth=1.5, label="Actual")

# ポイント予測
ax.plot(forecast_dates, point_forecast[0],
        color="#dc2626", linewidth=1.5, label="Point forecast")

# 分位点予測の信頼区間
q10 = quantile_forecast[0][:, 0]
q90 = quantile_forecast[0][:, 8]
q30 = quantile_forecast[0][:, 2]
q70 = quantile_forecast[0][:, 6]

ax.fill_between(forecast_dates, q10, q90,
                alpha=0.15, color="#dc2626", label="10-90 percentile")
ax.fill_between(forecast_dates, q30, q70,
                alpha=0.25, color="#dc2626", label="30-70 percentile")

ax.axvline(x=dates[-1], color="gray", linestyle="--", alpha=0.5)
ax.set_xlabel("Date")
ax.set_ylabel("Value")
ax.set_title("Zero-shot Time Series Forecasting with TimesFM 2.5")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("pandas_forecast.png", dpi=150)
