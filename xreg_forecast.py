import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import timesfm

torch.set_float32_matmul_precision("high")

# UCI Bike Sharing Dataset の取得
url = "https://raw.githubusercontent.com/danwild/bike-share-prediction/master/Bike-Sharing-Dataset/day.csv"
df = pd.read_csv(url)
df["dteday"] = pd.to_datetime(df["dteday"])

# 最後30日をテスト期間として分割
horizon = 30
train_df = df.iloc[:-horizon]
test_df = df.iloc[-horizon:]
ts_data = train_df["cnt"].values.astype(float)
actual = test_df["cnt"].values

# モデルの準備
model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
    "google/timesfm-2.5-200m-pytorch"
)
model.compile(
    timesfm.ForecastConfig(
        max_context=1024,
        max_horizon=128,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
        return_backcast=True,  # XReg使用時に必要
    )
)

# 通常の予測（共変量なし）
pf_normal, _ = model.forecast(horizon=horizon, inputs=[ts_data])
# return_backcast=Trueの場合、バックキャスト+予測が返るため末尾30が予測部分
pf_normal_h = pf_normal[0][-horizon:]

# 共変量付き予測（曜日 + 気温）
# 動的共変量は過去データ+予測期間分の全データを渡す
pf_xreg, _ = model.forecast_with_covariates(
    inputs=[ts_data],
    dynamic_numerical_covariates={
        "temp": [df["temp"].values.tolist()],
    },
    dynamic_categorical_covariates={
        "weekday": [df["weekday"].astype(str).tolist()],
    },
    xreg_mode="xreg + timesfm",
)

# MAE（平均絶対誤差）の計算
mae_normal = np.mean(np.abs(actual - pf_normal_h))
mae_xreg = np.mean(np.abs(actual - np.array(pf_xreg[0])))

# グラフの作成（通常予測との比較）
dates = df["dteday"].values
test_dates = test_df["dteday"].values
display_start = len(train_df) - 60

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(dates[display_start:len(train_df)],
        df["cnt"].values[display_start:len(train_df)],
        color="#2563eb", linewidth=1.5, label="Actual (train)")
ax.plot(test_dates, actual, color="#2563eb", linewidth=1.5,
        linestyle=":", label="Actual (test)")
ax.plot(test_dates, pf_normal_h, color="#10b981", linewidth=1.5,
        linestyle="--", label=f"TimesFM only (MAE={mae_normal:.0f})")
ax.plot(test_dates, pf_xreg[0], color="#dc2626", linewidth=1.5,
        label=f"TimesFM + covariates (MAE={mae_xreg:.0f})")

# 休日をハイライト
for _, row in test_df.iterrows():
    if row["workingday"] == 0:
        ax.axvspan(row["dteday"] - pd.Timedelta(hours=12),
                   row["dteday"] + pd.Timedelta(hours=12),
                   alpha=0.08, color="orange")

ax.axvline(x=dates[len(train_df) - 1], color="gray", linestyle="--", alpha=0.5)
ax.set_xlabel("Date")
ax.set_ylabel("Bike Rentals")
ax.set_title("Bike Sharing Daily Demand: TimesFM vs TimesFM + Covariates")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("xreg_forecast.png", dpi=150)
