import torch
import numpy as np
import matplotlib.pyplot as plt
import timesfm

# 浮動小数点演算の精度設定
torch.set_float32_matmul_precision("high")

# モデルの読み込み（Hugging Faceから自動ダウンロード）
model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
    "google/timesfm-2.5-200m-pytorch"
)

# 予測設定のコンパイル
model.compile(
    timesfm.ForecastConfig(
        max_context=1024,       # 入力コンテキストの最大長
        max_horizon=256,        # 予測ホライズンの最大長
        normalize_inputs=True,  # 入力の正規化
        use_continuous_quantile_head=True,  # 連続分位点ヘッドの使用
        force_flip_invariance=True,         # フリップ不変性の強制
        infer_is_positive=True,             # 正値推論
        fix_quantile_crossing=True,         # 分位点交差の修正
    )
)

# 入力データ
linear_input = np.linspace(0, 1, 100)     # 線形トレンド
sine_input = np.sin(np.linspace(0, 20, 67))  # サイン波

# 予測の実行
point_forecast, quantile_forecast = model.forecast(
    horizon=12,  # 12ステップ先まで予測
    inputs=[linear_input, sine_input],
)

# グラフの作成（2段構成）
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

for ax, data, pf, qf, title in [
    (ax1, linear_input, point_forecast[0], quantile_forecast[0], "Linear Trend"),
    (ax2, sine_input, point_forecast[1], quantile_forecast[1], "Sine Wave"),
]:
    input_x = np.arange(len(data))
    forecast_x = np.arange(len(data), len(data) + 12)

    ax.plot(input_x, data, color="#2563eb", linewidth=1.5, label="Actual")
    ax.plot(forecast_x, pf, color="#dc2626", linewidth=1.5, label="Point forecast")

    # 分位点予測の信頼区間
    ax.fill_between(forecast_x, qf[:, 0], qf[:, 8],
                    alpha=0.15, color="#dc2626", label="10-90 percentile")
    ax.fill_between(forecast_x, qf[:, 2], qf[:, 6],
                    alpha=0.25, color="#dc2626", label="30-70 percentile")

    ax.axvline(x=len(data) - 1, color="gray", linestyle="--", alpha=0.5)
    ax.set_title(title)
    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

fig.suptitle("Zero-shot Forecasting with TimesFM 2.5", fontsize=14, y=1.01)
fig.tight_layout()
fig.savefig("basic_forecast.png", dpi=150, bbox_inches="tight")
