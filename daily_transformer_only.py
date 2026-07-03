import argparse
import math
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pandas_datareader.data as web
import seaborn as sns
import torch
import torch.nn as nn
import yfinance as yf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


START = "2015-01-01"
# yfinance 的 end 是「不包含」當天；用明天當 end 才能抓到今天已收盤資料。
END = (pd.Timestamp.now(tz="Asia/Taipei").normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
CACHE_DIR = Path("cache")
OUTPUT_DIR = Path("daily_transformer_outputs")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
REFRESH_DATA = False

TICKERS = [
    "0052.TW",
    "0050.TW",
    "^SOX",
    "HG=F",
    "TIP",
    "^VIX",
    "TWD=X",
    "DX-Y.NYB",
    "^TNX",
    "TSM",
    "^NDX",
    "QQQ",
    "^TWII",
    "EWT",
]

PRICE_COLS = [
    "0052.TW",
    "0050.TW",
    "^SOX",
    "HG=F",
    "TIP",
    "TWD=X",
    "DX-Y.NYB",
    "^TNX",
    "TSM",
    "^NDX",
    "QQQ",
    "^TWII",
]

FEATURE_COLS = [
    "X_0052_Return",
    "X_0052_Return_Lag1",
    "X_0052_Return_Lag2",
    "X_0052_Return_Lag3",
    "X_0052_Return_Lag5",
    "X_0052_Return_MA3",
    "X_0052_Return_MA5",
    "X_0050",
    "X_SOX",
    "X_Copper",
    "X_TIP",
    "X_USDTWD",
    "X_DXY",
    "X_TNX",
    "X_TSM",
    "X_NDX",
    "X_QQQ",
    "X_TWII",
    "X_UMCSENT_Diff",
    "X_PAYEMS_Diff",
    "X_RSAFS_Diff",
    "X_VIX_Diff",
    "X_Mom_5D",
    "X_Mom_10D",
    "X_Mom_20D",
    "X_Vol_5D_Annual",
    "X_Vol_10D_Annual",
    "X_Vol_20D",
    "X_Vol_20D_Annual",
    "X_MACD",
    "X_MACD_Ratio",
    "X_RSI14",
    "X_KD_K",
    "X_KD_D",
    "X_BB_Width",
    "X_BB_Percent",
    "X_BB_Upper_Ratio",
    "X_BB_Lower_Ratio",
    "X_ATR_Ratio",
    "X_Volume_Change",
    "X_Volume_MA5_Ratio",
    "X_High_Low",
    "X_Open_Close",
    "X_Gap",
    "X_Close_MA5_Ratio",
    "X_Close_MA10_Ratio",
    "X_Close_MA20_Ratio",
    "X_EMA12_Ratio",
    "X_EMA26_Ratio",
    "X_Intraday_Range",
    "X_Overnight_Gap",
    "X_Label_Sigma20",
    "X_DayOfWeek",
    "X_Month",
]

# 原 notebook 的 Transformer 超參數
TIME_STEPS = 8
BATCH_SIZE = 64
D_MODEL = 64
NHEAD = 4
NUM_ENCODER_LAYERS = 1
DIM_FEEDFORWARD = 128
DROPOUT = 0.2
LR = 3e-4
WEIGHT_DECAY = 1e-3
EPOCHS = 200
PATIENCE = 25
MIN_DELTA = 1e-4
GRAD_CLIP = 1.0
VAL_SIZE = 0.15
TEST_SIZE = 0.2
TARGET_MODE = "direction"  # "direction" for up/down, "class4" for the original 4-class target.
N_CLASSES = 2 if TARGET_MODE == "direction" else 4
UP_LABELS = (1,) if TARGET_MODE == "direction" else (0, 1)
CLASS_NAMES = ["Down", "Up"] if TARGET_MODE == "direction" else [str(i) for i in range(N_CLASSES)]
SEEDS = [42, 7, 21]
UPDATE_WINDOW = 504
UPDATE_EPOCHS = 3
UPDATE_LR = 1e-5


def load_pickle_frame(path):
    frame = pd.read_pickle(path)
    if isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index)
    return frame


def cache_name_for_ticker(ticker):
    return f"yahoo_{ticker.replace('^', 'idx_').replace('=', '_')}.pkl"


def full_cache_name_for_ticker(ticker):
    return f"yahoo_full_{ticker.replace('^', 'idx_').replace('=', '_')}.pkl"


def load_or_fetch_yahoo_data(ticker, start, end):
    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / full_cache_name_for_ticker(ticker)
    if cache_file.exists() and not REFRESH_DATA:
        print(f"從快取讀取 Yahoo 資料: {ticker}")
        return load_pickle_frame(cache_file)

    print(f"{'更新' if cache_file.exists() else '下載'} Yahoo 資料: {ticker}")
    try:
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    except Exception:
        if cache_file.exists():
            print(f"Yahoo 下載失敗，退回舊快取: {ticker}")
            return load_pickle_frame(cache_file)
        raise
    if df.empty and cache_file.exists():
        print(f"Yahoo 未取得新資料，退回舊快取: {ticker}")
        return load_pickle_frame(cache_file)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    market_df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    market_df.to_pickle(cache_file)
    return market_df


def load_or_fetch_fred(series_id, start, end):
    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / f"fred_{series_id}.pkl"
    if cache_file.exists() and not REFRESH_DATA:
        print(f"從快取讀取 FRED 資料: {series_id}")
        return load_pickle_frame(cache_file)

    print(f"{'更新' if cache_file.exists() else '下載'} FRED 資料: {series_id}")
    try:
        df = web.DataReader(series_id, "fred", start, end)
    except Exception:
        if cache_file.exists():
            print(f"FRED 未取得新資料，退回舊快取: {series_id}")
            return load_pickle_frame(cache_file)
        raise
    df.to_pickle(cache_file)
    return df


def remove_tz(idx):
    return idx.tz_localize(None) if getattr(idx, "tz", None) is not None else idx


def third_friday_same_month(obs_date):
    month_start = obs_date.replace(day=1)
    month_end = month_start + pd.offsets.MonthEnd(0)
    fridays = pd.date_range(month_start, month_end, freq="W-FRI")
    return fridays[2]


def first_friday_next_month(obs_date):
    next_month_start = obs_date + pd.offsets.MonthBegin(1)
    first_week_end = next_month_start + pd.Timedelta(days=6)
    return pd.date_range(next_month_start, first_week_end, freq="W-FRI")[0]


def mid_next_month(obs_date):
    next_month_start = obs_date + pd.offsets.MonthBegin(1)
    return next_month_start + pd.Timedelta(days=14)


def prepare_macro_release_frame(series, value_name, release_rule):
    frame = series.reset_index().copy()
    frame.columns = ["obs_date", value_name]
    frame["obs_date"] = pd.to_datetime(frame["obs_date"])
    frame["release_date"] = frame["obs_date"].apply(release_rule)
    return frame[["release_date", value_name]].sort_values("release_date")


def build_features():
    print("[1/4] 讀取 Yahoo 與 FRED 資料...")
    data = pd.DataFrame()
    target_ohlcv = None
    for ticker in TICKERS:
        market_data = load_or_fetch_yahoo_data(ticker, START, END)
        data[ticker] = market_data["Close"]
        if ticker == "0052.TW":
            target_ohlcv = market_data.copy()

    sentiment = load_or_fetch_fred("UMCSENT", START, END)
    nonfarm = load_or_fetch_fred("PAYEMS", START, END)
    retail = load_or_fetch_fred("RSAFS", START, END)

    print("[2/4] 依發布日對齊金融與總經資料...")
    data.index = remove_tz(data.index)
    sentiment.index = remove_tz(sentiment.index)
    nonfarm.index = remove_tz(nonfarm.index)
    retail.index = remove_tz(retail.index)

    if target_ohlcv is None:
        raise RuntimeError("無法取得 0052.TW 的 OHLCV 資料。")

    target_ohlcv.index = remove_tz(target_ohlcv.index)
    target_ohlcv = target_ohlcv.add_prefix("0052_")

    market = data.join(target_ohlcv, how="left").reset_index().copy()
    market.columns = ["trade_date", *market.columns[1:]]
    market["trade_date"] = pd.to_datetime(market["trade_date"])
    market = market.sort_values("trade_date")

    macro_frames = [
        prepare_macro_release_frame(sentiment, "UMCSENT", third_friday_same_month),
        prepare_macro_release_frame(nonfarm, "PAYEMS", first_friday_next_month),
        prepare_macro_release_frame(retail, "RSAFS", mid_next_month),
    ]

    df_combined = market.copy()
    for macro_frame in macro_frames:
        df_combined = pd.merge_asof(
            df_combined,
            macro_frame,
            left_on="trade_date",
            right_on="release_date",
            direction="backward",
        ).drop(columns=["release_date"])

    data_daily = df_combined.set_index("trade_date")
    data_daily = data_daily.dropna(subset=["0052.TW", "UMCSENT", "PAYEMS", "RSAFS"])

    print("[3/4] 建立日頻特徵...")
    log_returns = np.log(data_daily[PRICE_COLS] / data_daily[PRICE_COLS].shift(1))
    outlier_mask = abs(log_returns["0052.TW"]) > 0.15
    log_returns_cleaned = log_returns.copy()
    log_returns_cleaned.loc[outlier_mask, "0052.TW"] = 0.0
    print(f"已平滑處理 {outlier_mask.sum()} 筆 0052.TW 異常日報酬率。")

    df_model = pd.DataFrame(index=data_daily.index)
    df_model["Y_0052"] = log_returns_cleaned["0052.TW"]
    df_model["X_0052_Return"] = df_model["Y_0052"]
    df_model["X_0052_Return_Lag1"] = df_model["Y_0052"].shift(1)
    df_model["X_0052_Return_Lag2"] = df_model["Y_0052"].shift(2)
    df_model["X_0052_Return_Lag3"] = df_model["Y_0052"].shift(3)
    df_model["X_0052_Return_Lag5"] = df_model["Y_0052"].shift(5)
    df_model["X_0052_Return_MA3"] = df_model["Y_0052"].rolling(window=3).mean()
    df_model["X_0052_Return_MA5"] = df_model["Y_0052"].rolling(window=5).mean()
    df_model["X_0050"] = log_returns_cleaned["0050.TW"]
    df_model["X_SOX"] = log_returns_cleaned["^SOX"]
    df_model["X_Copper"] = log_returns_cleaned["HG=F"]
    df_model["X_TIP"] = log_returns_cleaned["TIP"]
    df_model["X_USDTWD"] = log_returns_cleaned["TWD=X"]
    df_model["X_DXY"] = log_returns_cleaned["DX-Y.NYB"]
    df_model["X_TNX"] = log_returns_cleaned["^TNX"]
    df_model["X_TSM"] = log_returns_cleaned["TSM"]
    df_model["X_NDX"] = log_returns_cleaned["^NDX"]
    df_model["X_QQQ"] = log_returns_cleaned["QQQ"]
    df_model["X_TWII"] = log_returns_cleaned["^TWII"]
    df_model["X_Mom_5D"] = df_model["Y_0052"].rolling(window=5).sum()
    df_model["X_Mom_10D"] = df_model["Y_0052"].rolling(window=10).sum()
    df_model["X_Mom_20D"] = df_model["Y_0052"].rolling(window=20).sum()
    df_model["X_Vol_5D_Annual"] = df_model["Y_0052"].rolling(window=5).std() * np.sqrt(252)
    df_model["X_Vol_10D_Annual"] = df_model["Y_0052"].rolling(window=10).std() * np.sqrt(252)
    df_model["X_Vol_20D"] = df_model["Y_0052"].rolling(window=20).std()
    df_model["X_Vol_20D_Annual"] = df_model["X_Vol_20D"] * np.sqrt(252)

    close_0052 = data_daily["0052_Close"]
    open_0052 = data_daily["0052_Open"]
    high_0052 = data_daily["0052_High"]
    low_0052 = data_daily["0052_Low"]
    volume_0052 = data_daily["0052_Volume"]

    df_model["X_MA5"] = close_0052.rolling(window=5).mean()
    df_model["X_MA10"] = close_0052.rolling(window=10).mean()
    df_model["X_MA20"] = close_0052.rolling(window=20).mean()
    df_model["X_EMA12"] = close_0052.ewm(span=12, adjust=False).mean()
    df_model["X_EMA26"] = close_0052.ewm(span=26, adjust=False).mean()
    df_model["X_MACD"] = df_model["X_EMA12"] - df_model["X_EMA26"]
    df_model["X_Close_MA5_Ratio"] = close_0052 / df_model["X_MA5"] - 1
    df_model["X_Close_MA10_Ratio"] = close_0052 / df_model["X_MA10"] - 1
    df_model["X_Close_MA20_Ratio"] = close_0052 / df_model["X_MA20"] - 1
    df_model["X_EMA12_Ratio"] = close_0052 / df_model["X_EMA12"] - 1
    df_model["X_EMA26_Ratio"] = close_0052 / df_model["X_EMA26"] - 1
    df_model["X_MACD_Ratio"] = df_model["X_MACD"] / close_0052

    price_diff = close_0052.diff()
    gain = price_diff.clip(lower=0)
    loss = -price_diff.clip(upper=0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df_model["X_RSI14"] = 100 - (100 / (1 + rs))

    low_9 = low_0052.rolling(window=9).min()
    high_9 = high_0052.rolling(window=9).max()
    rsv = (close_0052 - low_9) / (high_9 - low_9).replace(0, np.nan) * 100
    df_model["X_KD_K"] = rsv.ewm(alpha=1 / 3, adjust=False).mean()
    df_model["X_KD_D"] = df_model["X_KD_K"].ewm(alpha=1 / 3, adjust=False).mean()

    bb_middle = close_0052.rolling(window=20).mean()
    bb_std = close_0052.rolling(window=20).std()
    df_model["X_BB_Upper"] = bb_middle + 2 * bb_std
    df_model["X_BB_Lower"] = bb_middle - 2 * bb_std
    df_model["X_BB_Width"] = (df_model["X_BB_Upper"] - df_model["X_BB_Lower"]) / bb_middle
    df_model["X_BB_Percent"] = (
        (close_0052 - df_model["X_BB_Lower"])
        / (df_model["X_BB_Upper"] - df_model["X_BB_Lower"]).replace(0, np.nan)
    )
    df_model["X_BB_Upper_Ratio"] = df_model["X_BB_Upper"] / close_0052 - 1
    df_model["X_BB_Lower_Ratio"] = df_model["X_BB_Lower"] / close_0052 - 1

    prev_close = close_0052.shift(1)
    true_range = pd.concat(
        [
            high_0052 - low_0052,
            (high_0052 - prev_close).abs(),
            (low_0052 - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df_model["X_ATR"] = true_range.rolling(window=14).mean()
    df_model["X_ATR_Ratio"] = df_model["X_ATR"] / close_0052

    df_model["X_Volume_Change"] = volume_0052.pct_change()
    df_model["X_Volume_MA5"] = volume_0052.rolling(window=5).mean()
    df_model["X_Volume_MA5_Ratio"] = volume_0052 / df_model["X_Volume_MA5"] - 1
    df_model["X_High_Low"] = (high_0052 - low_0052) / close_0052
    df_model["X_Open_Close"] = (close_0052 - open_0052) / open_0052
    df_model["X_Gap"] = (open_0052 - prev_close) / prev_close
    df_model["X_Intraday_Range"] = (high_0052 - low_0052) / open_0052
    df_model["X_Overnight_Gap"] = open_0052 / prev_close - 1
    df_model["X_Label_Sigma20"] = df_model["Y_0052"].rolling(window=20).std()
    df_model["X_DayOfWeek"] = data_daily.index.dayofweek
    df_model["X_Month"] = data_daily.index.month

    df_model["X_UMCSENT_Diff"] = data_daily["UMCSENT"].diff()
    df_model["X_PAYEMS_Diff"] = data_daily["PAYEMS"].diff()
    df_model["X_RSAFS_Diff"] = data_daily["RSAFS"].diff()
    df_model["X_VIX_Diff"] = data_daily["^VIX"].diff()
    df_model = df_model.replace([np.inf, -np.inf], np.nan)
    df_model = df_model.ffill().dropna()

    x_features = df_model[FEATURE_COLS]
    y_returns = df_model["Y_0052"]
    return data_daily, log_returns_cleaned, x_features, y_returns


def assign_label(row):
    p_t = row["Close"]
    mu_k = row["mu_k"]
    sigma = row["sigma_t"]
    if pd.isna(mu_k) or pd.isna(sigma):
        return np.nan
    diff = p_t - mu_k
    if diff <= -sigma:
        return 0
    if -sigma < diff < 0:
        return 1
    if 0 <= diff < sigma:
        return 2
    return 3


def build_labels(x_features, log_returns_cleaned):
    print("[4/4] 建立動態門檻分類標籤...")
    w = 20
    k = 1
    label_df = pd.DataFrame(index=x_features.index)
    label_df["Close"] = log_returns_cleaned["0052.TW"]
    label_df["sigma_t"] = label_df["Close"].rolling(window=w).std()
    label_df["mu_k"] = label_df["Close"].shift(-k).rolling(window=k).mean()
    label_df["target_label"] = label_df.apply(assign_label, axis=1)
    label_df = label_df.dropna()
    print("標籤分布:")
    print(label_df["target_label"].value_counts().sort_index())
    return label_df


def calc_mse_and_sharpe(y_true, y_pred, realized_returns, long_labels=(0, 1), annualize=252):
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    ret_arr = np.asarray(realized_returns)
    min_len = min(len(y_true_arr), len(y_pred_arr), len(ret_arr))
    if min_len == 0:
        return np.nan, np.nan

    y_true_arr = y_true_arr[:min_len]
    y_pred_arr = y_pred_arr[:min_len]
    ret_arr = ret_arr[:min_len]
    mse = mean_squared_error(y_true_arr, y_pred_arr)
    signal = np.where(np.isin(y_pred_arr, long_labels), 1.0, 0.0)
    strategy_returns = signal * ret_arr
    std = np.std(strategy_returns, ddof=1)
    sharpe = np.nan if std == 0 or np.isnan(std) else (np.mean(strategy_returns) / std) * np.sqrt(annualize)
    return mse, sharpe


def create_sequences(features, labels, time_steps=TIME_STEPS):
    x_out, y_out = [], []
    for i in range(len(features) - time_steps):
        x_out.append(features[i : (i + time_steps)])
        y_out.append(labels[i + time_steps - 1])
    return np.array(x_out), np.array(y_out)


class TimeSeriesDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TemporalTransformer(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_encoder_layers, dim_feedforward, dropout=0.5):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_encoder_layers,
            enable_nested_tensor=False,
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, N_CLASSES),
        )

    def forward(self, src):
        src = self.embedding(src) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        return self.decoder(output[:, -1, :])


def plot_actual_vs_predicted(actuals, predictions, output_path):
    plt.figure(figsize=(15, 7))
    plt.plot(actuals, label="Actual Class", alpha=0.8)
    plt.plot(predictions, label="Predicted Class", alpha=0.8)
    plt.title("Transformer Model: Actual vs Predicted Class Labels on Test Set")
    plt.xlabel("Time")
    plt.ylabel("Class Label")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def build_buy_price_series(price_series, predicted_labels, buy_labels=(0, 1)):
    pred_index = price_series.index[: len(predicted_labels)]
    pred_series = pd.Series(np.asarray(predicted_labels), index=pred_index)
    return price_series.loc[pred_series.index].where(pred_series.isin(buy_labels))


def plot_actual_vs_buy_signal(price_series, predicted_labels, output_path, buy_labels=(0, 1)):
    buy_price_series = build_buy_price_series(price_series, predicted_labels, buy_labels=buy_labels)
    plot_frame = pd.DataFrame(
        {
            "Actual Price": price_series.loc[buy_price_series.index],
            "Model Buy Price": buy_price_series,
        }
    )
    plt.figure(figsize=(15, 6))
    plt.plot(plot_frame.index, plot_frame["Actual Price"], label="Actual Price", color="black", linewidth=1.6)
    plt.plot(
        plot_frame.index,
        plot_frame["Model Buy Price"],
        label="Model Buy Price",
        color="#d62728",
        linewidth=1.8,
        marker="o",
        markersize=3,
    )
    plt.title("Transformer: Actual Price vs Model Buy Price")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(x_seq, y_seq, shuffle=False, seed=None):
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        TimeSeriesDataset(x_seq, y_seq),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator,
    )


def compute_class_weights(labels):
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=N_CLASSES)
    counts = np.maximum(counts, 1)
    weights = counts.sum() / (N_CLASSES * counts)
    return torch.tensor(weights, dtype=torch.float32)


def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device).long()
            loss = criterion(model(inputs), labels)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_count += batch_size
    return total_loss / total_count


def predict_probabilities(model, loader, device):
    model.eval()
    probabilities, actuals = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            logits = model(inputs.to(device))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            actuals.extend(labels.numpy())
    return np.vstack(probabilities), np.array(actuals)


def train_transformer(
    seed,
    x_train_seq,
    y_train_seq,
    x_val_seq,
    y_val_seq,
    class_weights,
    device,
):
    set_seed(seed)
    train_loader = make_loader(x_train_seq, y_train_seq, shuffle=True, seed=seed)
    val_loader = make_loader(x_val_seq, y_val_seq, shuffle=False)

    model = TemporalTransformer(
        input_dim=x_train_seq.shape[2],
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=6,
    )
    train_losses, val_losses = [], []
    best_state = None
    best_epoch = 0
    best_val_loss = float("inf")
    stale_epochs = 0

    print(f"\n開始訓練 Transformer，seed={seed}...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        running_count = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device).long()
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            running_count += batch_size

        train_loss = running_loss / running_count
        train_losses.append(train_loss)
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Seed {seed} | Epoch [{epoch + 1}/{EPOCHS}], "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
            )

        if stale_epochs >= PATIENCE:
            print(f"Seed {seed} | Early stopping at epoch {epoch + 1}; best epoch {best_epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "seed": seed,
        "model": model,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }


def train_transformer_fixed_epochs(
    seed,
    x_train_seq,
    y_train_seq,
    epochs,
    class_weights,
    device,
):
    set_seed(seed)
    epochs = max(1, int(epochs))
    train_loader = make_loader(x_train_seq, y_train_seq, shuffle=True, seed=seed)

    model = TemporalTransformer(
        input_dim=x_train_seq.shape[2],
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    train_losses = []

    print(f"\n用 train+validation 重訓最終模型，seed={seed}, epochs={epochs}...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_count = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device).long()
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            running_count += batch_size

        train_loss = running_loss / running_count
        train_losses.append(train_loss)
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch + 1 == epochs:
            print(f"Seed {seed} | Final Epoch [{epoch + 1}/{epochs}], Train Loss: {train_loss:.4f}")

    return {
        "seed": seed,
        "model": model,
        "epochs": epochs,
        "train_losses": train_losses,
    }


def checkpoint_path(seed):
    return CHECKPOINT_DIR / f"transformer_seed_{seed}.pt"


def scaler_path():
    return CHECKPOINT_DIR / "scaler.pkl"


def metadata_path():
    return CHECKPOINT_DIR / "metadata.pkl"


def save_training_state(model_runs, scaler, input_dim):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "target_mode": TARGET_MODE,
        "n_classes": N_CLASSES,
        "class_names": CLASS_NAMES,
        "up_labels": UP_LABELS,
        "feature_cols": FEATURE_COLS,
        "time_steps": TIME_STEPS,
        "input_dim": input_dim,
        "seeds": [run["seed"] for run in model_runs],
        "epochs": {run["seed"]: run.get("epochs") for run in model_runs},
    }
    with scaler_path().open("wb") as file:
        pickle.dump(scaler, file)
    with metadata_path().open("wb") as file:
        pickle.dump(metadata, file)
    for run in model_runs:
        torch.save(run["model"].state_dict(), checkpoint_path(run["seed"]))
    print(f"\n已保存模型與 scaler: {CHECKPOINT_DIR.resolve()}")


def load_training_state(device):
    if not scaler_path().exists() or not metadata_path().exists():
        raise FileNotFoundError("找不到 checkpoint，請先執行 --mode train 完整訓練一次。")

    with scaler_path().open("rb") as file:
        scaler = pickle.load(file)
    with metadata_path().open("rb") as file:
        metadata = pickle.load(file)

    if metadata["target_mode"] != TARGET_MODE:
        raise ValueError(
            f"checkpoint TARGET_MODE={metadata['target_mode']}，目前程式 TARGET_MODE={TARGET_MODE}，請一致後再執行。"
        )
    if metadata["feature_cols"] != FEATURE_COLS:
        raise ValueError("checkpoint 的 FEATURE_COLS 與目前程式不一致，請先重新 --mode train。")
    if metadata["time_steps"] != TIME_STEPS:
        raise ValueError("checkpoint 的 TIME_STEPS 與目前程式不一致，請先重新 --mode train。")

    model_runs = []
    for seed in metadata["seeds"]:
        path = checkpoint_path(seed)
        if not path.exists():
            raise FileNotFoundError(f"找不到模型權重: {path}")
        model = TemporalTransformer(
            input_dim=metadata["input_dim"],
            d_model=D_MODEL,
            nhead=NHEAD,
            num_encoder_layers=NUM_ENCODER_LAYERS,
            dim_feedforward=DIM_FEEDFORWARD,
            dropout=DROPOUT,
        ).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model_runs.append({"seed": seed, "model": model, "epochs": metadata["epochs"].get(seed)})
    return scaler, metadata, model_runs


def fine_tune_model(model, seed, x_seq, y_seq, class_weights, device, epochs=UPDATE_EPOCHS):
    set_seed(seed)
    loader = make_loader(x_seq, y_seq, shuffle=True, seed=seed)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=UPDATE_LR, weight_decay=WEIGHT_DECAY)
    losses = []
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_count = 0
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device).long()
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            running_count += batch_size
        epoch_loss = running_loss / running_count
        losses.append(epoch_loss)
        print(f"Seed {seed} | Update Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss:.4f}")
    return losses


def train_and_evaluate_transformer(
    seed,
    x_train_seq,
    y_train_seq,
    x_test_seq,
    y_test_seq,
    test_returns_seq,
    device,
):
    set_seed(seed)
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        TimeSeriesDataset(x_train_seq, y_train_seq),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator,
    )
    test_loader = DataLoader(
        TimeSeriesDataset(x_test_seq, y_test_seq),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = TemporalTransformer(
        input_dim=x_train_seq.shape[2],
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    train_losses, val_losses = [], []

    print(f"\n開始訓練 Transformer，seed={seed}...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device).long()
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device).long()
                val_loss += criterion(model(inputs), labels).item()
        val_loss /= len(test_loader)
        val_losses.append(val_loss)

        if (epoch + 1) % 10 == 0:
            print(
                f"Seed {seed} | Epoch [{epoch + 1}/{EPOCHS}], "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
            )

    model.eval()
    test_predictions, test_actuals = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            preds = torch.argmax(model(inputs), dim=1)
            test_predictions.extend(preds.cpu().numpy())
            test_actuals.extend(labels.cpu().numpy())

    test_predictions = np.array(test_predictions)
    test_actuals = np.array(test_actuals)

    acc = accuracy_score(test_actuals, test_predictions)
    f1_macro = f1_score(test_actuals, test_predictions, average="macro")
    f1_weighted = f1_score(test_actuals, test_predictions, average="weighted")
    mse, sharpe = calc_mse_and_sharpe(
        test_actuals,
        test_predictions,
        test_returns_seq.values,
        long_labels=UP_LABELS,
    )

    metrics = {
        "Seed": seed,
        "Accuracy": acc,
        "F1 (Macro)": f1_macro,
        "F1 (Weighted)": f1_weighted,
        "MSE": mse,
        "Sharpe": sharpe,
    }
    return {
        "seed": seed,
        "model": model,
        "metrics": metrics,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "test_predictions": test_predictions,
        "test_actuals": test_actuals,
    }


def prepare_aligned_data():
    data_daily, log_returns_cleaned, x_features, y_returns = build_features()
    label_df = build_labels(x_features, log_returns_cleaned)

    common_index = x_features.index.intersection(label_df.index)
    x_aligned = x_features.loc[common_index]
    y_4class_aligned = label_df.loc[common_index, "target_label"].astype(int)
    if TARGET_MODE == "direction":
        y_aligned = y_4class_aligned.isin([0, 1]).astype(int)
        print("方向標籤分布 (0=跌, 1=漲):")
        print(y_aligned.value_counts().sort_index())
    elif TARGET_MODE == "class4":
        y_aligned = y_4class_aligned
    else:
        raise ValueError("TARGET_MODE must be 'direction' or 'class4'.")
    print(f"特徵與標籤對齊後，共計 {len(x_aligned)} 筆可用資料。")
    return data_daily, x_features, x_aligned, y_aligned, y_returns


def predict_latest_from_models(model_runs, scaler, x_features, device):
    latest_data_date = pd.to_datetime(x_features.index[-1]).strftime("%Y-%m-%d")
    latest_all_scaled = scaler.transform(x_features)
    if len(latest_all_scaled) < TIME_STEPS:
        raise ValueError(f"資料筆數不足，至少需要 {TIME_STEPS} 筆才能做序列預測")
    latest_seq = latest_all_scaled[-TIME_STEPS:]
    x_next = torch.tensor(latest_seq, dtype=torch.float32).unsqueeze(0).to(device)
    next_probability_runs = []
    with torch.no_grad():
        for run in model_runs:
            run["model"].eval()
            next_probability_runs.append(
                torch.softmax(run["model"](x_next), dim=1).cpu().numpy()[0]
            )
    next_probabilities = np.mean(next_probability_runs, axis=0)
    next_label = int(next_probabilities.argmax())
    next_direction = "漲" if next_label in UP_LABELS else "跌"
    return latest_data_date, next_label, next_direction, next_probabilities


def print_next_prediction(latest_data_date, next_label, next_direction, next_probabilities=None):
    print("\n" + "=" * 60)
    print("預測下一日方向")
    print("=" * 60)
    print(f"最新資料日期: {latest_data_date}")
    print("預測目標日期: 最新資料的下一個交易日")
    print(f"次日預測標籤: {next_label}")
    print(f"次日方向    : {next_direction}")
    if next_probabilities is not None:
        prob_text = ", ".join(
            f"{CLASS_NAMES[i]}={prob:.4f}" for i, prob in enumerate(next_probabilities)
        )
        print(f"預測機率    : {prob_text}")


def run_train():
    OUTPUT_DIR.mkdir(exist_ok=True)

    data_daily, x_features, x_aligned, y_aligned, y_returns = prepare_aligned_data()

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x_aligned, y_aligned, test_size=TEST_SIZE, shuffle=False
    )
    val_fraction = VAL_SIZE / (1 - TEST_SIZE)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val, y_train_val, test_size=val_fraction, shuffle=False
    )
    test_returns = y_returns.loc[x_test.index]
    test_price_series = data_daily.loc[x_test.index, "0052.TW"].copy()

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)

    x_train_seq, y_train_seq = create_sequences(x_train_scaled, y_train.values)
    x_val_seq, y_val_seq = create_sequences(x_val_scaled, y_val.values)
    x_test_seq, y_test_seq = create_sequences(x_test_scaled, y_test.values)
    test_returns_seq = test_returns.iloc[TIME_STEPS:]
    test_price_seq = test_price_series.iloc[TIME_STEPS:].copy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用裝置: {device}")
    print(
        f"資料切分: train={len(x_train_seq)}, val={len(x_val_seq)}, test={len(x_test_seq)} "
        f"(sequence samples)"
    )

    class_weights = compute_class_weights(y_train_seq)
    test_loader = make_loader(x_test_seq, y_test_seq, shuffle=False)
    model_runs = [
        train_transformer(
            seed,
            x_train_seq,
            y_train_seq,
            x_val_seq,
            y_val_seq,
            class_weights,
            device,
        )
        for seed in SEEDS
    ]

    plt.figure(figsize=(10, 5))
    for run in model_runs:
        epochs = range(1, len(run["train_losses"]) + 1)
        plt.plot(epochs, run["train_losses"], alpha=0.55, label=f"Seed {run['seed']} Train")
        plt.plot(epochs, run["val_losses"], linestyle="--", alpha=0.75, label=f"Seed {run['seed']} Val")
    plt.title("Transformer Training and Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    loss_path = OUTPUT_DIR / "transformer_loss.png"
    plt.savefig(loss_path, dpi=160)
    plt.close()

    best_epoch_text = ", ".join(
        f"seed {run['seed']}: epoch {run['best_epoch']}" for run in model_runs
    )
    print(f"\nValidation 選出的最佳 epoch: {best_epoch_text}")

    final_scaler = StandardScaler()
    x_train_val_scaled = final_scaler.fit_transform(x_train_val)
    x_test_scaled = final_scaler.transform(x_test)
    x_train_val_seq, y_train_val_seq = create_sequences(x_train_val_scaled, y_train_val.values)
    x_test_seq, y_test_seq = create_sequences(x_test_scaled, y_test.values)
    final_class_weights = compute_class_weights(y_train_val_seq)
    test_loader = make_loader(x_test_seq, y_test_seq, shuffle=False)
    final_model_runs = [
        train_transformer_fixed_epochs(
            run["seed"],
            x_train_val_seq,
            y_train_val_seq,
            run["best_epoch"],
            final_class_weights,
            device,
        )
        for run in model_runs
    ]

    test_probability_runs = []
    test_actuals = None
    for run in final_model_runs:
        probabilities, actuals = predict_probabilities(run["model"], test_loader, device)
        test_probability_runs.append(probabilities)
        test_actuals = actuals
    test_predictions = np.mean(test_probability_runs, axis=0).argmax(axis=1)

    acc = accuracy_score(test_actuals, test_predictions)
    f1_macro = f1_score(test_actuals, test_predictions, average="macro")
    f1_weighted = f1_score(test_actuals, test_predictions, average="weighted")
    mse, sharpe = calc_mse_and_sharpe(
        test_actuals,
        test_predictions,
        test_returns_seq.values,
        long_labels=UP_LABELS,
    )

    print("\n" + "=" * 60)
    print("Transformer 評估結果")
    print("=" * 60)
    print(f"Accuracy       : {acc:.4f}")
    print(f"F1 (Macro)     : {f1_macro:.4f}")
    print(f"F1 (Weighted)  : {f1_weighted:.4f}")
    print(f"MSE            : {mse:.4f}")
    print(f"Sharpe         : {sharpe:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            test_actuals,
            test_predictions,
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(test_actuals, test_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title("Transformer Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    cm_path = OUTPUT_DIR / "transformer_confusion_matrix.png"
    plt.savefig(cm_path, dpi=160)
    plt.close()

    actual_pred_path = OUTPUT_DIR / "transformer_actual_vs_predicted.png"
    plot_actual_vs_predicted(test_actuals, test_predictions, actual_pred_path)

    buy_signal_path = OUTPUT_DIR / "transformer_actual_vs_buy_price.png"
    plot_actual_vs_buy_signal(test_price_seq, test_predictions, buy_signal_path, buy_labels=UP_LABELS)

    result_frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(test_price_seq.index[: len(test_predictions)]).strftime("%Y-%m-%d"),
            "Actual Price": test_price_seq.iloc[: len(test_predictions)].values,
            "Actual Label": test_actuals,
            "Predicted Label": test_predictions,
            "Actual Name": [CLASS_NAMES[label] for label in test_actuals],
            "Predicted Name": [CLASS_NAMES[label] for label in test_predictions],
            "Transformer Buy Price": build_buy_price_series(
                test_price_seq,
                test_predictions,
                buy_labels=UP_LABELS,
            ).values,
        }
    )
    csv_path = OUTPUT_DIR / "daily_transformer_predictions.csv"
    result_frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
    misclassified_frame = result_frame[
        result_frame["Actual Label"] != result_frame["Predicted Label"]
    ].copy()
    misclassified_csv_path = OUTPUT_DIR / "daily_transformer_misclassified_dates.csv"
    misclassified_frame.to_csv(misclassified_csv_path, index=False, encoding="utf-8-sig")

    save_training_state(final_model_runs, final_scaler, x_train_val_seq.shape[2])
    latest_data_date, next_label, next_direction, next_probabilities = predict_latest_from_models(
        final_model_runs,
        final_scaler,
        x_features,
        device,
    )
    print_next_prediction(latest_data_date, next_label, next_direction, next_probabilities)
    print(f"\n已輸出 CSV: {csv_path.resolve()}")
    print(f"已輸出圖檔: {loss_path.resolve()}")
    print(f"已輸出圖檔: {cm_path.resolve()}")
    print(f"已輸出圖檔: {actual_pred_path.resolve()}")
    print(f"已輸出圖檔: {buy_signal_path.resolve()}")


def run_predict():
    OUTPUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, x_features, _, _, _ = prepare_aligned_data()
    scaler, metadata, model_runs = load_training_state(device)
    latest_data_date, next_label, next_direction, next_probabilities = predict_latest_from_models(
        model_runs,
        scaler,
        x_features,
        device,
    )
    print(f"載入 checkpoint: {CHECKPOINT_DIR.resolve()}")
    print(f"模型 seeds: {metadata['seeds']}")
    print_next_prediction(latest_data_date, next_label, next_direction, next_probabilities)


def run_update(update_epochs=UPDATE_EPOCHS, update_window=UPDATE_WINDOW):
    OUTPUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, x_features, x_aligned, y_aligned, _ = prepare_aligned_data()
    scaler, metadata, model_runs = load_training_state(device)

    x_scaled = scaler.transform(x_aligned)
    x_seq, y_seq = create_sequences(x_scaled, y_aligned.values)
    if len(x_seq) == 0:
        raise ValueError("可訓練序列不足，無法增量更新。")

    x_update = x_seq[-update_window:]
    y_update = y_seq[-update_window:]
    class_weights = compute_class_weights(y_update)
    print(
        f"使用最近 {len(x_update)} 筆序列做增量微調，"
        f"epochs={update_epochs}, lr={UPDATE_LR}"
    )
    for run in model_runs:
        fine_tune_model(
            run["model"],
            run["seed"],
            x_update,
            y_update,
            class_weights,
            device,
            epochs=update_epochs,
        )

    save_training_state(model_runs, scaler, metadata["input_dim"])
    latest_data_date, next_label, next_direction, next_probabilities = predict_latest_from_models(
        model_runs,
        scaler,
        x_features,
        device,
    )
    print_next_prediction(latest_data_date, next_label, next_direction, next_probabilities)


def parse_args():
    parser = argparse.ArgumentParser(description="Daily Transformer training/update/predict workflow.")
    parser.add_argument(
        "--mode",
        choices=["train", "update", "predict"],
        default="train",
        help="train: full retrain; update: incremental fine-tune from checkpoint; predict: checkpoint only.",
    )
    parser.add_argument(
        "--update-epochs",
        type=int,
        default=UPDATE_EPOCHS,
        help="Epochs used by --mode update.",
    )
    parser.add_argument(
        "--update-window",
        type=int,
        default=UPDATE_WINDOW,
        help="Number of latest labeled sequences used by --mode update.",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Refresh Yahoo/FRED cache before training, updating, or predicting.",
    )
    return parser.parse_args()


def main():
    global REFRESH_DATA
    args = parse_args()
    REFRESH_DATA = args.refresh_data
    if args.mode == "train":
        run_train()
    elif args.mode == "update":
        run_update(update_epochs=args.update_epochs, update_window=args.update_window)
    elif args.mode == "predict":
        run_predict()
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
