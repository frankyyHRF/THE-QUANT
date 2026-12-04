import gc
import io
import re
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests

# ==============================================================================
# DEFAULT PARQUET / DATA LINK
# ==============================================================================
DEFAULT_DATA_URL = "https://drive.google.com/file/d/1IR5E97VSLsR9B3F_R0oAihl3IRjoIVPn/view?usp=drive_link"

# ==============================================================================
# PAGE CONFIG & INSTITUTIONAL QUANT THEME
# ==============================================================================
st.set_page_config(
    page_title="HRF Quant Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    .stApp {
        background: linear-gradient(180deg, #0b0f17 0%, #0e1420 55%, #090d14 100%);
        color: #e6edf7;
        font-family: 'Inter', sans-serif;
    }
    [data-testid="stSidebar"] {
        background: #0a0e16;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    h1, h2, h3, h4, p, label, span, div {
        font-family: 'Inter', sans-serif;
    }
    code, pre, [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
    }
    .hrf-header {
        background: linear-gradient(135deg, rgba(20, 29, 46, 0.95) 0%, rgba(15, 22, 36, 0.95) 100%);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 16px 22px;
        margin-bottom: 14px;
    }
    .hrf-badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        background: rgba(56, 189, 248, 0.12);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.28);
        margin-right: 6px;
    }
    .hrf-panel-note {
        background: rgba(15, 23, 42, 0.72);
        border-left: 3px solid #38bdf8;
        border-radius: 0 8px 8px 0;
        padding: 10px 14px;
        margin-bottom: 12px;
        color: #cbd5e1;
        font-size: 0.9rem;
    }
    [data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 10px 14px;
    }
    div.stButton > button:first-child {
        background: #1e293b;
        color: #f1f5f9;
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 8px;
        font-weight: 600;
        padding: 0.42rem 0.85rem;
        width: 100%;
    }
    div.stButton > button:first-child:hover {
        background: #273549;
        border-color: #38bdf8;
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hrf-header">
        <span class="hrf-badge">MODEL BY HRF</span>
        <span class="hrf-badge">MODULAR OVERLAY STUDIO</span>
        <span class="hrf-badge">TECHNICAL + STATISTICAL RISK [0–1]</span>
        <h1 style="margin: 8px 0 3px 0; font-size: 1.7rem; color: #f8fafc; font-weight: 700;">HRF Quant Studio</h1>
        <p style="margin: 0; color: #94a3b8; font-size: 0.9rem;">
            Clean multi-layer BTC workspace: select individual fractals, technical indicators, statistical streak & return risk scores, and custom formulas without artificial bar caps.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# SIDEBAR: DATA, TIMEFRAME & UNLIMITED WINDOW CONTROLS
# ==============================================================================
st.sidebar.markdown("### Data & Timeframe")
data_url_input = st.sidebar.text_input(
    "Data Link Override (Optional)",
    value="",
    placeholder="Uses DEFAULT_DATA_URL automatically",
)
active_data_url = data_url_input.strip() if data_url_input.strip() else DEFAULT_DATA_URL.strip()

tf_choice = st.sidebar.selectbox(
    "Timeframe",
    ["1m", "5m", "15m", "1h", "4h", "1day", "1 week", "1month", "quarterly", "annually"],
    index=3,
)

use_all_bars = st.sidebar.checkbox("Show All Loaded Bars", value=False)
chart_window_bars = st.sidebar.slider(
    "Recent Bars Window",
    min_value=50,
    max_value=50000,
    value=1000,
    step=50,
    disabled=use_all_bars,
)

if st.sidebar.button("Clear Cache & Free Memory"):
    st.cache_data.clear()
    gc.collect()
    st.rerun()

status_slot = st.sidebar.empty()


def _slice_window(series_or_df, bars, all_bars=False):
    if all_bars:
        return series_or_df
    return series_or_df.tail(max(10, int(bars)))


# ==============================================================================
# SHARED MATH & REGIME HELPERS
# ==============================================================================
def percentage_return_scale(series):
    arr = np.asarray(series, dtype=np.float32).flatten()
    if arr.size == 0 or arr[0] == 0:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - arr[0]) / arr[0]) * np.float32(100.0)


def get_election_regime(year):
    if year % 4 == 0:
        return "Election Year"
    if year % 4 == 1:
        return "Post-Election"
    if year % 4 == 2:
        return "Midterm Year"
    return "Pre-Election"


def calculate_rolling_correlation(series_a, series_b, lookback_window):
    arr_a = np.asarray(series_a, dtype=np.float32).flatten()
    arr_b = np.asarray(series_b, dtype=np.float32).flatten()
    min_len = min(len(arr_a), len(arr_b))
    if min_len == 0:
        return []
    df_c = pd.DataFrame({"Target_Curve": arr_a[:min_len], "Match_Curve": arr_b[:min_len]})
    df_c["Ret_A"] = df_c["Target_Curve"].pct_change()
    df_c["Ret_C"] = df_c["Match_Curve"].pct_change()
    return df_c["Ret_A"].rolling(window=max(2, int(lookback_window))).corr(df_c["Ret_C"]).fillna(0.0).tolist()


def calculate_hrf_path_drawdown(price_series):
    prices = np.asarray(price_series, dtype=np.float32)
    n = len(prices)
    drawdowns = np.zeros(n, dtype=np.float32)
    if n == 0:
        return drawdowns
    current_local_high = prices[0]
    for i in range(1, n):
        if prices[i] >= current_local_high:
            current_local_high = prices[i]
            drawdowns[i] = 0.0
        else:
            drawdowns[i] = (prices[i] - current_local_high) / current_local_high
    return drawdowns


# ==============================================================================
# DATA LOADER (KRAKEN PUBLIC OHLC + FULL PARQUET / CSV RESAMPLER)
# ==============================================================================
def _extract_gdrive_id(url):
    m = re.search(r"/file/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    m2 = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url)
    if m2:
        return m2.group(1)
    return None


def _open_remote_response(raw_url):
    u = raw_url.strip()
    file_id = _extract_gdrive_id(u)
    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0"}

    if file_id:
        dl_url = f"https://drive.usercontent.google.com/download?export=download&id={file_id}&confirm=t"
        resp = session.get(dl_url, headers=headers, stream=True, timeout=180)
        resp.raise_for_status()
        ct = resp.headers.get("Content-Type", "")
        if "text/html" in ct:
            html_text = resp.text
            action_match = re.search(r'action="([^"]+)"', html_text)
            inputs = dict(re.findall(r'name="([^"]+)"\s+value="([^"]*)"', html_text))
            if action_match and inputs:
                action_url = action_match.group(1).replace("&amp;", "&")
                resp = session.get(action_url, params=inputs, headers=headers, stream=True, timeout=180)
                resp.raise_for_status()
                ct = resp.headers.get("Content-Type", "")
        if "text/html" in ct:
            raise ValueError("Google Drive returned HTML instead of file data. Check link sharing permissions.")
        return resp

    resp = session.get(u, headers=headers, stream=True, timeout=180)
    resp.raise_for_status()
    return resp


def _normalize_ohlcv(df):
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]

    if not isinstance(out.index, pd.DatetimeIndex):
        time_col = next(
            (c for c in ["time", "timestamp", "date", "open_time", "datetime"] if c in out.columns),
            None,
        )
        if time_col is not None:
            ts = out[time_col]
            if pd.api.types.is_numeric_dtype(ts):
                s_vals = pd.to_numeric(ts, errors="coerce")
                max_v = float(s_vals.max()) if not s_vals.dropna().empty else 0.0
                unit = "us" if max_v > 1e14 else ("ms" if max_v > 1e11 else "s")
                idx = pd.to_datetime(s_vals, unit=unit, errors="coerce")
            else:
                idx = pd.to_datetime(ts, errors="coerce")
            out.index = idx
        else:
            out.index = pd.to_datetime(out.index, errors="coerce")
    else:
        out.index = pd.to_datetime(out.index, errors="coerce")

    out.index.name = "time"
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in out.columns:
            if col == "open" and "close" in out.columns:
                out[col] = out["close"]
            elif col in {"high", "low"} and "close" in out.columns:
                out[col] = out["close"]
            else:
                out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)

    out = out[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    out = out[~out.index.isna()].sort_index()
    return out[~out.index.duplicated(keep="last")]


def _resample_ohlcv(df, rule):
    return (
        df.resample(rule)
        .agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        .dropna(subset=["close"])
    )


@st.cache_data(ttl=1800, max_entries=2, show_spinner="Loading & resampling remote BTC archive...")
def _load_remote_file(raw_url, tf_label):
    rule_map = {
        "1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h",
        "1day": "1D", "1 week": "1W", "1month": "1ME", "quarterly": "QE", "annually": "YE",
    }
    rule = rule_map.get(tf_label)
    if not rule:
        return None

    resp = _open_remote_response(raw_url)
    raw_bytes = resp.content
    if not raw_bytes:
        raise ValueError("Remote file returned empty bytes.")

    is_parquet = (
        ".parquet" in raw_url.lower()
        or raw_bytes[:4] == b"PAR1"
        or raw_bytes[-4:] == b"PAR1"
    )

    if is_parquet:
        buf = io.BytesIO(raw_bytes)
        del raw_bytes
        gc.collect()

        raw_df = pd.read_parquet(buf, engine="pyarrow")
        del buf
        gc.collect()

        cleaned = _normalize_ohlcv(raw_df)
        del raw_df
        gc.collect()

        if cleaned.empty:
            return None

        resampled = _resample_ohlcv(cleaned, rule)
        del cleaned
        gc.collect()
        return resampled

    buf = io.BytesIO(raw_bytes)
    del raw_bytes
    gc.collect()

    reader = pd.read_csv(buf, chunksize=50000)
    chunks = []
    for part in reader:
        cleaned = _normalize_ohlcv(part)
        if not cleaned.empty:
            chunks.append(_resample_ohlcv(cleaned, rule))
            del cleaned

    del reader, buf
    gc.collect()

    if not chunks:
        return None

    merged = pd.concat(chunks).sort_index()
    final_df = merged.groupby(level=0).agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
    }).sort_index()
    del chunks, merged
    gc.collect()
    return final_df


@st.cache_data(ttl=120, max_entries=4, show_spinner=False)
def _fetch_kraken_ohlc(tf_label):
    tf_map = {
        "1m": 1, "5m": 5, "15m": 15, "1h": 60,
        "4h": 240, "1day": 1440, "1 week": 10080, "1month": 21600,
        "quarterly": 21600, "annually": 21600,
    }
    k_int = tf_map.get(tf_label, 1440)
    url = f"https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval={k_int}"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    if payload.get("error"):
        raise ValueError(", ".join(payload["error"]))

    result = payload.get("result", {})
    candle_key = next((k for k in result if k != "last"), None)
    if not candle_key or not result[candle_key]:
        return None

    rows = result[candle_key]
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "vwap", "volume", "count"])
    df["time"] = pd.to_datetime(pd.to_numeric(df["ts"], errors="coerce"), unit="s")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    df = df.dropna(subset=["time", "close"]).set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    resample_map = {"1month": "1ME", "quarterly": "QE", "annually": "YE"}
    if tf_label in resample_map:
        df = _resample_ohlcv(df, resample_map[tf_label])

    return df[["open", "high", "low", "close", "volume"]]


def load_btc_data(tf_label, file_url):
    notes = []
    df_live = None
    try:
        df_live = _fetch_kraken_ohlc(tf_label)
        if df_live is not None and not df_live.empty:
            notes.append(f"Kraken ({len(df_live)} bars)")
    except Exception as exc:
        notes.append(f"Kraken note: {exc}")

    if file_url.strip():
        try:
            df_file = _load_remote_file(file_url.strip(), tf_label)
            if df_file is not None and not df_file.empty:
                notes.append(f"Archive ({len(df_file)} bars)")
                if df_live is None or df_live.empty:
                    status_slot.caption("Source: " + " | ".join(notes))
                    return df_file
                older = df_file[df_file.index < df_live.index.min()]
                if not older.empty:
                    combined = pd.concat([older, df_live]).sort_index()
                    merged = combined[~combined.index.duplicated(keep="last")]
                    del older, combined
                    gc.collect()
                    status_slot.caption(f"Source: Archive + Kraken ({len(merged)} bars)")
                    return merged
        except Exception as exc:
            notes.append(f"Archive error: {exc}")

    if notes:
        status_slot.caption("Source: " + " | ".join(notes))
    return df_live


# ==============================================================================
# FRACTAL ENGINE COMPUTE HELPER
# ==============================================================================
def compute_fractal_projection(
    close_series,
    interval_str,
    f_mode,
    target_bars_num,
    forecast_bars_num,
    num_fractals_num,
    gap_bars_num,
    corr_min,
    corr_max,
    mse_min,
    mse_max,
    forward_regime,
    c_filter,
    spec_years_str,
    vol_boost_pct,
    ov_starts_str,
    ov_ends_str,
):
    close_clean = close_series.dropna()
    if len(close_clean) < max(20, target_bars_num + 5):
        return {"error": "Not enough historical bars for fractal matching."}

    t_bars = min(int(target_bars_num), max(5, len(close_clean) - 2))
    target_df = close_clean.iloc[-t_bars:]
    target_scaled = percentage_return_scale(target_df.to_numpy(dtype=np.float32))
    target_norm = target_scaled - np.mean(target_scaled)
    target_std = float(np.std(target_norm))

    if f_mode == "Manual Compare":
        starts = [s.strip() for s in ov_starts_str.split(",") if s.strip()]
        ends = [e.strip() for e in ov_ends_str.split(",") if e.strip()]
        manual_paths = []
        manual_labels = []
        for idx, (st_val, ed_val) in enumerate(zip(starts, ends)):
            try:
                ov_df = close_clean.loc[pd.to_datetime(st_val):pd.to_datetime(ed_val)]
                if len(ov_df) > 0:
                    ov_scaled = percentage_return_scale(ov_df.to_numpy(dtype=np.float32)) * (1.0 + vol_boost_pct / 100.0)
                    manual_paths.append(ov_scaled)
                    manual_labels.append(f"Fractal #{idx+1} [{st_val}]")
            except Exception:
                continue

        if not manual_paths:
            return {"error": "No valid manual date windows matched."}

        max_len = max(len(p) for p in manual_paths)
        padded = [np.pad(p, (0, max_len - len(p)), "edge") if len(p) < max_len else p for p in manual_paths]
        matrix = np.vstack(padded)
        mean_path = np.mean(matrix, axis=0)
        std_path = np.std(matrix, axis=0)
        return {
            "mode": "Manual Compare",
            "target_scaled": target_scaled,
            "target_bars": t_bars,
            "paths": manual_paths,
            "path_labels": manual_labels,
            "mean_path": mean_path,
            "std_path": std_path,
            "matches_summary": [],
        }

    history_pool = close_clean.iloc[:-t_bars].to_numpy(dtype=np.float32)
    history_dates = close_clean.index[:-t_bars]
    win_len = t_bars + int(forecast_bars_num)
    max_search_index = len(history_pool) - win_len
    step_size = 5 if interval_str in {"1m", "5m", "15m"} else (2 if interval_str in {"1h", "4h"} else 1)
    parsed_years = [int(y.strip()) for y in spec_years_str.split(",") if y.strip() and y.strip().lower() != "all"]

    candidates = []
    if max_search_index > 0 and target_std > 1e-12:
        for i in range(0, max_search_index, step_size):
            hist_year = history_dates[i].year
            if hist_year == 2026:
                continue
            if c_filter != "All Cycles" and get_election_regime(hist_year) != c_filter:
                continue
            if parsed_years and hist_year not in parsed_years:
                continue

            window_slice = history_pool[i : i + win_len]
            base_p = window_slice[0]
            if base_p == 0:
                continue

            scaled_full = ((window_slice - base_p) / base_p) * 100.0
            hist_scaled = scaled_full[:t_bars]
            fwd_slice = scaled_full[t_bars:]
            if fwd_slice.size == 0:
                continue

            anchor_val = scaled_full[t_bars - 1]
            fwd_net_change = float(fwd_slice[-1] - anchor_val)

            if forward_regime == "Bullish" and not (fwd_net_change > 0.0):
                continue
            if forward_regime == "Bearish" and not (fwd_net_change < 0.0):
                continue

            mse = float(np.mean((target_scaled - hist_scaled) ** 2))
            if not (mse_min <= mse <= mse_max):
                continue

            h_norm = hist_scaled - np.mean(hist_scaled)
            denom = target_std * float(np.std(h_norm))
            corr = float(np.dot(target_norm, h_norm) / (t_bars * denom)) if denom > 1e-12 else 0.0
            if not (corr_min <= corr <= corr_max):
                continue

            f_tag = "Bullish" if fwd_net_change > 0 else ("Bearish" if fwd_net_change < 0 else "Flat")
            candidates.append((mse, corr, i, i + t_bars, history_dates[i].strftime("%Y-%m-%d %H:%M"), f_tag, fwd_net_change))

    if not candidates:
        return {"error": "No historical fractals matched current filters. Relax Correlation/MSE or Forward Regime."}

    candidates.sort(key=lambda x: x[0])
    unique_matches = []
    for mse_val, corr_val, s_idx, e_idx, d_str, f_tag, fwd_chg in candidates:
        if not any(max(s_idx, es - gap_bars_num) < min(e_idx, ee + gap_bars_num) for _, _, es, ee, _, _, _ in unique_matches):
            unique_matches.append((mse_val, corr_val, s_idx, e_idx, d_str, f_tag, fwd_chg))
        if len(unique_matches) >= int(num_fractals_num):
            break

    all_scaled_paths = []
    matches_summary = []
    path_labels = []
    for idx, (mse_val, corr_val, s_idx, _, d_str, f_tag, fwd_chg) in enumerate(unique_matches):
        raw_full = history_pool[s_idx : s_idx + win_len]
        scaled_full = ((raw_full - raw_full[0]) / raw_full[0]) * 100.0 if raw_full[0] != 0 else np.zeros_like(raw_full)
        boosted = scaled_full * (1.0 + (vol_boost_pct / 100.0))
        all_scaled_paths.append(boosted)
        path_labels.append(f"Fractal #{idx+1} [{f_tag} {fwd_chg:+.1f}%] r={corr_val:.2f} ({d_str})")
        matches_summary.append({
            "Fractal": f"Fractal #{idx+1}",
            "Rank": idx + 1,
            "Start": d_str,
            "Regime": f_tag,
            "Fwd Shift (%)": round(fwd_chg, 2),
            "Corr (r)": round(corr_val, 3),
            "MSE": round(mse_val, 2),
        })

    stacked = np.vstack(all_scaled_paths)
    mean_path = np.mean(stacked, axis=0)
    std_path = np.std(stacked, axis=0)

    return {
        "mode": "Calculate Fractals",
        "target_scaled": target_scaled,
        "target_bars": t_bars,
        "paths": all_scaled_paths,
        "path_labels": path_labels,
        "mean_path": mean_path,
        "std_path": std_path,
        "matches_summary": matches_summary,
    }


# ==============================================================================
# TECHNICAL INDICATORS, MANUAL OVERRIDES, EQUATION ENGINE & [0, 1] RISK SCORE
# ==============================================================================
def compute_all_technical_indicators(df, cfg):
    out = pd.DataFrame(index=df.index)
    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64)
    close = df["close"].astype(np.float64)
    vol = df["volume"].astype(np.float64)
    tp = (high + low + close) / 3.0

    out["Close"] = close
    out["SMA"] = close.rolling(cfg["sma_len"]).mean()
    out["EMA"] = close.ewm(span=cfg["ema_len"], adjust=False).mean()

    w_len = cfg["wma_len"]
    weights = np.arange(1, w_len + 1, dtype=np.float64)
    out["WMA"] = close.rolling(w_len).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)

    half_w = max(1, w_len // 2)
    sqrt_w = max(1, int(np.sqrt(w_len)))
    w_half = np.arange(1, half_w + 1, dtype=np.float64)
    w_full = np.arange(1, w_len + 1, dtype=np.float64)
    w_sqrt = np.arange(1, sqrt_w + 1, dtype=np.float64)
    wma_half = close.rolling(half_w).apply(lambda x: np.dot(x, w_half) / w_half.sum(), raw=True)
    wma_full = close.rolling(w_len).apply(lambda x: np.dot(x, w_full) / w_full.sum(), raw=True)
    out["HMA"] = (2.0 * wma_half - wma_full).rolling(sqrt_w).apply(lambda x: np.dot(x, w_sqrt) / w_sqrt.sum(), raw=True)

    cum_vol = vol.cumsum().replace(0.0, np.nan)
    out["VWAP"] = (tp * vol).cumsum() / cum_vol

    tvwap_w = cfg["tvwap_len"]
    out["T_VWAP"] = (tp * vol).rolling(tvwap_w).sum() / vol.rolling(tvwap_w).sum().replace(0.0, np.nan)

    bb_len = cfg["bb_len"]
    bb_mid = close.rolling(bb_len).mean()
    bb_sd = close.rolling(bb_len).std()
    out["BB_Mid"] = bb_mid
    out["BB_Upper"] = bb_mid + (cfg["bb_std"] * bb_sd)
    out["BB_Lower"] = bb_mid - (cfg["bb_std"] * bb_sd)
    bb_span = (out["BB_Upper"] - out["BB_Lower"]).replace(0.0, np.nan)
    out["BB_PctB"] = ((close - out["BB_Lower"]) / bb_span) * 100.0

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["ATR"] = tr.ewm(alpha=1.0 / cfg["atr_len"], adjust=False).mean()
    out["ATR_Pct"] = (out["ATR"] / close.replace(0.0, np.nan)) * 100.0

    hl2 = (high + low) / 2.0
    mult = cfg["st_mult"]
    upper_b = (hl2 + mult * out["ATR"]).to_numpy(dtype=np.float64)
    lower_b = (hl2 - mult * out["ATR"]).to_numpy(dtype=np.float64)
    c_np = close.to_numpy(dtype=np.float64)
    n = len(c_np)

    st_line = np.full(n, np.nan, dtype=np.float64)
    st_dir = np.ones(n, dtype=np.float64)
    final_upper = upper_b.copy()
    final_lower = lower_b.copy()

    for i in range(1, n):
        if np.isnan(upper_b[i]) or np.isnan(lower_b[i]):
            continue
        if np.isnan(final_upper[i - 1]):
            final_upper[i - 1] = upper_b[i]
        if np.isnan(final_lower[i - 1]):
            final_lower[i - 1] = lower_b[i]

        final_upper[i] = upper_b[i] if (upper_b[i] < final_upper[i - 1] or c_np[i - 1] > final_upper[i - 1]) else final_upper[i - 1]
        final_lower[i] = lower_b[i] if (lower_b[i] > final_lower[i - 1] or c_np[i - 1] < final_lower[i - 1]) else final_lower[i - 1]

        if st_dir[i - 1] == 1:
            if c_np[i] < final_lower[i]:
                st_dir[i] = -1
                st_line[i] = final_upper[i]
            else:
                st_dir[i] = 1
                st_line[i] = final_lower[i]
        else:
            if c_np[i] > final_upper[i]:
                st_dir[i] = 1
                st_line[i] = final_lower[i]
            else:
                st_dir[i] = -1
                st_line[i] = final_upper[i]

    out["SuperTrend"] = st_line
    out["SuperTrend_Dir"] = st_dir

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / cfg["rsi_len"], adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / cfg["rsi_len"], adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["RSI"] = 100.0 - (100.0 / (1.0 + rs))

    ema_f = close.ewm(span=cfg["macd_fast"], adjust=False).mean()
    ema_s = close.ewm(span=cfg["macd_slow"], adjust=False).mean()
    out["MACD"] = ema_f - ema_s
    out["MACD_Signal"] = out["MACD"].ewm(span=cfg["macd_sig"], adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    stoch_len = cfg["stoch_len"]
    low_min = low.rolling(stoch_len).min()
    high_max = high.rolling(stoch_len).max()
    out["Stoch_K"] = ((close - low_min) / (high_max - low_min).replace(0.0, np.nan)) * 100.0
    out["Stoch_D"] = out["Stoch_K"].rolling(3).mean()

    cci_len = cfg["cci_len"]
    tp_sma = tp.rolling(cci_len).mean()
    mad = tp.rolling(cci_len).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    out["CCI"] = (tp - tp_sma) / (0.015 * mad.replace(0.0, np.nan))

    adx_len = cfg["adx_len"]
    up_move = high.diff()
    dn_move = -low.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    tr_s = tr.ewm(alpha=1.0 / adx_len, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / adx_len, adjust=False).mean() / tr_s
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / adx_len, adjust=False).mean() / tr_s
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan))
    out["ADX"] = dx.ewm(alpha=1.0 / adx_len, adjust=False).mean()

    out["ROC"] = close.pct_change(periods=cfg["roc_len"]) * 100.0
    out["OBV"] = (np.sign(close.diff()).fillna(0.0) * vol).cumsum()
    out["Price_vs_SMA_Pct"] = ((close - out["SMA"]) / out["SMA"].replace(0.0, np.nan)) * 100.0
    out["Price_vs_TVWAP_Pct"] = ((close - out["T_VWAP"]) / out["T_VWAP"].replace(0.0, np.nan)) * 100.0
    out["Drawdown_Pct"] = calculate_hrf_path_drawdown(close) * 100.0

    return out


def apply_manual_overrides(df_ind, manual_cols_map, manual_const_val):
    out = df_ind.copy()
    for col_name, manual_val in manual_cols_map.items():
        if col_name in out.columns and manual_val is not None:
            out[col_name] = float(manual_val)
    out["Manual_Constant"] = float(manual_const_val)
    return out


def evaluate_custom_formula(df_ind, formula_str):
    env = {col: df_ind[col].to_numpy(dtype=np.float64) for col in df_ind.columns}
    env.update({
        "np": np,
        "ln": lambda x: np.log(np.where(x > 0, x, np.nan)),
        "log": lambda x: np.log10(np.where(x > 0, x, np.nan)),
        "log10": lambda x: np.log10(np.where(x > 0, x, np.nan)),
        "log1p": lambda x: np.log1p(np.abs(x)),
        "sqrt": lambda x: np.sqrt(np.abs(x)),
        "abs": np.abs,
        "clip": np.clip,
    })
    clean_expr = formula_str.strip().replace("^", "**")
    if not clean_expr:
        raise ValueError("Formula cannot be empty.")
    forbidden = ["__", "import", "exec", "eval", "open(", "os.", "sys.", "lambda"]
    if any(tok in clean_expr.lower() for tok in forbidden):
        raise ValueError("Formula contains disallowed expressions.")
    result = eval(clean_expr, {"__builtins__": {}}, env)
    arr = np.asarray(result, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(len(df_ind), float(arr), dtype=np.float64)
    return pd.Series(arr, index=df_ind.index).replace([np.inf, -np.inf], np.nan)


def normalize_series_0_to_1(series, method="Rolling Min-Max", lookback=200):
    s = pd.Series(series, dtype=np.float64).replace([np.inf, -np.inf], np.nan)
    if s.dropna().nunique() <= 1 and s.notna().any():
        val = float(s.dropna().iloc[-1])
        return pd.Series(np.clip(val, 0.0, 1.0), index=s.index, dtype=np.float64)

    if method == "Rolling Min-Max":
        w = max(10, int(lookback))
        r_min = s.rolling(w, min_periods=max(5, w // 4)).min()
        r_max = s.rolling(w, min_periods=max(5, w // 4)).max()
        denom = (r_max - r_min).replace(0.0, np.nan)
        norm = (s - r_min) / denom
    elif method == "Rolling Z-Score Sigmoid":
        w = max(10, int(lookback))
        r_mean = s.rolling(w, min_periods=max(5, w // 4)).mean()
        r_std = s.rolling(w, min_periods=max(5, w // 4)).std().replace(0.0, np.nan)
        z = ((s - r_mean) / r_std).clip(-10.0, 10.0)
        norm = 1.0 / (1.0 + np.exp(-z))
    else:
        s_min = s.min()
        s_max = s.max()
        denom = (s_max - s_min) if (s_max - s_min) != 0 else np.nan
        norm = (s - s_min) / denom
    return norm.clip(0.0, 1.0)


def compute_distribution_summary(series, round_step=0.01):
    s = pd.Series(series, dtype=np.float64).replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return None
    arr = s.to_numpy(dtype=np.float64)
    step = max(float(round_step), 1e-6)
    rounded = (np.round(arr / step) * step).round(6)
    vc = pd.Series(rounded).value_counts()
    mode_val = float(vc.index[0]) if not vc.empty else float(np.median(arr))
    return {
        "count": int(len(arr)),
        "latest": float(arr[-1]),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "mode": mode_val,
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def classify_market_bias(risk_val):
    if np.isnan(risk_val):
        return "Insufficient Data"
    if risk_val >= 0.80:
        return "Overheated / High Risk (Bearish Reversal Watch)"
    if risk_val >= 0.60:
        return "Bullish Momentum / Elevated Risk Zone"
    if risk_val >= 0.40:
        return "Neutral / Balanced Regime"
    if risk_val >= 0.20:
        return "Cool / Accumulation Bias Zone"
    return "Deep Oversold / Low Risk (Bullish Reversal Watch)"


# ==============================================================================
# STATISTICAL ENGINE, STATISTICAL RISK SCORE [0, 1], STREAKS, CLOCK & MAGNETS
# ==============================================================================
def compute_statistical_risk_series(
    df,
    norm_method="Rolling Min-Max",
    lookback=200,
    roll_w=14,
    streak_n=5,
    fwd_horizon=7,
    clock_hour=21,
    price_level=60000.0,
    tol_pct=0.5,
):
    work = df.dropna(subset=["open", "high", "low", "close"]).copy()
    idx = work.index
    n = len(work)
    if n < 5:
        empty_df = pd.DataFrame(index=idx)
        return {
            "components_norm": empty_df,
            "instant_risk": pd.Series(np.nan, index=idx),
            "rolling_risk": pd.Series(np.nan, index=idx),
            "median_risk": pd.Series(np.nan, index=idx),
            "mode_risk": pd.Series(np.nan, index=idx),
        }

    opens = work["open"].to_numpy(dtype=np.float64)
    closes = work["close"].to_numpy(dtype=np.float64)
    highs = work["high"].to_numpy(dtype=np.float64)
    lows = work["low"].to_numpy(dtype=np.float64)

    ret_pct = pd.Series(closes, index=idx).pct_change() * 100.0
    roll_ret_mean = ret_pct.rolling(max(2, int(roll_w)), min_periods=1).mean()
    roll_ret_vol = ret_pct.rolling(max(2, int(roll_w)), min_periods=1).std().replace(0.0, np.nan)
    ret_z = ((ret_pct - roll_ret_mean) / roll_ret_vol).clip(-5.0, 5.0)

    dirs = np.where(closes > opens, 1, np.where(closes < opens, -1, 0))
    signed_streak = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if i == 0 or dirs[i] == 0:
            signed_streak[i] = float(dirs[i])
        elif dirs[i] == dirs[i - 1]:
            signed_streak[i] = signed_streak[i - 1] + float(dirs[i])
        else:
            signed_streak[i] = float(dirs[i])

    # Streak exhaustion / reversal pressure: long bull streak increases reversal risk toward 1, long bear streak lowers toward 0
    s_cap = max(1.0, float(streak_n))
    streak_pressure = pd.Series(np.clip(signed_streak / s_cap, -2.0, 2.0), index=idx)

    # Historical forward bias score based on current streak direction
    h_len = max(1, int(fwd_horizon))
    fwd_bias_series = np.zeros(n, dtype=np.float64)
    if n > h_len + 2:
        fwd_rets = ((closes[h_len:] - closes[:-h_len]) / np.where(closes[:-h_len] == 0, np.nan, closes[:-h_len])) * 100.0
        for i in range(n - h_len):
            cur_s = signed_streak[i]
            if cur_s >= s_cap:
                mask = (signed_streak[: n - h_len] >= s_cap) & ~np.isnan(fwd_rets)
                if np.any(mask):
                    fwd_bias_series[i] = float(np.mean(fwd_rets[mask]))
            elif cur_s <= -s_cap:
                mask = (signed_streak[: n - h_len] <= -s_cap) & ~np.isnan(fwd_rets)
                if np.any(mask):
                    fwd_bias_series[i] = float(np.mean(fwd_rets[mask]))
        if n - h_len > 0:
            fwd_bias_series[n - h_len :] = fwd_bias_series[n - h_len - 1]

    dd_pct = pd.Series(calculate_hrf_path_drawdown(closes) * 100.0, index=idx)
    # Drawdown near 0% = higher risk (1.0), deep drawdown = lower risk (0.0)
    dd_risk_raw = dd_pct

    hour_ret = pd.Series(np.nan, index=idx, dtype=np.float64)
    if isinstance(idx, pd.DatetimeIndex):
        hr_mask = idx.hour == int(clock_hour)
        if np.any(hr_mask):
            hour_ret.loc[hr_mask] = ret_pct.loc[hr_mask]
            hour_ret = hour_ret.ffill()

    lvl = float(price_level)
    band = max(lvl * (float(tol_pct) / 100.0), 1e-6)
    dist_magnet_pct = pd.Series(((closes - lvl) / band), index=idx).clip(-10.0, 10.0)

    raw_stat_components = pd.DataFrame({
        "Return_Z": ret_z,
        "Rolling_Return": roll_ret_mean,
        "Streak_Pressure": streak_pressure,
        "Streak_Fwd_Bias": pd.Series(fwd_bias_series, index=idx),
        "Drawdown_Position": dd_risk_raw,
        "Clock_Hour_Ret": hour_ret.fillna(0.0),
        "Magnet_Distance": dist_magnet_pct,
    }, index=idx)

    norm_df = pd.DataFrame(index=idx)
    for col in raw_stat_components.columns:
        norm_df[col] = normalize_series_0_to_1(raw_stat_components[col], method=norm_method, lookback=int(lookback))

    instant_risk = norm_df.mean(axis=1)
    rolling_risk = instant_risk.rolling(max(2, int(roll_w)), min_periods=1).mean()
    median_risk = norm_df.median(axis=1)
    mode_risk = norm_df.round(2).mode(axis=1)[0]

    return {
        "raw_components": raw_stat_components,
        "components_norm": norm_df,
        "instant_risk": instant_risk,
        "rolling_risk": rolling_risk,
        "median_risk": median_risk,
        "mode_risk": mode_risk,
    }


def compute_return_stats(close_series, bins=45, round_step=0.1):
    s = pd.Series(close_series).dropna().astype(np.float64)
    pct_ret = s.pct_change().dropna() * 100.0
    if pct_ret.empty:
        return None
    arr = pct_ret.to_numpy(dtype=np.float64)
    mean_v = float(np.mean(arr))
    median_v = float(np.median(arr))
    std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

    if std_v > 1e-12 and len(arr) > 2:
        z = (arr - mean_v) / std_v
        skew_v = float(np.mean(z ** 3))
        kurt_v = float(np.mean(z ** 4) - 3.0)
    else:
        skew_v = 0.0
        kurt_v = 0.0

    step = max(float(round_step), 1e-4)
    rounded = (np.round(arr / step) * step).round(4)
    mode_vc = pd.Series(rounded).value_counts()
    r_mode = float(mode_vc.index[0]) if not mode_vc.empty else median_v

    counts, edges = np.histogram(arr, bins=int(bins))
    best_idx = int(np.argmax(counts))
    h_mode = float(0.5 * (edges[best_idx] + edges[best_idx + 1]))

    return {
        "pct_ret": pct_ret,
        "count": int(len(arr)),
        "mean": mean_v,
        "median": median_v,
        "rounded_mode": r_mode,
        "hist_mode": h_mode,
        "std": std_v,
        "skew": skew_v,
        "kurtosis": kurt_v,
        "bull_pct": float(np.mean(arr > 0) * 100.0),
        "bear_pct": float(np.mean(arr < 0) * 100.0),
    }


def analyze_candle_streaks_and_forward_bias(df, target_streak_len=5, fwd_horizon=7):
    work = df.dropna(subset=["open", "close"]).copy()
    n = len(work)
    h_len = max(1, int(fwd_horizon))
    t_len = max(1, int(target_streak_len))
    if n < t_len + h_len + 2:
        return None

    opens = work["open"].to_numpy(dtype=np.float64)
    closes = work["close"].to_numpy(dtype=np.float64)
    dirs = np.where(closes > opens, 1, np.where(closes < opens, -1, 0))

    runs = []
    start_i = 0
    for i in range(1, n):
        if dirs[i] != dirs[i - 1]:
            runs.append((dirs[start_i], start_i, i - 1, i - start_i))
            start_i = i
    runs.append((dirs[start_i], start_i, n - 1, n - start_i))

    bull_lengths = [r[3] for r in runs if r[0] == 1]
    bear_lengths = [r[3] for r in runs if r[0] == -1]

    max_check = max(8, t_len)
    summary_rows = []
    for k in range(1, max_check + 1):
        bull_fwd_rets = []
        bull_next_red = 0
        bear_fwd_rets = []
        bear_next_green = 0

        for r_dir, _, end_idx, r_len in runs:
            after_idx = end_idx + 1
            fwd_end = end_idx + h_len
            if after_idx >= n or fwd_end >= n:
                continue
            fwd_pct = ((closes[fwd_end] - closes[end_idx]) / closes[end_idx]) * 100.0
            next_dir = dirs[after_idx]

            if r_dir == 1 and r_len >= k:
                bull_fwd_rets.append(fwd_pct)
                if next_dir == -1:
                    bull_next_red += 1
            elif r_dir == -1 and r_len >= k:
                bear_fwd_rets.append(fwd_pct)
                if next_dir == 1:
                    bear_next_green += 1

        b_tot = len(bull_fwd_rets)
        d_tot = len(bear_fwd_rets)
        summary_rows.append({
            "Streak (>=N)": k,
            "Bull Runs": b_tot,
            "Next Red %": round((bull_next_red / b_tot) * 100.0, 1) if b_tot else 0.0,
            f"Avg +{h_len}b After Bull (%)": round(float(np.mean(bull_fwd_rets)), 3) if b_tot else 0.0,
            "Bear Runs": d_tot,
            "Next Green %": round((bear_next_green / d_tot) * 100.0, 1) if d_tot else 0.0,
            f"Avg +{h_len}b After Bear (%)": round(float(np.mean(bear_fwd_rets)), 3) if d_tot else 0.0,
        })

    def _bias_stats(req_dir, exact=False):
        fwd_list = []
        up_c = 0
        dn_c = 0
        for r_dir, _, end_idx, r_len in runs:
            fwd_end = end_idx + h_len
            if r_dir != req_dir or fwd_end >= n:
                continue
            cond = (r_len == t_len) if exact else (r_len >= t_len)
            if cond:
                chg = ((closes[fwd_end] - closes[end_idx]) / closes[end_idx]) * 100.0
                fwd_list.append(chg)
                if chg > 0:
                    up_c += 1
                elif chg < 0:
                    dn_c += 1
        cnt = len(fwd_list)
        avg_c = float(np.mean(fwd_list)) if cnt else 0.0
        bias = "Bullish Bias" if avg_c > 0.05 else ("Bearish Bias" if avg_c < -0.05 else "Neutral / Mixed")
        return {
            "n": cnt,
            "avg_pct": avg_c,
            "up_rate": (up_c / cnt) * 100.0 if cnt else 0.0,
            "dn_rate": (dn_c / cnt) * 100.0 if cnt else 0.0,
            "bias": bias,
        }

    curr_dir = int(dirs[-1])
    curr_len = 1
    for i in range(n - 2, -1, -1):
        if dirs[i] == curr_dir and curr_dir != 0:
            curr_len += 1
        else:
            break
    curr_label = "Bullish" if curr_dir == 1 else ("Bearish" if curr_dir == -1 else "Flat")

    return {
        "max_bull_streak": int(max(bull_lengths)) if bull_lengths else 0,
        "avg_bull_streak": round(float(np.mean(bull_lengths)), 2) if bull_lengths else 0.0,
        "max_bear_streak": int(max(bear_lengths)) if bear_lengths else 0,
        "avg_bear_streak": round(float(np.mean(bear_lengths)), 2) if bear_lengths else 0.0,
        "curr_streak_text": f"{curr_len} {curr_label}",
        "bull_ge_bias": _bias_stats(1, exact=False),
        "bear_ge_bias": _bias_stats(-1, exact=False),
        "bull_exact_bias": _bias_stats(1, exact=True),
        "bear_exact_bias": _bias_stats(-1, exact=True),
        "table_df": pd.DataFrame(summary_rows),
    }


def _to_dt_index(series_or_idx):
    dt_s = pd.to_datetime(series_or_idx, errors="coerce")
    if isinstance(dt_s, pd.Series):
        dt_s = dt_s.dropna()
        return pd.DatetimeIndex(dt_s.to_numpy())
    return pd.DatetimeIndex(dt_s).dropna()


def analyze_clock_and_pivots(df, target_hour=21, pivot_win=5):
    work = df.dropna(subset=["high", "low", "close"]).copy()
    if work.empty or not isinstance(work.index, pd.DatetimeIndex):
        return None

    work["ret_pct"] = work["close"].pct_change() * 100.0
    work["hour"] = work.index.hour
    work["minute"] = work.index.minute
    work["dow"] = work.index.day_name()
    work["day_key"] = work.index.date

    daily_top_raw = work.groupby("day_key", sort=False)["high"].idxmax().dropna()
    daily_bot_raw = work.groupby("day_key", sort=False)["low"].idxmin().dropna()
    daily_top_idx = _to_dt_index(daily_top_raw)
    daily_bot_idx = _to_dt_index(daily_bot_raw)

    w_s = max(2, int(pivot_win))
    w_m = max(4, int(pivot_win) * 2)
    w_l = max(8, int(pivot_win) * 4)

    def _fast_pivots(win):
        size = 2 * win + 1
        h_s = work["high"]
        l_s = work["low"]
        ph_mask = (h_s == h_s.rolling(size, center=True).max()) & h_s.notna()
        pl_mask = (l_s == l_s.rolling(size, center=True).min()) & l_s.notna()
        return _to_dt_index(work.index[ph_mask.to_numpy(dtype=bool)]), _to_dt_index(work.index[pl_mask.to_numpy(dtype=bool)])

    sh_i, sl_i = _fast_pivots(w_s)
    mh_i, ml_i = _fast_pivots(w_m)
    lh_i, ll_i = _fast_pivots(w_l)

    hr_sub = work[work["hour"] == int(target_hour)]["ret_pct"].dropna()
    hr_info = None
    if not hr_sub.empty:
        arr = hr_sub.to_numpy(dtype=np.float64)
        mode_vc = pd.Series(np.round(arr, 2)).value_counts()
        d_top_n = int((daily_top_idx.hour == int(target_hour)).sum()) if len(daily_top_idx) else 0
        d_bot_n = int((daily_bot_idx.hour == int(target_hour)).sum()) if len(daily_bot_idx) else 0
        s_piv_n = int((sh_i.hour == int(target_hour)).sum() + (sl_i.hour == int(target_hour)).sum())

        if d_top_n > d_bot_n * 1.15:
            role = "Top Maker Lean"
        elif d_bot_n > d_top_n * 1.15:
            role = "Bottom Maker Lean"
        else:
            role = "Pivot / Balanced"

        hr_info = {
            "hour": int(target_hour),
            "n_bars": int(len(arr)),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "mode": float(mode_vc.index[0]) if not mode_vc.empty else float(np.median(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "bull_pct": float(np.mean(arr > 0) * 100.0),
            "bear_pct": float(np.mean(arr < 0) * 100.0),
            "daily_tops": d_top_n,
            "daily_bots": d_bot_n,
            "short_pivots": s_piv_n,
            "role": role,
        }

    def _fmt_top(idx_obj, attr, k=3):
        if len(idx_obj) == 0:
            return "N/A"
        vc = pd.Series(getattr(idx_obj, attr)).value_counts().head(k)
        return ", ".join([f"{idx_k} ({cnt_v})" for idx_k, cnt_v in vc.items()])

    rows = [
        {
            "Window": f"Short (±{w_s}b)",
            "Top Hours": _fmt_top(sh_i, "hour"),
            "Bottom Hours": _fmt_top(sl_i, "hour"),
            "Top Minutes": _fmt_top(sh_i, "minute"),
            "Bottom Minutes": _fmt_top(sl_i, "minute"),
            "Top Days": _fmt_top(sh_i, "day_name", 2),
        },
        {
            "Window": f"Mid (±{w_m}b)",
            "Top Hours": _fmt_top(mh_i, "hour"),
            "Bottom Hours": _fmt_top(ml_i, "hour"),
            "Top Minutes": _fmt_top(mh_i, "minute"),
            "Bottom Minutes": _fmt_top(ml_i, "minute"),
            "Top Days": _fmt_top(mh_i, "day_name", 2),
        },
        {
            "Window": f"Long (±{w_l}b)",
            "Top Hours": _fmt_top(lh_i, "hour"),
            "Bottom Hours": _fmt_top(ll_i, "hour"),
            "Top Minutes": _fmt_top(lh_i, "minute"),
            "Bottom Minutes": _fmt_top(ll_i, "minute"),
            "Top Days": _fmt_top(lh_i, "day_name", 2),
        },
        {
            "Window": "Daily High/Low",
            "Top Hours": _fmt_top(daily_top_idx, "hour"),
            "Bottom Hours": _fmt_top(daily_bot_idx, "hour"),
            "Top Minutes": _fmt_top(daily_top_idx, "minute"),
            "Bottom Minutes": _fmt_top(daily_bot_idx, "minute"),
            "Top Days": _fmt_top(daily_top_idx, "day_name", 2),
        },
    ]

    return {"hr_info": hr_info, "rank_df": pd.DataFrame(rows)}


def _fib_up_to(max_n):
    seq = [1, 1]
    while seq[-1] + seq[-2] <= max_n:
        seq.append(seq[-1] + seq[-2])
    return seq


def _lucas_up_to(max_n):
    seq = [2, 1]
    while seq[-1] + seq[-2] <= max_n:
        seq.append(seq[-1] + seq[-2])
    return seq


def evaluate_number_series(close_series, model_name="Fibonacci"):
    arr = np.asarray(close_series, dtype=np.float64)
    n = len(arr)
    if n < 10:
        return pd.DataFrame()

    limit = min(144, n // 2)
    if model_name == "Fibonacci":
        lags = [x for x in _fib_up_to(limit) if 1 <= x < n]
    elif model_name == "Lucas":
        lags = [x for x in _lucas_up_to(limit) if 1 <= x < n]
    else:
        lags = [x for x in range(2, limit + 1) if all(x % d != 0 for d in range(2, int(x ** 0.5) + 1))]

    out_rows = []
    for lag in lags:
        chg = ((arr[lag:] - arr[:-lag]) / np.where(arr[:-lag] == 0, np.nan, arr[:-lag])) * 100.0
        chg = chg[~np.isnan(chg)]
        if len(chg) == 0:
            continue
        out_rows.append({
            "Lag Step": f"+{lag} bars ({model_name})",
            "Samples (n)": int(len(chg)),
            "Positive %": round(float(np.mean(chg > 0) * 100.0), 2),
            "Mean Shift (%)": round(float(np.mean(chg)), 3),
            "Median Shift (%)": round(float(np.median(chg)), 3),
            "Std Dev (%)": round(float(np.std(chg, ddof=1)), 3) if len(chg) > 1 else 0.0,
        })
    return pd.DataFrame(out_rows)


def analyze_price_level_magnet(df, price_level, tol_pct=0.5, pivot_win=3):
    work = df.dropna(subset=["high", "low", "close"]).copy()
    if work.empty or price_level <= 0:
        return None

    lvl = float(price_level)
    half_band = lvl * (float(tol_pct) / 100.0)
    low_b = lvl - half_band
    high_b = lvl + half_band

    highs = work["high"].to_numpy(dtype=np.float64)
    lows = work["low"].to_numpy(dtype=np.float64)
    closes = work["close"].to_numpy(dtype=np.float64)
    n = len(work)

    tagged = (highs >= low_b) & (lows <= high_b)
    closed_in_band = (closes >= low_b) & (closes <= high_b)
    crossings = int(np.sum((closes[:-1] > lvl) != (closes[1:] > lvl))) if n > 1 else 0

    pw = max(1, int(pivot_win))
    size = 2 * pw + 1
    piv_mask = (
        (work["high"] == work["high"].rolling(size, center=True).max())
        | (work["low"] == work["low"].rolling(size, center=True).min())
    ).fillna(False).to_numpy(dtype=bool)

    piv_tags = int(np.sum(tagged & piv_mask))

    sup_bounces = 0
    res_rejects = 0
    for i in range(n - 1):
        if not tagged[i]:
            continue
        if lows[i] <= lvl and closes[i + 1] > closes[i]:
            sup_bounces += 1
        if highs[i] >= lvl and closes[i + 1] < closes[i]:
            res_rejects += 1

    tag_n = int(np.sum(tagged))
    close_n = int(np.sum(closed_in_band))
    magnet_pct = (tag_n / n) * 100.0 if n > 0 else 0.0

    pool = np.concatenate([closes, highs[piv_mask], lows[piv_mask]])
    pool = pool[pool > 0]
    magnet_table = []
    if pool.size > 0:
        step = max(float(np.median(pool)) * (float(tol_pct) / 100.0) * 2.0, 1.0)
        vc = pd.Series(np.round(pool / step) * step).value_counts().head(8)
        for p_val, _ in vc.items():
            pf = float(p_val)
            hb = pf * (float(tol_pct) / 100.0)
            t_c = int(np.sum((highs >= pf - hb) & (lows <= pf + hb)))
            c_c = int(np.sum((closes >= pf - hb) & (closes <= pf + hb)))
            magnet_table.append({
                "Magnet ($)": round(pf, 2),
                "Band": f"±{tol_pct:.2f}%",
                "Tags": t_c,
                "Closes": c_c,
                "Tag Rate (%)": round((t_c / n) * 100.0, 2),
            })

    return {
        "lvl": lvl,
        "low_b": low_b,
        "high_b": high_b,
        "n": n,
        "tag_n": tag_n,
        "close_n": close_n,
        "crossings": crossings,
        "piv_tags": piv_tags,
        "sup_bounces": sup_bounces,
        "res_rejects": res_rejects,
        "magnet_pct": magnet_pct,
        "tagged": tagged,
        "magnet_df": pd.DataFrame(magnet_table),
    }


# ==============================================================================
# LOAD DATA & PRECOMPUTE INDICATORS + MANUAL VALUE OVERRIDES
# ==============================================================================
df_btc = load_btc_data(tf_choice, active_data_url)
if df_btc is None or df_btc.empty:
    st.error("Unable to load Bitcoin OHLCV data. Check your internet connection or data link.")
    st.stop()

with st.sidebar.expander("Indicator Lengths (Manual)", expanded=False):
    p1, p2 = st.columns(2)
    with p1:
        sma_len = st.number_input("SMA", min_value=2, max_value=500, value=20, step=1)
        ema_len = st.number_input("EMA", min_value=2, max_value=500, value=50, step=1)
        wma_len = st.number_input("WMA / HMA", min_value=2, max_value=500, value=20, step=1)
        tvwap_len = st.number_input("T-VWAP", min_value=2, max_value=500, value=24, step=1)
        bb_len = st.number_input("BB Period", min_value=2, max_value=200, value=20, step=1)
        bb_std = st.number_input("BB Std", min_value=0.5, max_value=5.0, value=2.0, step=0.1)
    with p2:
        rsi_len = st.number_input("RSI", min_value=2, max_value=200, value=14, step=1)
        atr_len = st.number_input("ATR", min_value=2, max_value=200, value=14, step=1)
        st_mult = st.number_input("SuperTrend Mult", min_value=0.5, max_value=10.0, value=3.0, step=0.1)
        macd_fast = st.number_input("MACD Fast", min_value=2, max_value=100, value=12, step=1)
        macd_slow = st.number_input("MACD Slow", min_value=3, max_value=200, value=26, step=1)
        macd_sig = st.number_input("MACD Signal", min_value=2, max_value=100, value=9, step=1)

    p3, p4 = st.columns(2)
    with p3:
        stoch_len = st.number_input("Stochastic", min_value=2, max_value=200, value=14, step=1)
        cci_len = st.number_input("CCI", min_value=2, max_value=200, value=20, step=1)
    with p4:
        adx_len = st.number_input("ADX", min_value=2, max_value=200, value=14, step=1)
        roc_len = st.number_input("ROC", min_value=1, max_value=200, value=12, step=1)

with st.sidebar.expander("Manual Indicator Value Overrides", expanded=False):
    st.caption("Pick indicators to assign a fixed manual value or use `Manual_Constant` in formulas.")
    override_cols_pick = st.multiselect(
        "Override Indicators Manually",
        options=["RSI", "T_VWAP", "VWAP", "SuperTrend", "SMA", "EMA", "ATR_Pct", "BB_PctB", "Stoch_K", "CCI", "ADX", "ROC"],
        default=[],
    )
    manual_overrides_map = {}
    for o_col in override_cols_pick:
        manual_overrides_map[o_col] = st.number_input(
            f"Manual Value for {o_col}",
            value=0.0,
            step=0.5,
            format="%.4f",
            key=f"man_val_{o_col}",
        )
    manual_const_input = st.number_input("Manual Constant (`Manual_Constant`)", value=1.0, step=0.1, format="%.4f")

ind_cfg = {
    "sma_len": int(sma_len), "ema_len": int(ema_len), "wma_len": int(wma_len),
    "tvwap_len": int(tvwap_len), "bb_len": int(bb_len), "bb_std": float(bb_std),
    "rsi_len": int(rsi_len), "atr_len": int(atr_len), "st_mult": float(st_mult),
    "macd_fast": int(macd_fast), "macd_slow": int(macd_slow), "macd_sig": int(macd_sig),
    "stoch_len": int(stoch_len), "cci_len": int(cci_len), "adx_len": int(adx_len),
    "roc_len": int(roc_len),
}

df_ind_raw = compute_all_technical_indicators(df_btc, ind_cfg)
df_ind = apply_manual_overrides(df_ind_raw, manual_overrides_map, manual_const_input)
all_ind_cols = list(df_ind.columns)
close_btc = df_btc["close"].dropna()

# Precompute Statistical Risk series so Stats tab and All-In-One share identical logic
stat_risk_pack = compute_statistical_risk_series(
    df_btc,
    norm_method="Rolling Min-Max",
    lookback=200,
    roll_w=14,
    streak_n=5,
    fwd_horizon=7,
    clock_hour=21,
    price_level=float(close_btc.iloc[-1]) if not close_btc.empty else 60000.0,
    tol_pct=0.5,
)

# Top snapshot bar
snap1, snap2, snap3, snap4, snap5 = st.columns(5)
snap1.metric("BTC Latest Close", f"${float(close_btc.iloc[-1]):,.2f}")
snap2.metric("Loaded Bars", f"{len(df_btc):,} ({tf_choice})")
snap3.metric("RSI (Latest)", f"{float(df_ind['RSI'].iloc[-1]):.1f}" if pd.notna(df_ind["RSI"].iloc[-1]) else "N/A")
snap4.metric("T-VWAP", f"${float(df_ind['T_VWAP'].iloc[-1]):,.2f}" if pd.notna(df_ind["T_VWAP"].iloc[-1]) else "N/A")
latest_sr_snap = float(stat_risk_pack["rolling_risk"].iloc[-1]) if pd.notna(stat_risk_pack["rolling_risk"].iloc[-1]) else np.nan
snap5.metric("Stat Risk Roll [0–1]", f"{latest_sr_snap:.3f}" if pd.notna(latest_sr_snap) else "N/A")

# ==============================================================================
# MAIN WORKSPACE TABS
# ==============================================================================
tab_all_in_one, tab_fractals, tab_stats, tab_technicals = st.tabs([
    "All-In-One Builder",
    "Fractal Engine",
    "Statistics & Risk",
    "Technicals & Risk",
])

# ------------------------------------------------------------------------------
# TAB 1: MODULAR ALL-IN-ONE OVERLAY BUILDER (USER-CHOSEN LAYERS & FRACTALS)
# ------------------------------------------------------------------------------
with tab_all_in_one:
    st.markdown(
        """
        <div class="hrf-panel-note">
            <strong>Modular All-In-One Builder:</strong> Starts with <strong>BTC Price</strong> and overlays <strong>only</strong> what you pick—select specific matched fractals (not just a mean), price indicators, Technical Risk [0–1], Statistical Risk [0–1], and custom formulas.
        </div>
        """,
        unsafe_allow_html=True,
    )

    b1, b2, b3 = st.columns(3)
    with b1:
        price_overlays = st.multiselect(
            "1. Price-Scale Indicators (Optional)",
            options=["SMA", "EMA", "WMA", "HMA", "T_VWAP", "VWAP", "SuperTrend", "BB_Upper", "BB_Lower"],
            default=[],
        )
        show_price_roll = st.checkbox("Add Price Rolling Average", value=False)
    with b2:
        roll_w_all = st.number_input("2. Rolling Window (Bars)", min_value=2, max_value=500, value=14, step=1)
        norm_method_all = st.selectbox(
            "3. Risk Normalization [0–1]",
            ["Rolling Min-Max", "Rolling Z-Score Sigmoid", "Full-History Min-Max"],
            index=0,
        )
    with b3:
        add_tech_risk = st.checkbox("Add Technical Risk Score [0–1]", value=True)
        add_stat_risk = st.checkbox("Add Statistical Risk Score [0–1]", value=True)
        add_custom_eq = st.checkbox("Add Custom Formula Panel", value=False)

    f_col_a, f_col_b, f_col_c = st.columns(3)
    with f_col_a:
        add_fractals_layer = st.checkbox("Add Individual Fractals Layer", value=False)
        f_count_all = st.number_input("Fractal Candidates Pool", min_value=1, max_value=15, value=5, step=1, disabled=not add_fractals_layer)
    with f_col_b:
        f_target_all = st.number_input("Fractal Target Bars", min_value=5, max_value=300, value=30, step=1, disabled=not add_fractals_layer)
        f_fwd_all = st.number_input("Fractal Forward Bars", min_value=1, max_value=200, value=15, step=1, disabled=not add_fractals_layer)
    with f_col_c:
        f_include_mean = st.checkbox("Also Plot Fractal Mean Line", value=False, disabled=not add_fractals_layer)
        f_regime_all = st.selectbox("Fractal Forward Filter", ["All", "Bullish", "Bearish"], index=0, disabled=not add_fractals_layer)

    selected_fractal_labels = []
    frac_all_data = None
    if add_fractals_layer:
        frac_all_data = compute_fractal_projection(
            close_series=close_btc,
            interval_str=tf_choice,
            f_mode="Calculate Fractals",
            target_bars_num=int(f_target_all),
            forecast_bars_num=int(f_fwd_all),
            num_fractals_num=int(f_count_all),
            gap_bars_num=15,
            corr_min=0.20,
            corr_max=1.0,
            mse_min=0.0,
            mse_max=150.0,
            forward_regime=f_regime_all,
            c_filter="All Cycles",
            spec_years_str="all",
            vol_boost_pct=0.0,
            ov_starts_str="",
            ov_ends_str="",
        )
        if "error" in frac_all_data:
            st.caption(f"Fractal note: {frac_all_data['error']}")
            frac_all_data = None
        else:
            avail_f = frac_all_data["path_labels"]
            selected_fractal_labels = st.multiselect(
                "Pick Exact Fractals to Overlay (Choose any or all)",
                options=avail_f,
                default=avail_f[: min(2, len(avail_f))],
            )

    custom_formula_all = "(ln(Close / T_VWAP) * 100) + (RSI / 25) - (ATR_Pct)"
    if add_custom_eq:
        custom_formula_all = st.text_input(
            "Custom Formula (+, -, *, /, ^, ln, log10, sqrt, abs)",
            value=custom_formula_all,
        )

    # Compute optional layers cleanly
    tech_risk_roll = None
    if add_tech_risk:
        t_cols = [c for c in ["RSI", "BB_PctB", "Stoch_K", "CCI", "ROC", "Price_vs_TVWAP_Pct"] if c in df_ind.columns]
        t_df = pd.DataFrame({c: normalize_series_0_to_1(df_ind[c], method=norm_method_all, lookback=200) for c in t_cols}, index=df_ind.index)
        tech_risk_roll = t_df.mean(axis=1).rolling(int(roll_w_all), min_periods=1).mean()

    stat_risk_roll = None
    if add_stat_risk:
        sr_custom = compute_statistical_risk_series(
            df_btc,
            norm_method=norm_method_all,
            lookback=200,
            roll_w=int(roll_w_all),
            streak_n=5,
            fwd_horizon=7,
            clock_hour=21,
            price_level=float(close_btc.iloc[-1]) if not close_btc.empty else 60000.0,
            tol_pct=0.5,
        )
        stat_risk_roll = sr_custom["rolling_risk"]

    custom_series_all = None
    if add_custom_eq:
        try:
            custom_series_all = evaluate_custom_formula(df_ind, custom_formula_all)
        except Exception as err_eq:
            st.error(f"Formula error: {err_eq}")

    # Build subplot list dynamically based strictly on what user enabled
    panels = ["BTC Price"]
    if add_tech_risk or add_stat_risk:
        panels.append("Risk Scores [0–1]")
    if add_custom_eq and custom_series_all is not None:
        panels.append("Custom Formula")
    if add_fractals_layer and frac_all_data is not None and (selected_fractal_labels or f_include_mean):
        panels.append("Selected Fractals (%)")

    n_p = len(panels)
    heights = [0.52] + [round(0.48 / (n_p - 1), 3)] * (n_p - 1) if n_p > 1 else [1.0]

    fig_all = make_subplots(
        rows=n_p,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.07,
        row_heights=heights,
        subplot_titles=panels,
    )

    df_win = _slice_window(df_ind, chart_window_bars, use_all_bars)
    fig_all.add_trace(
        go.Scatter(x=df_win.index, y=df_win["Close"], name="BTC Close", line=dict(color="#38bdf8", width=2.0)),
        row=1, col=1,
    )

    if show_price_roll:
        p_roll = _slice_window(df_ind["Close"].rolling(int(roll_w_all), min_periods=1).mean(), chart_window_bars, use_all_bars)
        fig_all.add_trace(
            go.Scatter(x=p_roll.index, y=p_roll, name=f"Price Roll ({int(roll_w_all)})", line=dict(color="#fbbf24", width=1.4, dash="dash")),
            row=1, col=1,
        )

    ov_palette = ["#a78bfa", "#34d399", "#fb7185", "#f59e0b", "#22d3ee", "#e879f9", "#60a5fa", "#4ade80", "#f87171"]
    for i_ov, col_ov in enumerate(price_overlays):
        if col_ov in df_win.columns:
            fig_all.add_trace(
                go.Scatter(
                    x=df_win.index,
                    y=df_win[col_ov],
                    name=col_ov,
                    line=dict(color=ov_palette[i_ov % len(ov_palette)], width=1.35),
                ),
                row=1, col=1,
            )

    r_cursor = 2
    if add_tech_risk or add_stat_risk:
        if tech_risk_roll is not None:
            tr_w = _slice_window(tech_risk_roll, chart_window_bars, use_all_bars)
            fig_all.add_trace(
                go.Scatter(x=tr_w.index, y=tr_w, name="Technical Risk Roll [0–1]", line=dict(color="#34d399", width=2.0)),
                row=r_cursor, col=1,
            )
        if stat_risk_roll is not None:
            sr_w = _slice_window(stat_risk_roll, chart_window_bars, use_all_bars)
            fig_all.add_trace(
                go.Scatter(x=sr_w.index, y=sr_w, name="Statistical Risk Roll [0–1]", line=dict(color="#f59e0b", width=2.0)),
                row=r_cursor, col=1,
            )
        fig_all.add_hline(y=0.80, line_dash="dot", line_color="#f87171", row=r_cursor, col=1)
        fig_all.add_hline(y=0.20, line_dash="dot", line_color="#34d399", row=r_cursor, col=1)
        fig_all.update_yaxes(range=[-0.03, 1.03], row=r_cursor, col=1)
        r_cursor += 1

    if add_custom_eq and custom_series_all is not None:
        eq_w = _slice_window(custom_series_all, chart_window_bars, use_all_bars)
        eq_r = _slice_window(custom_series_all.rolling(int(roll_w_all), min_periods=1).mean(), chart_window_bars, use_all_bars)
        fig_all.add_trace(
            go.Scatter(x=eq_w.index, y=eq_w, name="Custom Formula", line=dict(color="#38bdf8", width=1.6)),
            row=r_cursor, col=1,
        )
        fig_all.add_trace(
            go.Scatter(x=eq_r.index, y=eq_r, name=f"Formula Roll ({int(roll_w_all)})", line=dict(color="#e879f9", width=1.6)),
            row=r_cursor, col=1,
        )
        r_cursor += 1

    if add_fractals_layer and frac_all_data is not None and (selected_fractal_labels or f_include_mean):
        steps_x = list(range(len(frac_all_data["mean_path"])))
        fig_all.add_trace(
            go.Scatter(
                x=steps_x[: frac_all_data["target_bars"]],
                y=frac_all_data["target_scaled"],
                name="Target BTC (%)",
                line=dict(color="#38bdf8", width=2.4),
            ),
            row=r_cursor, col=1,
        )
        f_colors = ["#34d399", "#fbbf24", "#c084fc", "#fb7185", "#22d3ee", "#f472b6"]
        c_idx = 0
        for p_arr, p_lbl in zip(frac_all_data["paths"], frac_all_data["path_labels"]):
            if p_lbl in selected_fractal_labels:
                fig_all.add_trace(
                    go.Scatter(
                        x=steps_x,
                        y=p_arr,
                        name=p_lbl,
                        line=dict(color=f_colors[c_idx % len(f_colors)], width=1.7, dash="dash"),
                    ),
                    row=r_cursor, col=1,
                )
                c_idx += 1
        if f_include_mean:
            fig_all.add_trace(
                go.Scatter(
                    x=steps_x,
                    y=frac_all_data["mean_path"],
                    name="Fractal Mean (%)",
                    line=dict(color="#f8fafc", width=2.0),
                ),
                row=r_cursor, col=1,
            )

    fig_all.update_layout(
        height=max(520, 270 * n_p),
        template="plotly_dark",
        paper_bgcolor="rgba(11,15,23,0.0)",
        plot_bgcolor="rgba(15,23,42,0.78)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_all, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 2: FRACTAL ENGINE (INDIVIDUAL FRACTALS + MEAN + ROLLING CORRELATION)
# ------------------------------------------------------------------------------
with tab_fractals:
    st.markdown(
        """
        <div class="hrf-panel-note">
            <strong>HRF Fractal Engine:</strong> Match historical return structures or compare manual date windows, then inspect <strong>every individual fractal</strong>, the composite mean, std dev bands, and rolling correlation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        f_mode = st.selectbox("Processing Mode", ["Calculate Fractals", "Manual Compare"], index=0)
        t_bars_in = st.number_input("Scanning Sequence Width (Bars)", min_value=5, max_value=500, value=30, step=1)
        f_bars_in = st.number_input("Forward Projection Target (Bars)", min_value=1, max_value=300, value=15, step=1)
        n_fractals_in = st.number_input("Max Matched Fractals", min_value=1, max_value=20, value=5, step=1)
    with fc2:
        corr_min, corr_max = st.slider("Correlation Range (r)", min_value=-1.0, max_value=1.0, value=(0.30, 1.00), step=0.05)
        mse_min, mse_max = st.slider("MSE Filter Range", min_value=0.0, max_value=250.0, value=(0.0, 40.0), step=0.5)
        forward_regime = st.selectbox("Forward Regime", ["All", "Bullish", "Bearish"], index=0)
    with fc3:
        c_filter = st.selectbox("US Cycle Filter", ["All Cycles", "Election Year", "Post-Election", "Midterm Year", "Pre-Election"], index=0)
        spec_years_in = st.text_input("Restrict Calendar Years (or 'all')", value="all")
        g_bars_in = st.number_input("Separation Gap (Bars)", min_value=1, max_value=500, value=20, step=1)
    with fc4:
        v_boost_in = st.number_input("Amplitude Boost (%)", min_value=-80.0, max_value=200.0, value=0.0, step=5.0)
        s_bands_in = st.number_input("Std Dev Band Multiplier (±)", min_value=0.0, max_value=5.0, value=1.0, step=0.25)
        enable_corr_sub = st.checkbox("Show Rolling Correlation Panel", value=True)
        c_win_in = st.number_input("Corr Lookback (Bars)", min_value=2, max_value=200, value=10, step=1)

    ov_c1, ov_c2, ov_c3 = st.columns(3)
    with ov_c1:
        ov_starts_in = st.text_input("Manual Starts", value="2020-03-01, 2022-11-01")
    with ov_c2:
        ov_ends_in = st.text_input("Manual Ends", value="2020-05-01, 2023-01-01")
    with ov_c3:
        show_mean_in_frac = st.checkbox("Plot Composite Mean & Bands", value=True)

    frac_out = compute_fractal_projection(
        close_series=close_btc,
        interval_str=tf_choice,
        f_mode=f_mode,
        target_bars_num=int(t_bars_in),
        forecast_bars_num=int(f_bars_in),
        num_fractals_num=int(n_fractals_in),
        gap_bars_num=int(g_bars_in),
        corr_min=float(corr_min),
        corr_max=float(corr_max),
        mse_min=float(mse_min),
        mse_max=float(mse_max),
        forward_regime=forward_regime,
        c_filter=c_filter,
        spec_years_str=spec_years_in,
        vol_boost_pct=float(v_boost_in),
        ov_starts_str=ov_starts_in,
        ov_ends_str=ov_ends_in,
    )

    if "error" in frac_out:
        st.warning(frac_out["error"])
    else:
        picked_fractals = st.multiselect(
            "Select Which Individual Fractals to Display",
            options=frac_out["path_labels"],
            default=frac_out["path_labels"],
        )

        plt.style.use("dark_background")
        if enable_corr_sub:
            fig_f, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.0), sharex=True, gridspec_kw={"height_ratios": [2.5, 1.0]})
        else:
            fig_f, ax1 = plt.subplots(1, 1, figsize=(13.5, 5.8))
            ax2 = None

        ax1.plot(frac_out["target_scaled"], color="#38bdf8", linewidth=3.0, label=f"TARGET BTC ({tf_choice})", zorder=5)

        for p_arr, p_lbl in zip(frac_out["paths"], frac_out["path_labels"]):
            if p_lbl in picked_fractals:
                ax1.plot(p_arr, linestyle="--", linewidth=1.7, alpha=0.85, label=p_lbl)

        mean_p = frac_out["mean_path"]
        std_p = frac_out["std_path"]
        if show_mean_in_frac:
            if s_bands_in > 0:
                ax1.fill_between(
                    range(len(mean_p)),
                    mean_p - (std_p * float(s_bands_in)),
                    mean_p + (std_p * float(s_bands_in)),
                    color="#a78bfa",
                    alpha=0.14,
                )
            ax1.plot(mean_p, color="#f472b6", linewidth=2.8, label="COMPOSITE MEAN TRACK", zorder=6)

        if frac_out["mode"] == "Calculate Fractals":
            ax1.axvline(x=frac_out["target_bars"] - 1, color="#e2e8f0", linestyle=":", alpha=0.65, label="Match Window End")

        ax1.axhline(y=0.0, color="#475569", linestyle="-", linewidth=1.0)
        ax1.set_title(f"HRF FRACTAL MATRIX ENGINE — {frac_out['mode']} ({tf_choice})", fontweight="bold")
        ax1.set_ylabel("Percentage Shift (%)")
        ax1.grid(True, color="#1e293b", alpha=0.6)
        ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155")

        if enable_corr_sub and ax2 is not None:
            r_wave = calculate_rolling_correlation(frac_out["target_scaled"], mean_p, int(c_win_in))
            ax2.plot(r_wave, color="#34d399", linewidth=2.0, label=f"Rolling {int(c_win_in)}-Bar Correlation")
            ax2.axhline(0.0, color="#64748b", linestyle="-", linewidth=0.9)
            ax2.set_ylim(-1.05, 1.05)
            ax2.set_ylabel("Corr (r)")
            ax2.grid(True, color="#1e293b", alpha=0.6)
            ax2.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155")

        plt.tight_layout()
        st.pyplot(fig_f)
        plt.close(fig_f)

        if frac_out["matches_summary"]:
            st.markdown("**Matched Historical Fractals**")
            st.dataframe(pd.DataFrame(frac_out["matches_summary"]), use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 3: STATISTICS, STATISTICAL RISK SCORE [0–1], STREAKS, CLOCK & MAGNETS
# ------------------------------------------------------------------------------
with tab_stats:
    st.markdown(
        """
        <div class="hrf-panel-note">
            <strong>Statistical Engine & Statistical Risk Score [0–1]:</strong> Quantifies return z-score, candle streak exhaustion & historical forward bias, 24-hour clock behavior, and magnet distance into a <strong>[0–1] Statistical Risk Score</strong> and <strong>Rolling Statistical Risk</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        s_bins = st.slider("Histogram Bins", min_value=15, max_value=120, value=45, step=5)
        s_round = st.number_input("Mode Step (%)", min_value=0.01, max_value=5.0, value=0.10, step=0.05)
    with sc2:
        s_clock_hr = st.number_input("24h Clock Hour (0–23)", min_value=0, max_value=23, value=21, step=1)
        s_piv_win = st.number_input("Pivot Window (Bars)", min_value=2, max_value=50, value=5, step=1)
    with sc3:
        s_streak_n = st.number_input("Streak Length (N Candles)", min_value=1, max_value=25, value=5, step=1)
        s_fwd_h = st.number_input("Forward Bias Horizon (+Bars)", min_value=1, max_value=60, value=7, step=1)
    with sc4:
        s_price_lvl = st.number_input("Target Price Magnet ($)", min_value=0.01, max_value=5000000.0, value=float(close_btc.iloc[-1]) if not close_btc.empty else 60000.0, step=100.0)
        s_tol_pct = st.number_input("Magnet Band (±%)", min_value=0.01, max_value=10.0, value=0.50, step=0.05)

    sr_c1, sr_c2, sr_c3 = st.columns(3)
    with sr_c1:
        sr_norm_method = st.selectbox("Stat Risk Normalization [0–1]", ["Rolling Min-Max", "Rolling Z-Score Sigmoid", "Full-History Min-Max"], index=0, key="sr_norm")
    with sr_c2:
        sr_lookback = st.number_input("Stat Risk Lookback (Bars)", min_value=10, max_value=10000, value=200, step=10, key="sr_lb")
    with sr_c3:
        sr_roll_w = st.number_input("Stat Rolling Risk Window (Bars)", min_value=2, max_value=500, value=14, step=1, key="sr_rw")

    sr_pack = compute_statistical_risk_series(
        df_btc,
        norm_method=sr_norm_method,
        lookback=int(sr_lookback),
        roll_w=int(sr_roll_w),
        streak_n=int(s_streak_n),
        fwd_horizon=int(s_fwd_h),
        clock_hour=int(s_clock_hr),
        price_level=float(s_price_lvl),
        tol_pct=float(s_tol_pct),
    )

    latest_sr_inst = float(sr_pack["instant_risk"].iloc[-1]) if pd.notna(sr_pack["instant_risk"].iloc[-1]) else np.nan
    latest_sr_med = float(sr_pack["median_risk"].iloc[-1]) if pd.notna(sr_pack["median_risk"].iloc[-1]) else np.nan
    latest_sr_mod = float(sr_pack["mode_risk"].iloc[-1]) if pd.notna(sr_pack["mode_risk"].iloc[-1]) else np.nan
    latest_sr_roll = float(sr_pack["rolling_risk"].iloc[-1]) if pd.notna(sr_pack["rolling_risk"].iloc[-1]) else np.nan

    st.subheader("Statistical Risk Score [0–1] & Rolling Statistical Risk")
    srm1, srm2, srm3, srm4 = st.columns(4)
    srm1.metric("Stat Risk Instant [0–1]", f"{latest_sr_inst:.3f}" if pd.notna(latest_sr_inst) else "N/A")
    srm2.metric(f"Stat Risk Roll ({int(sr_roll_w)}b)", f"{latest_sr_roll:.3f}" if pd.notna(latest_sr_roll) else "N/A")
    srm3.metric("Stat Risk Median [0–1]", f"{latest_sr_med:.3f}" if pd.notna(latest_sr_med) else "N/A")
    srm4.metric("Stat Risk Mode [0–1]", f"{latest_sr_mod:.3f}" if pd.notna(latest_sr_mod) else "N/A")

    st.info(f"**Statistical Risk Regime:** {classify_market_bias(latest_sr_roll)}")

    fig_sr, ax_sr = plt.subplots(figsize=(13.5, 3.8))
    sr_inst_w = _slice_window(sr_pack["instant_risk"], chart_window_bars, use_all_bars)
    sr_roll_w_s = _slice_window(sr_pack["rolling_risk"], chart_window_bars, use_all_bars)
    ax_sr.plot(sr_inst_w.index, sr_inst_w.to_numpy(dtype=np.float64), color="#38bdf8", alpha=0.65, linewidth=1.2, label="Statistical Risk Instant [0–1]")
    ax_sr.plot(sr_roll_w_s.index, sr_roll_w_s.to_numpy(dtype=np.float64), color="#fbbf24", linewidth=2.2, label=f"Rolling Statistical Risk ({int(sr_roll_w)}b)")
    ax_sr.axhline(0.80, color="#f87171", linestyle="--", linewidth=1.0, label="High Risk (0.80)")
    ax_sr.axhline(0.50, color="#94a3b8", linestyle=":", linewidth=1.0, label="Neutral (0.50)")
    ax_sr.axhline(0.20, color="#34d399", linestyle="--", linewidth=1.0, label="Low Risk (0.20)")
    ax_sr.set_ylim(-0.02, 1.02)
    ax_sr.set_title(f"BTC Statistical Risk Score & Rolling Risk [0–1] ({tf_choice})", fontweight="bold")
    ax_sr.grid(True, color="#1e293b", alpha=0.6)
    ax_sr.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", ncol=3)
    plt.tight_layout()
    st.pyplot(fig_sr)
    plt.close(fig_sr)

    st.subheader(f"Return Distribution & Histogram ({tf_choice})")
    r_stats = compute_return_stats(close_btc, bins=s_bins, round_step=s_round)
    if r_stats:
        rm1, rm2, rm3, rm4 = st.columns(4)
        rm1.metric("Mean Return", f"{r_stats['mean']:+.4f}%")
        rm2.metric("Median Return", f"{r_stats['median']:+.4f}%")
        rm3.metric("Mode (Rnd / Bin)", f"{r_stats['rounded_mode']:+.2f}% / {r_stats['hist_mode']:+.2f}%")
        rm4.metric("Volatility (Std Dev)", f"{r_stats['std']:.4f}%")

        fig_rh, ax_rh = plt.subplots(figsize=(13.5, 3.6))
        ax_rh.hist(r_stats["pct_ret"].to_numpy(), bins=int(s_bins), color="#38bdf8", alpha=0.75, edgecolor="#0f172a")
        ax_rh.axvline(r_stats["mean"], color="#34d399", linestyle="--", linewidth=1.8, label=f"Mean ({r_stats['mean']:+.3f}%)")
        ax_rh.axvline(r_stats["median"], color="#fbbf24", linestyle="-", linewidth=1.8, label=f"Median ({r_stats['median']:+.3f}%)")
        ax_rh.axvline(r_stats["hist_mode"], color="#f472b6", linestyle=":", linewidth=1.8, label=f"Bin Mode ({r_stats['hist_mode']:+.3f}%)")
        ax_rh.set_title(f"BTC Return Histogram ({tf_choice}, n={r_stats['count']})", fontweight="bold")
        ax_rh.grid(True, color="#1e293b", alpha=0.6)
        ax_rh.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155")
        plt.tight_layout()
        st.pyplot(fig_rh)
        plt.close(fig_rh)

    st.subheader(f"Bullish & Bearish Candle Streaks + Forward Bias (+{int(s_fwd_h)} Bars)")
    st_res = analyze_candle_streaks_and_forward_bias(df_btc, target_streak_len=int(s_streak_n), fwd_horizon=int(s_fwd_h))
    if st_res:
        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("Active Streak", st_res["curr_streak_text"])
        sm2.metric("Max / Avg Bull Run", f"{st_res['max_bull_streak']} / {st_res['avg_bull_streak']}")
        sm3.metric("Max / Avg Bear Run", f"{st_res['max_bear_streak']} / {st_res['avg_bear_streak']}")
        sm4.metric(f"After >={int(s_streak_n)} Bull (+{int(s_fwd_h)}b)", f"{st_res['bull_ge_bias']['avg_pct']:+.3f}% ({st_res['bull_ge_bias']['bias']})")
        st.dataframe(st_res["table_df"], use_container_width=True)

    st.subheader(f"24-Hour Clock Inspector (Hour {int(s_clock_hr):02d}) & Top/Bottom/Pivot Rankings")
    clk_res = analyze_clock_and_pivots(df_btc, target_hour=int(s_clock_hr), pivot_win=int(s_piv_win))
    if clk_res and clk_res["hr_info"]:
        hi = clk_res["hr_info"]
        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric(f"Hour {hi['hour']:02d} Mean / Med", f"{hi['mean']:+.3f}% / {hi['median']:+.3f}%")
        cm2.metric(f"Hour {hi['hour']:02d} Mode / Std", f"{hi['mode']:+.2f}% / {hi['std']:.3f}%")
        cm3.metric(f"Hour {hi['hour']:02d} Bull / Bear", f"{hi['bull_pct']:.1f}% / {hi['bear_pct']:.1f}%")
        cm4.metric(f"Hour {hi['hour']:02d} Role", hi["role"])
        st.dataframe(clk_res["rank_df"], use_container_width=True)

    st.subheader("Number Series Lag Analysis")
    ns_model = st.selectbox("Number Series Sequence", ["Fibonacci", "Lucas", "Prime Lags"], index=0)
    ns_df = evaluate_number_series(close_btc.to_numpy(dtype=np.float64), model_name=ns_model)
    if not ns_df.empty:
        st.dataframe(ns_df, use_container_width=True)

    st.subheader(f"BTC Price Magnet & S/R Tracker: ${s_price_lvl:,.2f} (±{s_tol_pct:.2f}%)")
    mag_res = analyze_price_level_magnet(df_btc, price_level=float(s_price_lvl), tol_pct=float(s_tol_pct), pivot_win=int(s_piv_win))
    if mag_res:
        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("Tags", f"{mag_res['tag_n']} ({mag_res['magnet_pct']:.2f}%)")
        pm2.metric("Closes in Band", f"{mag_res['close_n']}")
        pm3.metric("Crossings", f"{mag_res['crossings']}")
        pm4.metric("Support / Resist", f"{mag_res['sup_bounces']} / {mag_res['res_rejects']}")
        if not mag_res["magnet_df"].empty:
            st.dataframe(mag_res["magnet_df"], use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 4: TECHNICAL INDICATORS & [0–1] RISK SCORE ENGINE
# ------------------------------------------------------------------------------
with tab_technicals:
    st.markdown(
        """
        <div class="hrf-panel-note">
            <strong>Technical Indicator Suite & [0–1] Risk Score:</strong> Normalizes momentum, trend, and stretch indicators into a [0–1] risk score and aggregates Mean, Median, Mode, and Rolling Average to classify market bias.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tc1, tc2, tc3 = st.columns(3)
    with tc1:
        t_norm_method = st.selectbox("Normalization [0–1]", ["Rolling Min-Max", "Rolling Z-Score Sigmoid", "Full-History Min-Max"], index=0, key="t_norm")
    with tc2:
        t_lookback = st.number_input("Normalization Lookback", min_value=10, max_value=50000, value=200, step=10, key="t_lb")
    with tc3:
        t_roll_w = st.number_input("Composite Rolling Avg (Bars)", min_value=2, max_value=500, value=14, step=1, key="t_rw")

    t_selected = st.multiselect(
        "Indicators in Composite Risk Score",
        options=all_ind_cols,
        default=[c for c in ["RSI", "BB_PctB", "Stoch_K", "CCI", "ROC", "Price_vs_SMA_Pct", "Price_vs_TVWAP_Pct", "MACD_Hist"] if c in all_ind_cols],
        key="t_sel",
    )

    if t_selected:
        t_norm_df = pd.DataFrame(index=df_ind.index)
        for col in t_selected:
            t_norm_df[col] = normalize_series_0_to_1(df_ind[col], method=t_norm_method, lookback=int(t_lookback))

        t_mean = t_norm_df.mean(axis=1)
        t_median = t_norm_df.median(axis=1)
        t_mode = t_norm_df.round(2).mode(axis=1)[0]
        t_roll = t_mean.rolling(int(t_roll_w), min_periods=1).mean()

        latest_t_risk = float(t_roll.iloc[-1]) if pd.notna(t_roll.iloc[-1]) else np.nan
        tm1, tm2, tm3, tm4 = st.columns(4)
        tm1.metric("Amalgamated Mean [0–1]", f"{float(t_mean.iloc[-1]):.3f}")
        tm2.metric("Amalgamated Median [0–1]", f"{float(t_median.iloc[-1]):.3f}")
        tm3.metric("Amalgamated Mode [0–1]", f"{float(t_mode.iloc[-1]):.3f}")
        tm4.metric(f"Rolling Risk ({int(t_roll_w)}b)", f"{latest_t_risk:.3f}" if pd.notna(latest_t_risk) else "N/A")

        st.info(f"**Market Bias Classification:** {classify_market_bias(latest_t_risk)}")

        fig_tr, ax_tr = plt.subplots(figsize=(13.5, 4.0))
        t_mean_w = _slice_window(t_mean, chart_window_bars, use_all_bars)
        t_roll_w_s = _slice_window(t_roll, chart_window_bars, use_all_bars)
        ax_tr.plot(t_mean_w.index, t_mean_w.to_numpy(dtype=np.float64), color="#38bdf8", alpha=0.65, linewidth=1.2, label="Instant Mean [0–1]")
        ax_tr.plot(t_roll_w_s.index, t_roll_w_s.to_numpy(dtype=np.float64), color="#34d399", linewidth=2.2, label=f"Rolling Risk ({int(t_roll_w)}b)")
        ax_tr.axhline(0.80, color="#f87171", linestyle="--", linewidth=1.0, label="Overheated (0.80)")
        ax_tr.axhline(0.50, color="#94a3b8", linestyle=":", linewidth=1.0, label="Neutral (0.50)")
        ax_tr.axhline(0.20, color="#34d399", linestyle="--", linewidth=1.0, label="Oversold (0.20)")
        ax_tr.set_ylim(-0.02, 1.02)
        ax_tr.set_title(f"BTC Composite Risk Score [0–1] ({tf_choice})", fontweight="bold")
        ax_tr.grid(True, color="#1e293b", alpha=0.6)
        ax_tr.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", ncol=3)
        plt.tight_layout()
        st.pyplot(fig_tr)
        plt.close(fig_tr)

        rows_b = []
        for col in t_selected:
            s_raw = compute_distribution_summary(df_ind[col], round_step=0.01)
            n_col = t_norm_df[col].dropna()
            if s_raw and not n_col.empty:
                rows_b.append({
                    "Indicator": col,
                    "Latest Raw": round(s_raw["latest"], 4),
                    "Mean": round(s_raw["mean"], 4),
                    "Median": round(s_raw["median"], 4),
                    "Mode": round(s_raw["mode"], 4),
                    "Norm [0–1]": round(float(n_col.iloc[-1]), 3),
                })
        if rows_b:
            st.dataframe(pd.DataFrame(rows_b), use_container_width=True)

gc.collect()
