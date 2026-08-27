import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
import yfinance as yf

try:
    from pykrx import stock
except Exception:
    stock = None

CONFIG_PATH = os.getenv("CONFIG_PATH", "config.yaml")
REPORT_CSV = os.getenv("REPORT_CSV", "market-flow-report.csv")
REPORT_JSON = os.getenv("REPORT_JSON", "market-flow-report.json")


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_cols(df):
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    rename = {}
    for c in out.columns:
        s = str(c).strip().lower()
        raw = str(c)
        if s == "open" or "시가" in raw:
            rename[c] = "Open"
        elif s == "high" or "고가" in raw:
            rename[c] = "High"
        elif s == "low" or "저가" in raw:
            rename[c] = "Low"
        elif s == "close" or "종가" in raw:
            rename[c] = "Close"
        elif s == "volume" or "거래량" in raw:
            rename[c] = "Volume"
        elif "거래대금" in raw or s in {"value", "turnover"}:
            rename[c] = "Value"
    out = out.rename(columns=rename)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}; got={list(out.columns)}")
    keep = required + (["Value"] if "Value" in out.columns else [])
    out = out[keep].copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(None)
    out.index = idx
    for c in keep:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.sort_index().dropna(subset=["Close"])


def fetch_yfinance(ticker, period="2y"):
    df = yf.download(
        ticker, period=period, interval="1d", auto_adjust=True,
        progress=False, multi_level_index=False, threads=False,
    )
    if df is None or len(df) == 0:
        raise RuntimeError(f"No Yahoo data for {ticker}")
    return normalize_cols(df)


def fetch_us_index_with_etf_volume(index_ticker, volume_ticker):
    price = fetch_yfinance(index_ticker)
    proxy = fetch_yfinance(volume_ticker)
    x = price.join(proxy[["Volume"]].rename(columns={"Volume": "ProxyVolume"}), how="inner")
    x["Flow"] = x["ProxyVolume"]
    x["FlowSource"] = f"{volume_ticker} volume proxy"
    return x


def fetch_krx(index_ticker, fallback_ticker):
    if stock is not None:
        end = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y%m%d")
        start = (pd.Timestamp.now(tz="Asia/Seoul") - pd.Timedelta(days=800)).strftime("%Y%m%d")
        try:
            raw = stock.get_index_ohlcv_by_date(start, end, index_ticker)
            df = normalize_cols(raw)
            if len(df) >= 150:
                if "Value" in df.columns and df["Value"].fillna(0).gt(0).any():
                    df["Flow"] = df["Value"]
                    df["FlowSource"] = "KRX trading value"
                else:
                    df["Flow"] = df["Volume"]
                    df["FlowSource"] = "KRX volume"
                return df
        except Exception as e:
            print(f"[WARN] pykrx failed ({index_ticker}): {e}", file=sys.stderr)
    df = fetch_yfinance(fallback_ticker)
    df["Flow"] = df["Volume"]
    df["FlowSource"] = f"Yahoo {fallback_ticker} volume fallback"
    return df


def fetch_coinbase_daily(product_id, days=760):
    url = f"https://api.exchange.coinbase.com/products/{product_id}/candles"
    end = pd.Timestamp.now(tz="UTC").floor("D") + pd.Timedelta(days=1)
    frames = []
    remaining = days
    while remaining > 0:
        span = min(290, remaining)
        start = end - pd.Timedelta(days=span)
        params = {"granularity": 86400, "start": start.isoformat(), "end": end.isoformat()}
        r = requests.get(url, params=params, timeout=30, headers={"User-Agent": "market-flow-radar/2.0"})
        r.raise_for_status()
        rows = r.json()
        if not rows:
            break
        frame = pd.DataFrame(rows, columns=["time", "Low", "High", "Open", "Close", "Volume"])
        frame.index = pd.to_datetime(frame.pop("time"), unit="s", utc=True).tz_convert(None)
        frames.append(frame)
        end = start
        remaining -= span
    if not frames:
        raise RuntimeError(f"No Coinbase candles for {product_id}")
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    today_utc = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    df = df[df.index.normalize() < today_utc]
    df["Flow"] = pd.to_numeric(df["Volume"], errors="coerce")
    df["FlowSource"] = f"Coinbase {product_id} spot volume"
    return df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])


def rolling_z(s, window=120):
    mean = s.rolling(window).mean()
    std = s.rolling(window).std(ddof=0).replace(0, np.nan)
    return (s - mean) / std


def add_features(df):
    x = df.copy()
    x["ret1"] = x["Close"].pct_change()
    prev_close = x["Close"].shift(1)
    x["TR"] = pd.concat([
        x["High"] - x["Low"],
        (x["High"] - prev_close).abs(),
        (x["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    x["ATR20"] = x["TR"].rolling(20).mean()
    x["ATRpct"] = x["ATR20"] / x["Close"]
    x["EMA20"] = x["Close"].ewm(span=20, adjust=False).mean()
    x["EMA50"] = x["Close"].ewm(span=50, adjust=False).mean()
    x["EMA20Slope5"] = x["EMA20"].pct_change(5)
    x["FlowMA20"] = x["Flow"].rolling(20).mean()
    x["FlowRatio"] = x["Flow"] / x["FlowMA20"].replace(0, np.nan)
    x["FlowZ"] = rolling_z(np.log1p(x["Flow"].clip(lower=0)), 120)
    x["CloseLoc"] = ((x["Close"] - x["Low"]) / (x["High"] - x["Low"]).replace(0, np.nan)).clip(0, 1)
    x["Ret5"] = x["Close"].pct_change(5)
    x["Ret10"] = x["Close"].pct_change(10)
    x["Ret5Z"] = rolling_z(x["Ret5"], 120)
    x["TRZ"] = rolling_z(x["TR"] / x["Close"], 120)
    x["Drawdown63"] = x["Close"] / x["Close"].rolling(63).max() - 1
    signed_flow = np.sign(x["ret1"].fillna(0)) * x["Flow"].fillna(0)
    x["OBV"] = signed_flow.cumsum()
    denom = (x["Flow"].rolling(20).mean() * 10).replace(0, np.nan)
    x["OBVPressure10"] = (x["OBV"] - x["OBV"].shift(10)) / denom
    return x


def compute_ftd_state(x, p):
    n = len(x)
    ftd = np.zeros(n, dtype=bool)
    rally_day = np.full(n, np.nan)
    correction = ((x["Drawdown63"] <= -float(p["correction_drawdown"])) | (x["Close"] < x["EMA50"])).fillna(False).to_numpy()
    roll_low20 = x["Low"].rolling(20, min_periods=10).min().to_numpy()
    close = x["Close"].to_numpy()
    low = x["Low"].to_numpy()
    close_loc = x["CloseLoc"].fillna(0.5).to_numpy()
    ret1 = x["ret1"].fillna(0).to_numpy()
    atrpct = x["ATRpct"].fillna(np.nan).to_numpy()
    flow = x["Flow"].fillna(0).to_numpy()
    flow_ratio = x["FlowRatio"].fillna(0).to_numpy()
    base_low = None
    active = False
    day = 0
    confirmed = False
    for i in range(1, n):
        if correction[i] and np.isfinite(roll_low20[i]) and low[i] <= roll_low20[i] * 1.001:
            if base_low is None or low[i] <= base_low:
                base_low = low[i]
                active = False
                day = 0
                confirmed = False
        if base_low is None:
            continue
        if low[i] < base_low:
            base_low = low[i]
            active = False
            day = 0
            confirmed = False
        if not active:
            if close[i] > close[i - 1] and close_loc[i] >= 0.50:
                active = True
                day = 1
                rally_day[i] = day
        else:
            day += 1
            rally_day[i] = day
            if day > int(p["ftd_day_max"]):
                active = False
                base_low = None
                day = 0
                confirmed = False
                continue
            if not confirmed and int(p["ftd_day_min"]) <= day <= int(p["ftd_day_max"]):
                adaptive = max(float(p["ftd_min_return"]), float(p["ftd_atr"]) * atrpct[i]) if np.isfinite(atrpct[i]) else float(p["ftd_min_return"])
                qualifies = (
                    ret1[i] >= adaptive
                    and flow[i] > flow[i - 1]
                    and flow_ratio[i] >= float(p["ftd_flow_ratio"])
                    and close_loc[i] >= float(p["ftd_close_loc"])
                    and close[i] > x["EMA20"].iloc[i]
                )
                if qualifies:
                    ftd[i] = True
                    confirmed = True
    return pd.Series(ftd, index=x.index), pd.Series(rally_day, index=x.index), pd.Series(correction, index=x.index)


def active_distribution_counts(x, p):
    threshold = np.maximum(float(p["dd_min_return"]), float(p["dd_atr"]) * x["ATRpct"].fillna(np.inf))
    dd = ((x["ret1"] <= -threshold) & (x["Flow"] > x["Flow"].shift(1))).fillna(False)
    counts = np.zeros(len(x), dtype=int)
    records = []
    closes = x["Close"].to_numpy()
    window = int(p.get("dd_window", 25))
    cancel_gain = float(p.get("dd_cancel_gain", 0.05))
    for i in range(len(x)):
        if bool(dd.iloc[i]):
            records.append({"idx": i, "close": closes[i], "active": True})
        for rec in records:
            if not rec["active"]:
                continue
            age = i - rec["idx"]
            if age > window:
                rec["active"] = False
            elif i > rec["idx"] and closes[i] >= rec["close"] * (1 + cancel_gain):
                rec["active"] = False
        counts[i] = sum(1 for rec in records if rec["active"])
    return dd, pd.Series(counts, index=x.index)


def compute_signals(df, p):
    x = add_features(df)
    x["DD"], x["DD_count"] = active_distribution_counts(x, p)
    x["D4"] = x["DD_count"] >= int(p["dd_count"])
    x["FTD"], x["RallyDay"], x["CorrectionContext"] = compute_ftd_state(x, p)
    x["THRUST"] = (
        (x["Ret5Z"] >= float(p["thrust_ret5_z"]))
        & (x["FlowZ"] >= float(p["thrust_flow_z"]))
        & (x["Close"] > x["EMA20"])
        & (x["EMA20Slope5"] > 0)
    ).fillna(False)
    x["DRAIN"] = (
        (x["Ret10"] >= float(p["drain_min_ret10"]))
        & (x["OBVPressure10"] <= float(p["drain_obv_pressure"]))
        & (x["Close"] > x["EMA20"])
    ).fillna(False)
    extreme = ((x["FlowZ"] >= float(p["climax_flow_z"])) & (x["TRZ"] >= float(p["climax_tr_z"]))).fillna(False)
    selling = extreme & (x["ret1"] < 0) & (x["CloseLoc"] >= float(p["selling_climax_close_loc_min"]))
    buying = extreme & (x["ret1"] > 0) & (x["CloseLoc"] <= float(p["buying_climax_close_loc_max"]))
    x["CLIMAX"] = extreme
    x["CLIMAX_TYPE"] = np.select(
        [selling, buying, extreme & (x["ret1"] < 0), extreme & (x["ret1"] > 0)],
        ["SELLING_CLIMAX", "BUYING_CLIMAX", "EXPANSION_DOWN", "EXPANSION_UP"],
        default="",
    )
    trend = np.where((x["Close"] > x["EMA50"]) & (x["EMA20"] > x["EMA50"]), 10,
                     np.where((x["Close"] < x["EMA50"]) & (x["EMA20"] < x["EMA50"]), -10, 0))
    dd_penalty = -np.minimum(np.maximum(x["DD_count"] - 2, 0) * 15, 60)
    climax_component = np.select(
        [x["CLIMAX_TYPE"].eq("SELLING_CLIMAX"), x["CLIMAX_TYPE"].eq("BUYING_CLIMAX")],
        [10, -10], default=0,
    )
    score = trend + dd_penalty + 30 * x["FTD"].astype(int) + 20 * x["THRUST"].astype(int) - 20 * x["DRAIN"].astype(int) + climax_component
    x["Score"] = np.clip(score, -100, 100).astype(int)
    return x


def status_label(score):
    if score >= 70:
        return "STRONG RISK-ON"
    if score >= 40:
        return "RISK-ON"
    if score <= -70:
        return "STRONG RISK-OFF"
    if score <= -40:
        return "RISK-OFF"
    return "NEUTRAL"


def fmt_pct(v):
    return "n/a" if pd.isna(v) else f"{v*100:.2f}%"


def evidence_for(sig, row, p):
    if sig == "FTD":
        adaptive = max(float(p["ftd_min_return"]), float(p["ftd_atr"]) * row["ATRpct"]) if pd.notna(row["ATRpct"]) else float(p["ftd_min_return"])
        return f"근거: Rally Day {int(row['RallyDay']) if pd.notna(row['RallyDay']) else '?'}; 일수익률 {fmt_pct(row['ret1'])} >= 기준 {adaptive*100:.2f}%; FlowRatio {row['FlowRatio']:.2f}; 종가위치 {row['CloseLoc']:.2f}"
    if sig == "D4":
        return f"근거: 활성 Distribution Day {int(row['DD_count'])}개 >= {int(p['dd_count'])}개; {int(p.get('dd_window',25))}세션 경과 또는 기준 종가 +{float(p.get('dd_cancel_gain',0.05))*100:.0f}% 회복 시 소멸"
    if sig == "THRUST":
        return f"근거: 5일수익률 Z {row['Ret5Z']:.2f} >= {float(p['thrust_ret5_z']):.2f}; Flow Z {row['FlowZ']:.2f} >= {float(p['thrust_flow_z']):.2f}; EMA20 상승"
    if sig == "DRAIN":
        return f"근거: 10일수익률 {fmt_pct(row['Ret10'])}; OBVPressure10 {row['OBVPressure10']:.2f} <= {float(p['drain_obv_pressure']):.2f}; 가격은 EMA20 상단"
    if sig == "CLIMAX":
        return f"근거: Flow Z {row['FlowZ']:.2f}; Range Z {row['TRZ']:.2f}; 종가위치 {row['CloseLoc']:.2f}; 유형 {row['CLIMAX_TYPE']}"
    return ""


def signal_changes(x, p, alert_on_off=False):
    if len(x) < 2:
        return []
    prev, cur = x.iloc[-2], x.iloc[-1]
    out = []
    for sig in ["FTD", "D4", "THRUST", "DRAIN", "CLIMAX"]:
        pv, cv = bool(prev[sig]), bool(cur[sig])
        if (not pv and cv) or (alert_on_off and pv != cv):
            out.append({"signal": sig, "state": "ON" if cv else "OFF", "evidence": evidence_for(sig, cur, p)})
    return out


def telegram_send(text):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("[INFO] Telegram secrets not set. Alert preview:\n" + text)
        return
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", json={"chat_id": chat_id, "text": text}, timeout=20)
    r.raise_for_status()


def fetch_market(name, m):
    if m["source"] == "krx":
        return fetch_krx(m["krx_ticker"], m["fallback_ticker"])
    if m["source"] == "us_index":
        return fetch_us_index_with_etf_volume(m["ticker"], m["volume_proxy"])
    if m["source"] == "coinbase":
        return fetch_coinbase_daily(m["product_id"])
    raise ValueError(f"Unknown source={m['source']} for {name}")


def safe_num(v, digits=3):
    if pd.isna(v):
        return None
    return round(float(v), digits)


def main():
    cfg = load_config()
    filt = {s.strip() for s in os.getenv("MARKET_FILTER", "").split(",") if s.strip()}
    rows, alerts, failures = [], [], []
    for name, m in cfg["markets"].items():
        if filt and name not in filt:
            continue
        try:
            df = fetch_market(name, m)
            x = compute_signals(df, m["params"])
            if len(x) < 150:
                raise RuntimeError(f"Insufficient history: {len(x)} rows")
            cur = x.iloc[-1]
            date = x.index[-1].strftime("%Y-%m-%d")
            changes = signal_changes(x, m["params"], cfg.get("alert_on_off", False))
            flow_source = str(df["FlowSource"].iloc[-1])
            rows.append({
                "Market": name, "Date": date, "Close": safe_num(cur["Close"], 2),
                "FTD": bool(cur["FTD"]), "RallyDay": safe_num(cur["RallyDay"], 0),
                "D4": bool(cur["D4"]), "DD_count": int(cur["DD_count"]),
                "THRUST": bool(cur["THRUST"]), "DRAIN": bool(cur["DRAIN"]),
                "CLIMAX": str(cur["CLIMAX_TYPE"]) if bool(cur["CLIMAX"]) else "",
                "Score": int(cur["Score"]), "State": status_label(cur["Score"]),
                "FlowSource": flow_source, "Ret1": safe_num(cur["ret1"], 4),
                "Ret5Z": safe_num(cur["Ret5Z"], 2), "FlowZ": safe_num(cur["FlowZ"], 2),
                "OBVPressure10": safe_num(cur["OBVPressure10"], 2),
            })
            if changes:
                lines = [f"{name} · {date} · Score {int(cur['Score']):+d} ({status_label(cur['Score'])})"]
                for ch in changes:
                    lines.append(f"{ch['signal']}: {ch['state']}")
                    lines.append(ch["evidence"])
                lines.append(f"데이터 근거: {flow_source}")
                alerts.append("\n".join(lines))
        except Exception as e:
            failures.append(f"{name}: {type(e).__name__}: {e}")
            print(f"[ERROR] {failures[-1]}", file=sys.stderr)
    report = pd.DataFrame(rows)
    if len(report):
        report.to_csv(REPORT_CSV, index=False, encoding="utf-8-sig")
        Path(REPORT_JSON).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== MARKET FLOW RADAR V2 ===")
        print(report.to_string(index=False))
    else:
        Path(REPORT_CSV).write_text("", encoding="utf-8")
        Path(REPORT_JSON).write_text("[]", encoding="utf-8")
    if alerts:
        telegram_send("📡 Market Flow Radar V2 — NEW SIGNAL\n\n" + "\n\n".join(alerts))
    else:
        print("\nNo new signal transitions.")
    if failures:
        print("\n=== FAILURES ===", file=sys.stderr)
        print("\n".join(failures), file=sys.stderr)
        if not rows:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
