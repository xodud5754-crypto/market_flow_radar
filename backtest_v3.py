import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

from market_flow_quant import compute_signals

CONFIG_PATH = "config.yaml"
OUT_DIR = Path("backtest_results")
HORIZONS = [5, 20, 60]
SIGNALS = ["FTD", "D4", "THRUST", "DRAIN", "CLIMAX"]


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_coinbase_history(product_id, days=3000):
    url = f"https://api.exchange.coinbase.com/products/{product_id}/candles"
    end = pd.Timestamp.now(tz="UTC").floor("D")
    frames = []
    remaining = days
    while remaining > 0:
        span = min(290, remaining)
        start = end - pd.Timedelta(days=span)
        params = {"granularity": 86400, "start": start.isoformat(), "end": end.isoformat()}
        r = requests.get(url, params=params, timeout=30, headers={"User-Agent": "market-flow-radar/3.0"})
        r.raise_for_status()
        rows = r.json()
        if not rows:
            break
        frame = pd.DataFrame(rows, columns=["time", "Low", "High", "Open", "Close", "Volume"])
        dt = pd.to_datetime(frame.pop("time"), unit="s", utc=True)
        frame.index = pd.DatetimeIndex(dt).tz_convert(None)
        frames.append(frame)
        end = start
        remaining -= span
    if not frames:
        raise RuntimeError(f"No Coinbase candles for {product_id}")
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    today_utc = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    df = df[df.index.normalize() < today_utc]
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Flow"] = df["Volume"]
    df["FlowSource"] = f"Coinbase {product_id} spot volume"
    return df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])


def fetch_history(name, m):
    source = m["source"]
    if source == "krx":
        from market_flow_quant import fetch_yfinance, normalize_cols
        try:
            from pykrx import stock
            end = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y%m%d")
            raw = stock.get_index_ohlcv_by_date("20100101", end, m["krx_ticker"])
            df = normalize_cols(raw)
            if "Value" in df.columns and df["Value"].fillna(0).gt(0).any():
                df["Flow"] = df["Value"]
                df["FlowSource"] = "KRX trading value"
            else:
                df["Flow"] = df["Volume"]
                df["FlowSource"] = "KRX volume"
            if len(df) >= 500:
                return df
        except Exception as e:
            print(f"[WARN] long KRX history failed for {name}: {e}")
        df = fetch_yfinance(m["fallback_ticker"], period="max")
        df["Flow"] = df["Volume"]
        df["FlowSource"] = f"Yahoo {m['fallback_ticker']} volume fallback"
        return df

    if source == "us_index":
        from market_flow_quant import fetch_yfinance
        price = fetch_yfinance(m["ticker"], period="max")
        proxy = fetch_yfinance(m["volume_proxy"], period="max")
        x = price.join(proxy[["Volume"]].rename(columns={"Volume": "ProxyVolume"}), how="inner")
        x["Flow"] = x["ProxyVolume"]
        x["FlowSource"] = f"{m['volume_proxy']} volume proxy"
        return x

    if source == "coinbase":
        return fetch_coinbase_history(m["product_id"], days=3000)

    raise ValueError(f"Unknown source: {source}")


def event_mask(series: pd.Series) -> pd.Series:
    s = series.fillna(False).astype(bool)
    return s & ~s.shift(1, fill_value=False)


def future_path_stats(close: pd.Series, horizon: int):
    values = close.to_numpy(dtype=float)
    fwd = np.full(len(values), np.nan)
    mae = np.full(len(values), np.nan)
    mfe = np.full(len(values), np.nan)
    for i in range(len(values) - horizon):
        entry = values[i]
        path = values[i + 1:i + horizon + 1]
        if not np.isfinite(entry) or len(path) < horizon:
            continue
        fwd[i] = path[-1] / entry - 1
        mae[i] = np.nanmin(path / entry - 1)
        mfe[i] = np.nanmax(path / entry - 1)
    idx = close.index
    return pd.Series(fwd, index=idx), pd.Series(mae, index=idx), pd.Series(mfe, index=idx)


def metric_row(name, sig, h, event_dates, data):
    return {
        "Market": name,
        "Signal": sig,
        "Horizon": h,
        "Events": int(len(data)),
        "AvgReturn": float(data["fwd"].mean()),
        "MedianReturn": float(data["fwd"].median()),
        "WinRate": float((data["fwd"] > 0).mean()),
        "HitPlus5": float((data["mfe"] >= 0.05).mean()),
        "AvgMAE": float(data["mae"].mean()),
        "MedianMAE": float(data["mae"].median()),
        "Correction10Prob": float((data["mae"] <= -0.10).mean()),
        "LastEvent": event_dates.max().strftime("%Y-%m-%d") if len(event_dates) else None,
    }


def summarize_events(name, x):
    rows = []
    path_cache = {h: future_path_stats(x["Close"], h) for h in HORIZONS}
    raw_signals = {sig: x[sig] for sig in SIGNALS}
    raw_signals.update({
        "D4_AND_DRAIN": x["D4"] & x["DRAIN"],
        "FTD_AND_THRUST": x["FTD"] & x["THRUST"],
        "RISK_OFF_2PLUS": (x[["D4", "DRAIN"]].astype(int).sum(axis=1) >= 2),
    })
    for sig, raw in raw_signals.items():
        mask = event_mask(raw)
        event_dates = x.index[mask]
        for h in HORIZONS:
            fwd, mae, mfe = path_cache[h]
            data = pd.DataFrame({"fwd": fwd[mask], "mae": mae[mask], "mfe": mfe[mask]}).dropna()
            if len(data):
                rows.append(metric_row(name, sig, h, event_dates, data))
    return rows


def benchmark_rows(name, x):
    rows = []
    for h in HORIZONS:
        fwd, mae, mfe = future_path_stats(x["Close"], h)
        data = pd.DataFrame({"fwd": fwd, "mae": mae, "mfe": mfe}).dropna()
        rows.append(metric_row(name, "ALL_DAYS_BASELINE", h, pd.DatetimeIndex([]), data))
    return rows


def add_lift(summary):
    base = summary[summary["Signal"] == "ALL_DAYS_BASELINE"][[
        "Market", "Horizon", "AvgReturn", "WinRate", "Correction10Prob"
    ]].rename(columns={
        "AvgReturn": "BaseAvgReturn",
        "WinRate": "BaseWinRate",
        "Correction10Prob": "BaseCorrection10Prob",
    })
    out = summary.merge(base, on=["Market", "Horizon"], how="left")
    out["ReturnLift"] = out["AvgReturn"] - out["BaseAvgReturn"]
    out["WinRateLift"] = out["WinRate"] - out["BaseWinRate"]
    out["Correction10Lift"] = out["Correction10Prob"] - out["BaseCorrection10Prob"]
    return out


def main():
    cfg = load_config()
    OUT_DIR.mkdir(exist_ok=True)
    all_rows = []
    coverage = []
    failures = []

    for name, m in cfg["markets"].items():
        print(f"\n=== {name}: fetch history ===")
        try:
            df = fetch_history(name, m)
            x = compute_signals(df, m["params"]).dropna(subset=["Close"]).copy()
            coverage.append({
                "Market": name,
                "Start": x.index.min().strftime("%Y-%m-%d"),
                "End": x.index.max().strftime("%Y-%m-%d"),
                "Rows": int(len(x)),
                "FlowSource": str(x["FlowSource"].iloc[-1]) if "FlowSource" in x else "unknown",
            })
            all_rows.extend(benchmark_rows(name, x))
            all_rows.extend(summarize_events(name, x))
        except Exception as e:
            failures.append({"Market": name, "Error": repr(e)})
            print(f"[ERROR] {name}: {e}")

    if not all_rows:
        raise RuntimeError(f"No markets completed. failures={failures}")

    summary = add_lift(pd.DataFrame(all_rows))
    coverage_df = pd.DataFrame(coverage)
    failures_df = pd.DataFrame(failures)
    summary.to_csv(OUT_DIR / "signal_summary.csv", index=False)
    coverage_df.to_csv(OUT_DIR / "coverage.csv", index=False)
    failures_df.to_csv(OUT_DIR / "failures.csv", index=False)
    (OUT_DIR / "signal_summary.json").write_text(
        json.dumps(summary.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    main20 = summary[(summary["Horizon"] == 20) & (summary["Signal"] != "ALL_DAYS_BASELINE")].copy()
    main20 = main20.sort_values(["Market", "ReturnLift"], ascending=[True, False])
    print("\n=== COVERAGE ===")
    print(coverage_df.to_string(index=False))
    if len(failures_df):
        print("\n=== FAILURES ===")
        print(failures_df.to_string(index=False))
    print("\n=== 20D SIGNAL SUMMARY ===")
    cols = ["Market", "Signal", "Events", "AvgReturn", "MedianReturn", "WinRate", "Correction10Prob", "ReturnLift", "Correction10Lift"]
    print(main20[cols].to_string(index=False))


if __name__ == "__main__":
    main()
