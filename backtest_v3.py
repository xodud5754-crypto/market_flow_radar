import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from market_flow_quant import (
    compute_signals,
    fetch_coinbase_daily,
    fetch_krx,
    fetch_us_index_with_etf_volume,
)

CONFIG_PATH = "config.yaml"
OUT_DIR = Path("backtest_results")
HORIZONS = [5, 20, 60]
SIGNALS = ["FTD", "D4", "THRUST", "DRAIN", "CLIMAX"]


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_history(name, m):
    source = m["source"]
    if source == "krx":
        # Existing fetcher requests ~800 calendar days. For V3, use Yahoo fallback history
        # when pykrx long history is not available through the current helper.
        from market_flow_quant import fetch_yfinance, normalize_cols
        try:
            from pykrx import stock
            end = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y%m%d")
            start = "20100101"
            raw = stock.get_index_ohlcv_by_date(start, end, m["krx_ticker"])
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
        # Coinbase helper is intentionally bounded in the live engine.
        # Pull up to ~3000 daily candles for research; endpoint pagination handles chunks.
        return fetch_coinbase_daily(m["product_id"], days=3000)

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
    return (
        pd.Series(fwd, index=idx),
        pd.Series(mae, index=idx),
        pd.Series(mfe, index=idx),
    )


def summarize_events(name, x):
    rows = []
    path_cache = {h: future_path_stats(x["Close"], h) for h in HORIZONS}

    for sig in SIGNALS:
        mask = event_mask(x[sig])
        event_dates = x.index[mask]
        for h in HORIZONS:
            fwd, mae, mfe = path_cache[h]
            data = pd.DataFrame({"fwd": fwd[mask], "mae": mae[mask], "mfe": mfe[mask]}).dropna()
            if len(data) == 0:
                continue
            rows.append({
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
            })

    # Composite transitions are intentionally explicit and easy to audit.
    combos = {
        "D4_AND_DRAIN": x["D4"] & x["DRAIN"],
        "FTD_AND_THRUST": x["FTD"] & x["THRUST"],
        "RISK_OFF_2PLUS": (x[["D4", "DRAIN"]].astype(int).sum(axis=1) >= 2),
    }
    for sig, raw in combos.items():
        mask = event_mask(raw)
        event_dates = x.index[mask]
        for h in HORIZONS:
            fwd, mae, mfe = path_cache[h]
            data = pd.DataFrame({"fwd": fwd[mask], "mae": mae[mask], "mfe": mfe[mask]}).dropna()
            if len(data) == 0:
                continue
            rows.append({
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
            })
    return rows


def benchmark_rows(name, x):
    rows = []
    for h in HORIZONS:
        fwd, mae, mfe = future_path_stats(x["Close"], h)
        data = pd.DataFrame({"fwd": fwd, "mae": mae, "mfe": mfe}).dropna()
        rows.append({
            "Market": name,
            "Signal": "ALL_DAYS_BASELINE",
            "Horizon": h,
            "Events": int(len(data)),
            "AvgReturn": float(data["fwd"].mean()),
            "MedianReturn": float(data["fwd"].median()),
            "WinRate": float((data["fwd"] > 0).mean()),
            "HitPlus5": float((data["mfe"] >= 0.05).mean()),
            "AvgMAE": float(data["mae"].mean()),
            "MedianMAE": float(data["mae"].median()),
            "Correction10Prob": float((data["mae"] <= -0.10).mean()),
            "LastEvent": None,
        })
    return rows


def add_lift(summary: pd.DataFrame):
    base = summary[summary["Signal"] == "ALL_DAYS_BASELINE"].copy()
    base = base[["Market", "Horizon", "AvgReturn", "WinRate", "Correction10Prob"]].rename(columns={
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

    for name, m in cfg["markets"].items():
        print(f"\n=== {name}: fetch history ===")
        df = fetch_history(name, m)
        x = compute_signals(df, m["params"])
        x = x.dropna(subset=["Close"]).copy()
        coverage.append({
            "Market": name,
            "Start": x.index.min().strftime("%Y-%m-%d"),
            "End": x.index.max().strftime("%Y-%m-%d"),
            "Rows": int(len(x)),
            "FlowSource": str(x["FlowSource"].iloc[-1]) if "FlowSource" in x else "unknown",
        })
        all_rows.extend(benchmark_rows(name, x))
        all_rows.extend(summarize_events(name, x))

    summary = add_lift(pd.DataFrame(all_rows))
    coverage_df = pd.DataFrame(coverage)

    summary.to_csv(OUT_DIR / "signal_summary.csv", index=False)
    coverage_df.to_csv(OUT_DIR / "coverage.csv", index=False)
    (OUT_DIR / "signal_summary.json").write_text(
        json.dumps(summary.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Human-readable shortlist: 20D is the main tactical horizon.
    main20 = summary[(summary["Horizon"] == 20) & (summary["Signal"] != "ALL_DAYS_BASELINE")].copy()
    main20 = main20.sort_values(["Market", "ReturnLift"], ascending=[True, False])
    print("\n=== COVERAGE ===")
    print(coverage_df.to_string(index=False))
    print("\n=== 20D SIGNAL SUMMARY ===")
    cols = ["Market", "Signal", "Events", "AvgReturn", "MedianReturn", "WinRate", "Correction10Prob", "ReturnLift", "Correction10Lift"]
    print(main20[cols].to_string(index=False))


if __name__ == "__main__":
    main()
