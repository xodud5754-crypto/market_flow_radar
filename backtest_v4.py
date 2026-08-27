import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_v3 import (
    HORIZONS,
    event_mask,
    fetch_history,
    future_path_stats,
    load_config,
)
from market_flow_quant import compute_signals

OUT_DIR = Path("backtest_v4_results")
MIN_RELIABLE_EVENTS = 20


def trimmed_mean(s, proportion=0.10):
    a = np.sort(pd.Series(s).dropna().to_numpy(dtype=float))
    if len(a) == 0:
        return np.nan
    k = int(len(a) * proportion)
    if k and len(a) > 2 * k:
        a = a[k:-k]
    return float(np.mean(a))


def bootstrap_mean_ci(s, n_boot=1000, seed=42):
    a = pd.Series(s).dropna().to_numpy(dtype=float)
    if len(a) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = rng.choice(a, size=len(a), replace=True).mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def periods_for(x):
    start = x.index.min()
    end = x.index.max()
    # A common recent holdout is used where possible. Crypto has a shorter history,
    # so 2022+ is used as its recent holdout automatically via the same date cut.
    return {
        "FULL": (start, end),
        "PRE2020": (start, pd.Timestamp("2019-12-31")),
        "2020_2023": (pd.Timestamp("2020-01-01"), pd.Timestamp("2023-12-31")),
        "2024_PLUS": (pd.Timestamp("2024-01-01"), end),
    }


def signal_map(x):
    result = {
        "FTD": x["FTD"],
        "D4": x["D4"],
        "THRUST": x["THRUST"],
        "DRAIN": x["DRAIN"],
        "CLIMAX_ANY": x["CLIMAX"],
        "SELLING_CLIMAX": x["CLIMAX_TYPE"].eq("SELLING_CLIMAX"),
        "BUYING_CLIMAX": x["CLIMAX_TYPE"].eq("BUYING_CLIMAX"),
        "EXPANSION_DOWN": x["CLIMAX_TYPE"].eq("EXPANSION_DOWN"),
        "EXPANSION_UP": x["CLIMAX_TYPE"].eq("EXPANSION_UP"),
        "D4_AND_DRAIN": x["D4"] & x["DRAIN"],
        "FTD_AND_THRUST": x["FTD"] & x["THRUST"],
        "SCORE_RISK_OFF": x["Score"] <= -40,
        "SCORE_RISK_ON": x["Score"] >= 40,
    }
    return result


def baseline_metrics(x, horizon, period_mask):
    fwd, mae, mfe = future_path_stats(x["Close"], horizon)
    d = pd.DataFrame({"fwd": fwd[period_mask], "mae": mae[period_mask], "mfe": mfe[period_mask]}).dropna()
    return {
        "BaseAvgReturn": float(d["fwd"].mean()) if len(d) else np.nan,
        "BaseWinRate": float((d["fwd"] > 0).mean()) if len(d) else np.nan,
        "BaseCorrection10Prob": float((d["mae"] <= -0.10).mean()) if len(d) else np.nan,
    }


def evaluate_market(name, x):
    rows = []
    paths = {h: future_path_stats(x["Close"], h) for h in HORIZONS}
    sigs = signal_map(x)

    for period_name, (start, end) in periods_for(x).items():
        period_mask = pd.Series((x.index >= start) & (x.index <= end), index=x.index)
        if int(period_mask.sum()) < 100:
            continue

        for h in HORIZONS:
            base = baseline_metrics(x, h, period_mask)
            fwd, mae, mfe = paths[h]

            for sig_name, raw in sigs.items():
                mask = event_mask(raw) & period_mask
                d = pd.DataFrame({"fwd": fwd[mask], "mae": mae[mask], "mfe": mfe[mask]}).dropna()
                if not len(d):
                    continue
                ci_lo, ci_hi = bootstrap_mean_ci(d["fwd"])
                avg = float(d["fwd"].mean())
                win = float((d["fwd"] > 0).mean())
                corr = float((d["mae"] <= -0.10).mean())
                rows.append({
                    "Market": name,
                    "Period": period_name,
                    "Signal": sig_name,
                    "Horizon": h,
                    "Events": int(len(d)),
                    "SampleQuality": "RELIABLE" if len(d) >= MIN_RELIABLE_EVENTS else "LOW_SAMPLE",
                    "AvgReturn": avg,
                    "TrimmedMeanReturn": trimmed_mean(d["fwd"]),
                    "MedianReturn": float(d["fwd"].median()),
                    "MeanCI95Low": ci_lo,
                    "MeanCI95High": ci_hi,
                    "WinRate": win,
                    "HitPlus5": float((d["mfe"] >= 0.05).mean()),
                    "Correction10Prob": corr,
                    "ReturnLift": avg - base["BaseAvgReturn"],
                    "WinRateLift": win - base["BaseWinRate"],
                    "Correction10Lift": corr - base["BaseCorrection10Prob"],
                })
    return rows


def classify_signal(row):
    if row["SampleQuality"] != "RELIABLE":
        return "INSUFFICIENT_SAMPLE"
    # Direction-agnostic evidence label: positive lift + CI above zero is strong bullish evidence;
    # negative lift + increased correction risk is useful bearish/risk evidence.
    if row["ReturnLift"] > 0 and pd.notna(row["MeanCI95Low"]) and row["MeanCI95Low"] > 0:
        return "ROBUST_POSITIVE"
    if row["ReturnLift"] < 0 and row["Correction10Lift"] > 0:
        return "RISK_WARNING"
    if abs(row["ReturnLift"]) < 0.005:
        return "WEAK"
    return "MIXED"


def main():
    cfg = load_config()
    OUT_DIR.mkdir(exist_ok=True)
    all_rows = []
    coverage = []
    failures = []

    for name, m in cfg["markets"].items():
        print(f"\n=== V4 {name} ===")
        try:
            df = fetch_history(name, m)
            x = compute_signals(df, m["params"]).dropna(subset=["Close"]).copy()
            coverage.append({
                "Market": name,
                "Start": x.index.min().strftime("%Y-%m-%d"),
                "End": x.index.max().strftime("%Y-%m-%d"),
                "Rows": len(x),
                "FlowSource": str(x["FlowSource"].iloc[-1]),
            })
            all_rows.extend(evaluate_market(name, x))
        except Exception as e:
            failures.append({"Market": name, "Error": repr(e)})
            print(f"[ERROR] {name}: {e}")

    if not all_rows:
        raise RuntimeError(f"V4 produced no results: {failures}")

    result = pd.DataFrame(all_rows)
    result["Evidence"] = result.apply(classify_signal, axis=1)
    result.to_csv(OUT_DIR / "v4_signal_validation.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT_DIR / "coverage.csv", index=False)
    pd.DataFrame(failures).to_csv(OUT_DIR / "failures.csv", index=False)
    (OUT_DIR / "v4_signal_validation.json").write_text(
        json.dumps(result.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    focus = result[(result["Period"] == "FULL") & (result["Horizon"] == 20)].copy()
    focus = focus.sort_values(["Market", "SampleQuality", "ReturnLift"], ascending=[True, True, False])
    print("\n=== V4 FULL / 20D ===")
    cols = [
        "Market", "Signal", "Events", "SampleQuality", "AvgReturn", "TrimmedMeanReturn",
        "MedianReturn", "MeanCI95Low", "MeanCI95High", "WinRate", "Correction10Prob",
        "ReturnLift", "Correction10Lift", "Evidence"
    ]
    print(focus[cols].to_string(index=False))

    holdout = result[(result["Period"] == "2024_PLUS") & (result["Horizon"] == 20)].copy()
    holdout = holdout.sort_values(["Market", "ReturnLift"], ascending=[True, False])
    print("\n=== V4 2024+ HOLDOUT / 20D ===")
    print(holdout[cols].to_string(index=False))


if __name__ == "__main__":
    main()
