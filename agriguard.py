"""AgriGuard - field monitoring and water advice.

Install once:  pip install numpy pandas matplotlib
Run:           python agriguard.py
Note: crop values and the water formula are rough estimates, and the
starting rows are sample data.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")  # save charts without needing a screen
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise SystemExit(f"Missing library: {exc.name}. Run: pip install numpy pandas matplotlib")

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
CSV_PATH = BASE_DIR / "data" / "field_telemetry.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_PATH = OUTPUT_DIR / "hackathon_report.json"
ENRICHED_PATH = OUTPUT_DIR / "enriched_telemetry.csv"
DASHBOARD_PATH = OUTPUT_DIR / "agriguard_diagnostic_dashboard.png"


@dataclass(frozen=True)
class CropProfile:
    kc: float                   # water use multiplier
    root_zone_mm: float         # water the root zone can hold
    depletion_fraction: float   # share used before irrigating
    rainfall_efficiency: float  # share of rain entering the soil


CROPS = {
    "coffee": CropProfile(1.05, 120.0, 0.45, 0.75),
    "maize": CropProfile(1.18, 110.0, 0.50, 0.70),
    "teff": CropProfile(0.92, 85.0, 0.55, 0.72),
    "wheat": CropProfile(1.02, 95.0, 0.50, 0.74),
    "sorghum": CropProfile(0.88, 115.0, 0.55, 0.76),
}

# symptom: (domain, recommended action)
PLAYBOOKS = {
    "leaf_rust": ("Fungal disease", "Prune dense canopy, isolate hot-spot rows and log spread."),
    "berry_disease": ("Fungal disease", "Remove infected berries, avoid overhead watering, clean tools."),
    "stem_borer": ("Pest", "Remove infested stalks and check neighbouring rows."),
    "water_stress": ("Soil moisture", "Irrigate the root zone and mulch bare soil."),
    "healthy": ("Baseline", "Keep scouting regularly."),
}
FUNGAL = {"leaf_rust", "berry_disease"}

COLUMNS = ["date", "plot_id", "woreda", "crop", "symptom",
           "severity", "rainfall_mm", "temp_c", "humidity_pct"]
NUMERIC = ["severity", "rainfall_mm", "temp_c", "humidity_pct"]

SAMPLE_ROWS = [
    ["2026-11-01", "P-01", "Ambo", "coffee", "healthy", 1, 3.0, 21.0, 62],
    ["2026-11-02", "P-01", "Ambo", "coffee", "leaf_rust", 2, 14.0, 19.8, 78],
    ["2026-11-03", "P-01", "Ambo", "coffee", "leaf_rust", 3, 19.5, 19.1, 84],
    ["2026-11-04", "P-01", "Ambo", "coffee", "leaf_rust", 5, 24.0, 18.6, 88],
    ["2026-11-05", "P-02", "Ambo", "maize", "water_stress", 2, 0.0, 25.4, 45],
    ["2026-11-06", "P-02", "Ambo", "maize", "water_stress", 4, 0.0, 26.8, 41],
    ["2026-11-07", "P-02", "Ambo", "maize", "water_stress", 5, 1.0, 27.1, 39],
    ["2026-11-08", "P-03", "Ambo", "teff", "healthy", 1, 6.0, 21.8, 60],
    ["2026-11-09", "P-03", "Ambo", "teff", "stem_borer", 3, 2.0, 23.5, 55],
    ["2026-11-10", "P-01", "Ambo", "coffee", "berry_disease", 4, 16.0, 19.4, 82],
]


def ensure_data_file() -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0:
        with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
            writer.writerows(SAMPLE_ROWS)


def ask_number(msg: str, low: float, high: float, default: float, whole: bool = False):
    while True:
        raw = input(f"{msg} [{default}]: ").strip()
        try:
            value = float(raw) if raw else float(default)
        except ValueError:
            print("Please enter a number.")
            continue
        if not math.isfinite(value) or not low <= value <= high:
            print(f"Value must be between {low} and {high}.")
        elif whole and not value.is_integer():
            print("Please enter a whole number.")
        else:
            return int(value) if whole else value


def ask_choice(msg: str, choices, default: str) -> str:
    options = "/".join(choices)
    while True:
        value = input(f"{msg} ({options}) [{default}]: ").strip().lower() or default
        if value in choices:
            return value
        print("Please type one of the listed options.")


def ask_date() -> str:
    today = date.today().isoformat()
    while True:
        raw = input(f"Date YYYY-MM-DD [{today}]: ").strip() or today
        try:
            return datetime.strptime(raw, "%Y-%m-%d").date().isoformat()
        except ValueError:
            print("Invalid date. Example: 2026-12-14")


def add_record() -> None:
    print("\n--- New field observation ---")
    row = [
        ask_date(),
        input("Plot ID [P-01]: ").strip().upper() or "P-01",
        input("Woreda [Ambo]: ").strip() or "Ambo",
        ask_choice("Crop", list(CROPS), "coffee"),
        ask_choice("Symptom", list(PLAYBOOKS), "healthy"),
        ask_number("Severity", 1, 5, 1, whole=True),
        ask_number("Rainfall (mm)", 0, 1000, 0),
        ask_number("Temperature (C)", -15, 55, 21),
        ask_number("Humidity (%)", 0, 100, 65),
    ]
    text = CSV_PATH.read_text(encoding="utf-8-sig")
    header = [h.strip() for h in next(csv.reader(text.splitlines()), [])]
    record = dict(zip(COLUMNS, row))
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        if not text.endswith("\n"):
            f.write("\n")
        csv.writer(f).writerow([record.get(name, "") for name in header])
    print("Saved.")


def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig", skipinitialspace=True)
    df.columns = df.columns.str.strip()
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"CSV is missing columns: {', '.join(missing)}")

    total = len(df)
    df["date_dt"] = pd.to_datetime(df["date"], errors="coerce", format="%Y-%m-%d")
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for col in ["crop", "symptom"]:
        df[col] = df[col].fillna("").astype(str).str.strip().str.lower()

    valid = (df["date_dt"].notna() & df[NUMERIC].notna().all(axis=1)
             & df["crop"].isin(list(CROPS)) & df["symptom"].isin(list(PLAYBOOKS)))
    df = df[valid].copy()
    if total - len(df):
        print(f"Warning: skipped {total - len(df)} invalid row(s).")
    if df.empty:
        raise SystemExit(f"No valid rows to analyze. Check {CSV_PATH}")

    df["plot_id"] = df["plot_id"].fillna("P-00").astype(str).str.strip().str.upper()
    df["severity"] = df["severity"].clip(1, 5).round().astype(int)
    df["rainfall_mm"] = df["rainfall_mm"].clip(lower=0)
    df["temp_c"] = df["temp_c"].clip(-15, 55)
    df["humidity_pct"] = df["humidity_pct"].clip(0, 100)
    return df.sort_values(["date_dt", "plot_id"], kind="stable").reset_index(drop=True)


def robust_z(series: pd.Series, window: int = 4) -> pd.Series:
    values = series.to_numpy(dtype=float)
    scores = []
    for i, value in enumerate(values):
        win = values[max(0, i - window + 1): i + 1]
        median = np.median(win)
        mad = np.median(np.abs(win - median))
        std = np.std(win)
        if mad > 1e-6:
            z = 0.6745 * (value - median) / mad
        else:
            z = (value - median) / std if std > 1e-6 else 0.0
        scores.append(round(float(z), 2))
    return pd.Series(scores, index=series.index)


def analyze(df: pd.DataFrame, area_m2: float) -> pd.DataFrame:
    out = df.copy()
    by_plot = out.groupby("plot_id")["severity"]
    out["ewma_severity"] = by_plot.transform(lambda s: s.ewm(span=3, adjust=False).mean()).round(2)
    out["robust_z"] = by_plot.transform(robust_z)
    out["outbreak_flag"] = (out["robust_z"] >= 1.5) & (out["severity"] >= 4)

    state = {}  # plot -> (soil water, last date, rain already counted that day)
    moisture, irrigation, urgency = [], [], []

    for row in out.itertuples(index=False):
        crop = CROPS[row.crop]
        water, last_day, counted_rain = state.get(
            row.plot_id, (crop.root_zone_mm * 0.75, None, 0.0))

        days = 1 if last_day is None else (row.date_dt - last_day).days
        if days > 0:
            counted_rain = 0.0
        new_rain = max(0.0, row.rainfall_mm - counted_rain)
        counted_rain = max(counted_rain, row.rainfall_mm)

        heat = max(0.5, 1 + 0.03 * (row.temp_c - 20))
        water += new_rain * crop.rainfall_efficiency - 4.0 * crop.kc * heat * days
        water = max(0.0, min(crop.root_zone_mm, water))

        added = 0.0
        if water < crop.root_zone_mm * (1 - crop.depletion_fraction):
            target = crop.root_zone_mm * 0.85
            added = round(target - water, 2)
            water = target
        state[row.plot_id] = (water, row.date_dt, counted_rain)

        humid = 1 + max(0.0, (row.humidity_pct - 65) / 50) if row.symptom in FUNGAL else 1.0
        # a healthy record adds no disease urgency
        base = 0.0 if row.symptom == "healthy" else row.ewma_severity
        score = base * humid * (1.3 if row.outbreak_flag else 1.0) + added / 10

        moisture.append(round(water, 2))
        irrigation.append(added)
        urgency.append(round(score, 2))

    out["soil_moisture_mm"] = moisture
    out["irrigation_needed_mm"] = irrigation
    out["irrigation_liters"] = [int(round(mm * area_m2)) for mm in irrigation]  # 1 mm on 1 m2 = 1 L
    out["urgency_score"] = urgency
    return out


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    summary = data.groupby("symptom", as_index=False).agg(
        records=("severity", "size"),
        avg_severity=("severity", "mean"),
        avg_ewma=("ewma_severity", "mean"),
        outbreaks=("outbreak_flag", "sum"),
        total_irr_liters=("irrigation_liters", "sum"),
        avg_urgency=("urgency_score", "mean"),
    ).sort_values(["avg_urgency", "outbreaks", "records"], ascending=False).reset_index(drop=True)
    summary = summary.round({"avg_severity": 2, "avg_ewma": 2, "avg_urgency": 2})
    summary["domain"] = summary["symptom"].map(lambda s: PLAYBOOKS[s][0])
    summary["intervention"] = summary["symptom"].map(lambda s: PLAYBOOKS[s][1])
    return summary


def build_dashboard(data: pd.DataFrame, summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))

    axes[0].barh(summary["symptom"][::-1], summary["avg_urgency"][::-1], color="#1b5e20")
    axes[0].set_title("Mean urgency score by symptom")

    for plot, group in data.groupby("plot_id"):
        axes[1].plot(group["date_dt"], group["severity"], marker="o", label=plot)
        axes[2].plot(group["date_dt"], group["soil_moisture_mm"], marker="s", label=plot)
    flags = data[data["outbreak_flag"]]
    if not flags.empty:
        axes[1].scatter(flags["date_dt"], flags["severity"], color="red", s=110,
                        zorder=5, label="Outbreak")
    axes[1].set_title("Severity by plot")
    axes[2].set_title("Soil moisture (mm) by plot")
    for ax in axes[1:]:
        ax.legend()
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(DASHBOARD_PATH, dpi=150)
    plt.close(fig)


def save_outputs(data: pd.DataFrame, summary: pd.DataFrame, image: str | None) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data.drop(columns=["date_dt"]).to_csv(ENRICHED_PATH, index=False)
    if image is None:
        image_note = "No image given."
    elif Path(image).is_file():
        image_note = "Image found. No image model is attached yet, so it was not classified."
    else:
        image_note = "Image not found."
    report = {
        "total_records": len(data),
        "total_outbreak_flags": int(data["outbreak_flag"].sum()),
        "total_irrigation_liters": int(data["irrigation_liters"].sum()),
        "image_check": image_note,
        "top_priorities": summary.to_dict(orient="records"),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    build_dashboard(data, summary)
    print(f"\n{image_note}")


def main() -> None:
    print("=== AgriGuard: Smart Field & Water Engine ===")
    print("1) Analyze data\n2) Add a record, then analyze")
    mode = ask_choice("Select mode", ["1", "2"], "1")
    ensure_data_file()
    if mode == "2":
        add_record()

    area = ask_number("Plot area in square meters", 1, 1_000_000, 1000)
    image = input("Leaf image path (Enter to skip): ").strip().strip("\"'") or None

    data = analyze(load_data(), area)
    summary = summarize(data)
    save_outputs(data, summary, image)

    print("\n--- Priority ranking ---")
    cols = ["symptom", "records", "outbreaks", "total_irr_liters", "avg_urgency"]
    print(summary[cols].to_string(index=False))
    print("\n--- Recommended actions ---")
    for row in summary.itertuples():
        print(f"[{row.symptom}] {row.intervention}")
    print(f"\nFiles saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
    except PermissionError as exc:
        print(f"Cannot open {exc.filename}. Close it in Excel or other programs and try again.")