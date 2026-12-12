import json
import logging
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

CLUSTER_CANDIDATE_COLS = [
    "hour",
    "traffic_volume",
    "is_rush_hour",
    "is_weekend",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main_code",
    "is_severe_weather",
    "is_low_visibility",
    "is_risky_weather",
]


def interpret_cluster(row: pd.Series, overall_vol_mean: float) -> str:
    vol = row.get("traffic_volume_mean", 0.0)
    hour = row.get("hour_mean", 12.0)
    weekend_rate = row.get("is_weekend_mean", 0.0)
    risky_rate = row.get("is_risky_weather_mean", 0.0)
    severe_rate = row.get("is_severe_weather_mean", 0.0)
    rush_rate = row.get("is_rush_hour_mean", 0.0)

    if severe_rate > 0.3 or risky_rate > 0.5:
        weather_tag = "Adverse / High-Risk Weather"
    else:
        weather_tag = "Normal / Mild Weather"

    if vol >= overall_vol_mean * 1.25 and rush_rate >= 0.4:
        traffic_tag = "Peak Commuter Congestion"
    elif vol >= overall_vol_mean * 1.05:
        traffic_tag = "Busy Daytime Flow"
    elif vol <= overall_vol_mean * 0.55:
        traffic_tag = "Off-Peak / Late-Night Light Traffic"
    else:
        traffic_tag = "Moderate Steady Traffic"

    if weekend_rate >= 0.5:
        day_tag = "Weekend-Dominated"
    elif hour < 6 or hour >= 22:
        day_tag = "Overnight Window"
    else:
        day_tag = "Weekday-Dominated"

    return f"{traffic_tag} ({day_tag}, {weather_tag})"


def run_kmeans_clustering(
    df: pd.DataFrame, models_dir: Path, outputs_dir: Path
) -> dict:
    available_cols = [c for c in CLUSTER_CANDIDATE_COLS if c in df.columns]
    logger.info(f"Running K-Means clustering using features: {available_cols}")

    X_cluster = df[available_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    # Evaluate k from 2 to 6 using a deterministic subsample for fast silhouette scoring
    rng = np.random.default_rng(42)
    sample_size = min(8000, len(X_scaled))
    sample_idx = rng.choice(len(X_scaled), size=sample_size, replace=False)
    X_sample = X_scaled[sample_idx]

    k_evaluations = []
    best_k = 4
    best_sil = -1.0

    for k in range(2, 7):
        km_tmp = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels_full = km_tmp.fit_predict(X_scaled)
        sil = float(silhouette_score(X_sample, labels_full[sample_idx]))
        inertia = float(km_tmp.inertia_)
        k_evaluations.append({"k": k, "inertia": inertia, "silhouette_score": sil})
        logger.info(f"K-Means k={k}: inertia={inertia:.2f}, silhouette={sil:.4f}")

        # Prefer k >= 3 for richer traffic regime separation while maximizing silhouette
        if k >= 3 and sil > best_sil:
            best_sil = sil
            best_k = k

    logger.info(f"Selected optimal cluster count k={best_k} (silhouette={best_sil:.4f}).")
    final_km = KMeans(n_clusters=best_k, n_init=15, random_state=42)
    cluster_labels = final_km.fit_predict(X_scaled)

    # Save K-Means bundle immediately
    km_bundle_path = models_dir / "kmeans_traffic_clusters.joblib"
    joblib.dump(
        {"scaler": scaler, "kmeans": final_km, "features": available_cols},
        km_bundle_path,
    )
    logger.info(f"Saved K-Means model bundle immediately to: {km_bundle_path}")

    df_clustered = df.copy()
    df_clustered["traffic_cluster"] = cluster_labels

    overall_vol_mean = float(df_clustered["traffic_volume"].mean())
    profile_rows = []
    for cid in sorted(df_clustered["traffic_cluster"].unique()):
        sub = df_clustered[df_clustered["traffic_cluster"] == cid]
        row_dict = {
            "cluster_id": int(cid),
            "row_count": int(len(sub)),
            "share_pct": round(float(len(sub) / len(df_clustered) * 100.0), 2),
        }
        for col in available_cols:
            row_dict[f"{col}_mean"] = round(float(sub[col].mean()), 3)
        if "high_risk" in sub.columns:
            row_dict["high_risk_rate"] = round(float(sub["high_risk"].mean()), 4)
        row_dict["interpretation"] = interpret_cluster(
            pd.Series(row_dict), overall_vol_mean
        )
        profile_rows.append(row_dict)

    profiles_df = pd.DataFrame(profile_rows)
    profiles_csv_path = outputs_dir / "task2_cluster_profiles.csv"
    profiles_df.to_csv(profiles_csv_path, index=False)
    logger.info(f"Saved cluster profiles CSV immediately to: {profiles_csv_path}")

    return {
        "features_used": available_cols,
        "k_evaluations": k_evaluations,
        "selected_k": int(best_k),
        "selected_silhouette": round(float(best_sil), 4),
        "cluster_profiles": profile_rows,
    }


def discretize_traffic_transactions(df: pd.DataFrame) -> pd.DataFrame:
    tx = pd.DataFrame(index=df.index)

    # 1. Time of day bucket
    hour = pd.to_numeric(df["hour"], errors="coerce").fillna(0)
    time_bins = [-1, 5, 9, 14, 18, 23]
    time_labels = [
        "Time=Night_00_05",
        "Time=Morning_Rush_06_09",
        "Time=Midday_10_14",
        "Time=Evening_Rush_15_18",
        "Time=Evening_Late_19_23",
    ]
    tx["time_of_day"] = pd.cut(hour, bins=time_bins, labels=time_labels).astype(str)

    # 2. Weekday vs Weekend
    is_weekend = pd.to_numeric(df["is_weekend"], errors="coerce").fillna(0).astype(int)
    tx["day_type"] = np.where(is_weekend == 1, "Day=Weekend", "Day=Weekday")

    # 3. Weather severity / condition
    rain = pd.to_numeric(df.get("rain_1h", 0), errors="coerce").fillna(0.0)
    snow = pd.to_numeric(df.get("snow_1h", 0), errors="coerce").fillna(0.0)
    severe = pd.to_numeric(df.get("is_severe_weather", 0), errors="coerce").fillna(0)
    low_vis = pd.to_numeric(df.get("is_low_visibility", 0), errors="coerce").fillna(0)
    clouds = pd.to_numeric(df.get("clouds_all", 0), errors="coerce").fillna(0.0)

    weather_cond = np.full(len(df), "Weather=Clear_Mild", dtype=object)
    weather_cond[clouds >= 50] = "Weather=Cloudy_Overcast"
    weather_cond[(rain > 0) | (low_vis == 1)] = "Weather=Rain_or_LowVis"
    weather_cond[(snow > 0) | (severe == 1)] = "Weather=Severe_Storm_Snow"
    tx["weather_condition"] = weather_cond

    # 4. Target Consequent: Congestion Level (tertiles of traffic_volume)
    vol = pd.to_numeric(df["traffic_volume"], errors="coerce").fillna(0.0)
    q33, q67 = float(vol.quantile(0.333)), float(vol.quantile(0.667))
    congestion = np.where(
        vol >= q67,
        "Congestion=High",
        np.where(vol >= q33, "Congestion=Moderate", "Congestion=Low"),
    )
    tx["congestion_level"] = congestion

    return tx, {"low_moderate_cutoff": round(q33, 1), "moderate_high_cutoff": round(q67, 1)}


def explain_rule_plain_language(antecedents: tuple[str, ...], consequent: str, support: float, confidence: float, lift: float) -> str:
    clean_ant = [a.split("=", 1)[1].replace("_", " ") for a in antecedents]
    clean_cons = consequent.split("=", 1)[1].replace("_", " ")
    cond_text = " + ".join(clean_ant)
    return (
        f"When traffic occurs during [{cond_text}], the congestion level is '{clean_cons}' "
        f"{confidence * 100:.1f}% of the time (occurring in {support * 100:.1f}% of all hours), "
        f"which is {lift:.2f}x more likely than random baseline."
    )


def mine_congestion_rules(
    df: pd.DataFrame, outputs_dir: Path, min_support: float = 0.02, min_confidence: float = 0.50
) -> dict:
    logger.info("Discretizing variables for Association Rule Mining...")
    tx, cutoffs = discretize_traffic_transactions(df)
    n_total = len(tx)

    antecedent_cols = ["time_of_day", "day_type", "weather_condition"]
    consequent_col = "congestion_level"

    # Precompute item frequencies
    item_counts: dict[str, int] = {}
    for col in antecedent_cols + [consequent_col]:
        for val, cnt in tx[col].value_counts().items():
            item_counts[str(val)] = int(cnt)

    # Generate candidate rules of length 1, 2, and 3 antecedents predicting congestion_level
    rules = []
    for r_len in range(1, len(antecedent_cols) + 1):
        for col_subset in combinations(antecedent_cols, r_len):
            grouped = (
                tx.groupby(list(col_subset) + [consequent_col])
                .size()
                .reset_index(name="joint_count")
            )
            ant_grouped = (
                tx.groupby(list(col_subset))
                .size()
                .reset_index(name="ant_count")
            )
            merged = pd.merge(grouped, ant_grouped, on=list(col_subset), how="inner")

            for _, row in merged.iterrows():
                ant_items = tuple(str(row[c]) for c in col_subset)
                cons_item = str(row[consequent_col])
                joint_cnt = int(row["joint_count"])
                ant_cnt = int(row["ant_count"])
                cons_cnt = item_counts[cons_item]

                support = joint_cnt / n_total
                confidence = joint_cnt / ant_cnt
                cons_support = cons_cnt / n_total
                lift = confidence / cons_support if cons_support > 0 else 0.0

                if support >= min_support and confidence >= min_confidence and lift > 1.0:
                    rules.append(
                        {
                            "antecedents": " & ".join(ant_items),
                            "consequent": cons_item,
                            "support": round(float(support), 4),
                            "confidence": round(float(confidence), 4),
                            "lift": round(float(lift), 4),
                            "plain_language_explanation": explain_rule_plain_language(
                                ant_items, cons_item, support, confidence, lift
                            ),
                        }
                    )

    rules_df = pd.DataFrame(rules)
    if not rules_df.empty:
        rules_df = rules_df.sort_values(
            by=["lift", "confidence", "support"], ascending=[False, False, False]
        ).reset_index(drop=True)

    rules_csv_path = outputs_dir / "task2_association_rules.csv"
    rules_df.to_csv(rules_csv_path, index=False)
    logger.info(
        f"Saved {len(rules_df)} association rules immediately to: {rules_csv_path}"
    )

    top_overall = rules_df.head(10).to_dict(orient="records") if not rules_df.empty else []
    top_high_cong = (
        rules_df[rules_df["consequent"] == "Congestion=High"]
        .head(5)
        .to_dict(orient="records")
        if not rules_df.empty
        else []
    )

    return {
        "congestion_volume_cutoffs": cutoffs,
        "min_support": min_support,
        "min_confidence": min_confidence,
        "total_rules_found": int(len(rules_df)),
        "top_10_rules_by_lift": top_overall,
        "top_5_high_congestion_rules": top_high_cong,
    }


def run_task2_unsupervised(
    data_path: Path, models_dir: Path, outputs_dir: Path
) -> dict:
    logger.info(f"Loading prepared dataset from: {data_path}")
    df = pd.read_csv(data_path)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    kmeans_summary = run_kmeans_clustering(df, models_dir, outputs_dir)
    assoc_summary = mine_congestion_rules(df, outputs_dir)

    summary = {
        "kmeans_clustering": kmeans_summary,
        "association_rule_mining": assoc_summary,
    }
    summary_path = outputs_dir / "task2_unsupervised.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Saved Task 2 summary JSON immediately to: {summary_path}")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    run_task2_unsupervised(
        data_path=root / "data" / "processed" / "prepared_traffic_data.csv",
        models_dir=root / "models",
        outputs_dir=root / "outputs",
    )
