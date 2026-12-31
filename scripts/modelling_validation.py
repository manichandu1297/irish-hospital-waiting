#!/usr/bin/env python3
"""Validation and modelling for the Irish Hospital Waiting project.

Reads the committed CSVs in data/ and:

1. Reconciles the dataset versions (processed vs updated vs
   feature-engineered) and checks the 2025 open-data files against the
   2025 rows in the processed dataset.
2. Replicates the Notebook 08 SQL logic in pandas: dimension sizes, the
   fact-table join on HIPE + name + group (11,227 rows), and the Q1
   by-year aggregates the SQL returns.
3. Recomputes the headline EDA values (band-sum discrepancy, mean/median
   entries per record, Galway trend) and the pressure distribution.
4. Runs the t+3 high-pressure modelling:
   - cohorts (hospital x Adult/Child x OP/IPDC) calendar-reindexed
     monthly before any lag/target construction, so shift() means
     calendar months;
   - "High" threshold = 75th percentile of normalised pressure in the
     train period only (2019-2022);
   - two feature framings: (a) current-state + persistence, (b) strict
     lag-only (no current-month determinants of pressure);
   - temporal split train 2019-22 / validation 2023-24 / test 2025
     (split by feature month t; target is High at t+3);
   - fixed hyperparameters, no tuning on validation; the recall-target
     threshold is chosen from expanding-window out-of-fold predictions
     inside the train period only;
   - F1 / precision / recall / ROC-AUC / PR-AUC plus persistence and
     rule baselines on validation and test;
   - duplicate features (Total_Waiting_Volume = Total/1000,
     Categorized_Sum, Weighted_Waiting_Pressure) and the numeric HIPE
     code excluded.

This is a retrospective prototype, not a deployed service.

Usage:
    python scripts/modelling_validation.py [data_dir] [output_json]

Defaults: data_dir = ../data relative to this script, output =
modelling_results.json next to this script.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
BANDS = ["0-6 Months", "6-12 Months", "12-18 Months", "18 Months +"]
COHORT = ["HospitalName", "Adult_Child", "CaseType"]


def metrics(y_true, y_pred, y_proba=None):
    out = {
        "n": int(len(y_true)),
        "prevalence": float(np.mean(y_true)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "confusion_tn_fp_fn_tp": [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()],
    }
    if y_proba is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        out["pr_auc"] = float(average_precision_score(y_true, y_proba))
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "data")
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "modelling_results.json")
    R = {}

    proc = pd.read_csv(os.path.join(data_dir, "Processed_OP_IPDC_by_Hospital.csv"))
    upd = pd.read_csv(os.path.join(data_dir, "Processed_OP_IPDC_by_Hospital_updated.csv"))
    feat = pd.read_csv(os.path.join(data_dir, "feature_engineered_hospital_data.csv"))
    op25 = pd.read_csv(os.path.join(data_dir, "OpenData_OPNational01_2025.csv"))
    ipdc25 = pd.read_csv(os.path.join(data_dir, "OpenData_IPDCNational01_2025.csv"))

    # ------------------------------------------------------------------
    # 1. Version reconciliation / provenance checks
    # ------------------------------------------------------------------
    key = COHORT + ["Year", "Month"]
    R["versions"] = {
        "processed": {"shape": list(proc.shape), "hospitals": int(proc.HospitalName.nunique()),
                      "hipe_codes": int(proc.Hospital_HIPE.nunique()),
                      "groups": int(proc.Hospital_Group.nunique()),
                      "months": int(proc[["Year", "Month"]].drop_duplicates().shape[0]),
                      "year_counts": {str(k): int(v) for k, v in proc.Year.value_counts().sort_index().items()}},
        "updated": {"shape": list(upd.shape), "hospitals": int(upd.HospitalName.nunique())},
        "feature_engineered": {"shape": list(feat.shape), "hospitals": int(feat.HospitalName.nunique()),
                               "year_counts": {str(k): int(v) for k, v in feat.Year.value_counts().sort_index().items()}},
        "processed_vs_updated_identical_keys": bool(
            set(map(tuple, proc[key].astype(str).values)) == set(map(tuple, upd[key].astype(str).values))),
        "processed_snapshot_sums_by_casetype": {str(k): int(v) for k, v in proc.groupby("CaseType")["Total"].sum().items()},
        "updated_snapshot_sums_by_casetype": {str(k): int(v) for k, v in upd.groupby("CaseType")["Total"].sum().items()},
    }
    # 2025 files vs the 2025 rows already inside the processed dataset
    new25 = pd.concat([op25.assign(CaseType="OP"), ipdc25.assign(CaseType="IPDC")], ignore_index=True)
    for c in BANDS + ["Total"]:
        new25[c] = pd.to_numeric(new25[c].astype(str).str.replace(",", ""), errors="coerce")
    new25["Month"] = pd.to_datetime(new25["ArchiveDate"], dayfirst=True).dt.month
    new25["Year"] = pd.to_datetime(new25["ArchiveDate"], dayfirst=True).dt.year
    p25 = proc[proc.Year == 2025]
    merged = new25.merge(p25, on=key, suffixes=("_new", "_proc"), how="outer", indicator=True)
    both = merged[merged._merge == "both"]
    R["ingestion_2025"] = {
        "op_rows": int(len(op25)), "ipdc_rows": int(len(ipdc25)),
        "archive_months_2025": sorted(new25.Month.unique().astype(int).tolist()),
        "processed_2025_rows": int(len(p25)),
        "keys_in_both": int(len(both)),
        "keys_only_in_2025_files": int((merged._merge == "left_only").sum()),
        "keys_only_in_processed_2025": int((merged._merge == "right_only").sum()),
        "total_value_mismatches_on_shared_keys": int((both["Total_new"] != both["Total_proc"]).sum()),
        "band_value_mismatches_on_shared_keys": int(
            sum((both[f"{b}_new"] != both[f"{b}_proc"]).sum() for b in BANDS)),
        "only_in_2025_files_sample": merged[merged._merge == "left_only"][key].head(10).astype(str).values.tolist(),
        "only_in_processed_sample": merged[merged._merge == "right_only"][key].head(10).astype(str).values.tolist(),
    }
    # HIPE codes shared by two hospital names + the aggregate pseudo-hospital
    hipe_map = proc.groupby("Hospital_HIPE")["HospitalName"].unique()
    R["hipe_shared"] = {str(k): sorted(v.tolist()) for k, v in hipe_map[hipe_map.apply(len) > 1].items()}
    svh = proc[proc.HospitalName == "Small Volume Hospitals"]
    R["small_volume_hospitals"] = {
        "rows": int(len(svh)), "hipe": sorted(svh.Hospital_HIPE.unique().astype(int).tolist()),
        "groups": sorted(svh.Hospital_Group.unique().tolist()),
        "years": sorted(svh.Year.unique().astype(int).tolist()),
        "case_types": sorted(svh.CaseType.unique().tolist()),
        "adult_child": sorted(svh.Adult_Child.unique().tolist()),
    }
    months_present = sorted((proc.Year * 12 + proc.Month).unique().tolist())
    all_months = list(range(months_present[0], months_present[-1] + 1))
    R["calendar"] = {
        "first_month": f"{proc.Year.min()}-{proc[proc.Year == proc.Year.min()].Month.min():02d}",
        "last_month": f"{proc.Year.max()}-{proc[proc.Year == proc.Year.max()].Month.max():02d}",
        "distinct_months_present": len(months_present),
        "months_missing_entirely": [f"{(m - 1) // 12}-{(m - 1) % 12 + 1:02d}" for m in all_months if m not in months_present],
    }

    # ------------------------------------------------------------------
    # 2. SQL logic replication (Notebook 08)
    # ------------------------------------------------------------------
    dim_hosp = proc[["Hospital_HIPE", "HospitalName", "Hospital_Group"]].drop_duplicates()
    # HIPE alone is not unique (5 codes shared by two names), so the fact
    # join uses HIPE + name + group and returns one row per staging row.
    fact = proc.merge(dim_hosp, on=["Hospital_HIPE", "HospitalName", "Hospital_Group"])
    q1 = (proc.groupby("Year")
          .agg(records=("Total", "size"),
               snapshot_sum=("Total", "sum"),
               avg_long_wait_pct=("Long_Wait_Rate", "mean"),
               avg_severe_delay_pct=("Severe_Delay_Rate", "mean"),
               avg_pressure=("Normalized_Waiting_Pressure", "mean"),
               high_records=("Pressure_Level", lambda s: int((s == "High").sum())))
          .reset_index())
    R["sql_replication"] = {
        "staging_rows": int(len(proc)),
        "dim_hospital_rows": int(len(dim_hosp)),
        "fact_rows_join_on_hipe_name_group": int(len(fact)),
        "rate_columns_are_already_percent": {
            "long_wait_rate_min": float(proc.Long_Wait_Rate.min()),
            "long_wait_rate_max": float(proc.Long_Wait_Rate.max()),
            "severe_delay_rate_max": float(proc.Severe_Delay_Rate.max()),
        },
        "q1_by_year": [
            {"year": int(r.Year), "records": int(r.records),
             "sum_of_monthly_snapshots_not_unique_patients": int(r.snapshot_sum),
             "avg_long_wait_pct": round(float(r.avg_long_wait_pct), 2),
             "avg_severe_delay_pct": round(float(r.avg_severe_delay_pct), 2),
             "avg_normalized_pressure": round(float(r.avg_pressure), 3),
             "high_pressure_records": int(r.high_records)}
            for r in q1.itertuples()],
    }

    # ------------------------------------------------------------------
    # 3. Headline EDA values
    # ------------------------------------------------------------------
    band_sum = proc[BANDS].sum(axis=1)
    diff = band_sum - proc["Total"]
    galway = proc[proc.HospitalName == "Galway University Hospitals"]
    g_monthly = galway.groupby(["Year", "Month"])["Total"].sum().reset_index()
    g_monthly["t"] = g_monthly.Year * 12 + g_monthly.Month
    slope_calendar = float(np.polyfit(g_monthly.t - g_monthly.t.min(), g_monthly.Total, 1)[0])
    slope_row_index = float(np.polyfit(np.arange(len(g_monthly)), g_monthly.Total, 1)[0])
    R["eda_checks"] = {
        "band_sum_neq_total_rows": int((diff != 0).sum()),
        "band_sum_neq_total_pct": float((diff != 0).mean() * 100),
        "band_diff_min": int(diff.min()), "band_diff_max": int(diff.max()),
        "band_absdiff_gt2_rows": int((diff.abs() > 2).sum()),
        "total_mean": float(proc.Total.mean()), "total_median": float(proc.Total.median()),
        "pressure_split_pct": {str(k): float(v) for k, v in
                               (proc.Pressure_Level.value_counts(normalize=True) * 100).items()},
        "galway_mean_total_per_record": float(galway.Total.mean()),
        "galway_records": int(len(galway)),
        "galway_monthly_sum_slope_per_calendar_month": slope_calendar,
        "galway_monthly_sum_slope_per_observed_row": slope_row_index,
        "galway_months_observed": int(len(g_monthly)),
    }

    # Normalised pressure from its definition (band weights 1-4 over
    # Total); the stored column matches this to 3-decimal rounding in
    # every year, including 2025.
    weighted = proc[BANDS].values @ np.array([1, 2, 3, 4])
    proc["nwp_recomputed"] = weighted / proc["Total"].replace(0, np.nan)
    p25n = proc[proc.Year == 2025]
    R["pressure_summary"] = {
        "definition": "band-weighted score (weights 1-4) divided by Total, rounded to 3 decimals",
        "max_abs_stored_vs_recomputed": float(
            (proc.nwp_recomputed - proc.Normalized_Waiting_Pressure).abs().max()),
        "avg_pressure_by_year": {str(k): round(float(v), 3) for k, v in
                                 proc.groupby("Year").Normalized_Waiting_Pressure.mean().items()},
        "pressure_level_counts_by_year": {
            str(y): {str(k): int(v) for k, v in g.Pressure_Level.value_counts().items()}
            for y, g in proc.groupby("Year")},
        "rows_2025": int(len(p25n)),
        "avg_pressure_2025": round(float(p25n.Normalized_Waiting_Pressure.mean()), 3),
        "pressure_level_counts_2025": {str(k): int(v) for k, v in
                                       p25n.Pressure_Level.value_counts().items()},
    }

    # ------------------------------------------------------------------
    # 4. Modelling
    # ------------------------------------------------------------------
    print("validation sections done; building modelling frame...", flush=True)
    df = proc.copy()
    df["Normalized_Waiting_Pressure"] = df["nwp_recomputed"]  # from band definition
    df["period"] = pd.to_datetime(
        {"year": df.Year, "month": df.Month, "day": 1}).dt.to_period("M")
    # Train-only High threshold (2019-2022 observed rows)
    train_mask_all = df.Year.between(2019, 2022)
    thr_high = float(df.loc[train_mask_all, "Normalized_Waiting_Pressure"].quantile(0.75))
    thr_low = float(df.loc[train_mask_all, "Normalized_Waiting_Pressure"].quantile(0.25))
    full_thr_high = float(df["Normalized_Waiting_Pressure"].quantile(0.75))
    df["high_state"] = (df.Normalized_Waiting_Pressure > thr_high).astype(float)
    df["log_total"] = np.log1p(df.Total)
    for b in BANDS:
        df[f"share_{b}"] = df[b] / df.Total.replace(0, np.nan)

    # Calendar-reindex each cohort over its observed span
    frames = []
    for _, g in df.groupby(COHORT, sort=False):
        g = g.set_index("period").sort_index()
        full_idx = pd.period_range(g.index.min(), g.index.max(), freq="M")
        g = g.reindex(full_idx)
        g.index.name = "period"
        frames.append(g.reset_index())
    d = pd.concat(frames, ignore_index=True)
    # Restore cohort identity / static fields on reindexed (gap) rows
    for c in COHORT + ["Hospital_Group"]:
        d[c] = d.groupby(COHORT, sort=False)[c].transform(lambda s: s.ffill().bfill()) \
            if c not in COHORT else d[c]
    d["Year"] = d.period.dt.year
    d["Month"] = d.period.dt.month
    d = d.sort_values(COHORT + ["period"]).reset_index(drop=True)
    grp = d.groupby(COHORT, sort=False)

    lag_base = ["Normalized_Waiting_Pressure", "Long_Wait_Rate", "Severe_Delay_Rate", "log_total"]
    for c in lag_base:
        d[f"{c}_lag1"] = grp[c].shift(1)
        d[f"{c}_lag3"] = grp[c].shift(3)
        d[f"{c}_roll3_prev"] = grp[c].transform(lambda s: s.shift(1).rolling(3).mean())
    d["total_pct_change_1m"] = grp["Total"].pct_change(1) * 100
    d["target_t3"] = grp["high_state"].shift(-3)
    d["month_sin"] = np.sin(2 * np.pi * d.Month / 12)
    d["month_cos"] = np.cos(2 * np.pi * d.Month / 12)
    d["is_adult"] = (d.Adult_Child == "Adult").astype(int)
    d["is_op"] = (d.CaseType == "OP").astype(int)
    group_dummies = pd.get_dummies(d.Hospital_Group, prefix="grp", dtype=int)
    d = pd.concat([d, group_dummies], axis=1)

    static_feats = ["is_adult", "is_op", "month_sin", "month_cos"] + list(group_dummies.columns)
    lag_feats = [f"{c}_{s}" for c in lag_base for s in ["lag1", "lag3", "roll3_prev"]]
    current_feats = (["Normalized_Waiting_Pressure", "Long_Wait_Rate", "Severe_Delay_Rate",
                      "log_total", "high_state", "total_pct_change_1m"]
                     + [f"share_{b}" for b in BANDS[1:]])
    framings = {
        "a_current_state_persistence": static_feats + current_feats + lag_feats,
        "b_strict_lag_only": static_feats + lag_feats,
    }

    model_rows = d[d.target_t3.notna()].copy()
    R["modelling_setup"] = {
        "source": "Processed_OP_IPDC_by_Hospital.csv (canonical 11,227 x 28); "
                  "feature_engineered CSV is its row-filtered derivative",
        "cohorts": int(model_rows.groupby(COHORT).ngroups),
        "reindexed_rows_incl_gap_months": int(len(d)),
        "gap_month_rows_created_by_reindex": int(d.Total.isna().sum()),
        "high_threshold_train_2019_2022_q75": thr_high,
        "low_threshold_train_2019_2022_q25": thr_low,
        "high_threshold_full_period_q75": full_thr_high,
        "split_by_feature_month": "train 2019-2022, validation 2023-2024, test 2025; target = high_state at t+3",
        "framings": {k: v for k, v in framings.items()},
    }

    def make_models():
        from lightgbm import LGBMClassifier
        from xgboost import XGBClassifier
        return {
            "logistic_regression": make_pipeline(
                StandardScaler(),
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
            "random_forest": RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                n_jobs=2, random_state=RANDOM_STATE),
            "xgboost": XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                colsample_bytree=0.9, reg_lambda=1.0, eval_metric="logloss", tree_method="hist", n_jobs=1,
                random_state=RANDOM_STATE),
            "lightgbm": LGBMClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                colsample_bytree=0.9, class_weight="balanced", verbose=-1, num_threads=1,
                random_state=RANDOM_STATE),
        }

    print("setup done; modelling...", flush=True)
    results = {}
    for framing, feats in framings.items():
        sub = model_rows.dropna(subset=feats).copy()
        splits = {
            "train_2019_2022": sub[sub.Year.between(2019, 2022)],
            "validation_2023_2024": sub[sub.Year.between(2023, 2024)],
            "test_2025": sub[sub.Year == 2025],
        }
        fr = {"split_sizes": {k: {"n": int(len(v)), "target_prevalence": float(v.target_t3.mean())}
                              for k, v in splits.items()},
              "models": {}, "baselines": {}}
        Xtr, ytr = splits["train_2019_2022"][feats], splits["train_2019_2022"].target_t3.astype(int)

        # Baselines (need current state, so computed on the framing's rows;
        # persistence is only a fair comparator for framing (a))
        for split_name in ["validation_2023_2024", "test_2025"]:
            s = splits[split_name]
            y = s.target_t3.astype(int)
            fr["baselines"].setdefault("persistence_current_high", {})[split_name] = metrics(
                y, s.high_state.fillna(0).astype(int))
            fr["baselines"].setdefault("rule_severe_delay_rate_gt_15pct", {})[split_name] = metrics(
                y, (s.Severe_Delay_Rate > 15).astype(int))
            fr["baselines"].setdefault("always_not_high", {})[split_name] = metrics(
                y, np.zeros(len(y), dtype=int))

        for name, model in make_models().items():
            print(" fitting", framing, name, flush=True)
            model.fit(Xtr, ytr)
            entry = {}
            for split_name in ["validation_2023_2024", "test_2025"]:
                s = splits[split_name]
                proba = model.predict_proba(s[feats])[:, 1]
                entry[split_name] = {"threshold_0.5": metrics(s.target_t3.astype(int),
                                                              (proba >= 0.5).astype(int), proba)}
            fr["models"][name] = entry

        # Recall-target threshold for XGBoost from expanding-window OOF
        # predictions inside train only (fit 2019-20 -> 2021, fit 2019-21 -> 2022)
        from xgboost import XGBClassifier
        oof_y, oof_p = [], []
        train_sub = splits["train_2019_2022"]
        for fit_end, pred_year in [(2020, 2021), (2021, 2022)]:
            f = train_sub[train_sub.Year <= fit_end]
            p = train_sub[train_sub.Year == pred_year]
            m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                              colsample_bytree=0.9, reg_lambda=1.0, eval_metric="logloss", tree_method="hist", n_jobs=1,
                              random_state=RANDOM_STATE)
            m.fit(f[feats], f.target_t3.astype(int))
            oof_y.extend(p.target_t3.astype(int).tolist())
            oof_p.extend(m.predict_proba(p[feats])[:, 1].tolist())
        oof_y, oof_p = np.array(oof_y), np.array(oof_p)
        cand = np.unique(np.quantile(oof_p, np.linspace(0.01, 0.99, 199)))
        chosen = None
        for t in sorted(cand, reverse=True):  # highest threshold still hitting recall target
            if recall_score(oof_y, (oof_p >= t).astype(int), zero_division=0) >= 0.75:
                chosen = float(t)
                break
        if chosen is None:
            chosen = float(cand.min())
        xgb = make_models()["xgboost"].fit(Xtr, ytr)
        thr_entry = {"threshold_chosen_on_train_oof_only": chosen,
                     "train_oof_at_threshold": metrics(oof_y, (oof_p >= chosen).astype(int), oof_p)}
        for split_name in ["validation_2023_2024", "test_2025"]:
            s = splits[split_name]
            proba = xgb.predict_proba(s[feats])[:, 1]
            thr_entry[split_name] = metrics(s.target_t3.astype(int), (proba >= chosen).astype(int), proba)
        fr["xgboost_recall_target_threshold"] = thr_entry
        results[framing] = fr
    R["modelling_results"] = results

    with open(out_path, "w") as f:
        json.dump(R, f, indent=1)
    print(f"wrote {out_path}")
    print(json.dumps(R["modelling_setup"], indent=1)[:1200])
    for framing, fr in results.items():
        print("\n", framing, fr["split_sizes"])
        for name, entry in fr["models"].items():
            for split_name, m in entry.items():
                mm = m["threshold_0.5"]
                print(f"  {name:22s} {split_name:22s} F1={mm['f1']:.3f} P={mm['precision']:.3f} "
                      f"R={mm['recall']:.3f} AUC={mm['roc_auc']:.3f} PR-AUC={mm['pr_auc']:.3f}")
        for name, entry in fr["baselines"].items():
            for split_name, mm in entry.items():
                print(f"  baseline {name:32s} {split_name:22s} F1={mm['f1']:.3f} "
                      f"P={mm['precision']:.3f} R={mm['recall']:.3f}")
        t = fr["xgboost_recall_target_threshold"]
        print(f"  xgboost recall-target thr={t['threshold_chosen_on_train_oof_only']:.3f} "
              f"val R={t['validation_2023_2024']['recall']:.3f} F1={t['validation_2023_2024']['f1']:.3f} | "
              f"test R={t['test_2025']['recall']:.3f} F1={t['test_2025']['f1']:.3f}")


if __name__ == "__main__":
    main()
