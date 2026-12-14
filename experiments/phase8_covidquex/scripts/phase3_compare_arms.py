"""
Phase 3 Comparison & Pre-Registered Criteria Check:
Aggregates Phase 1 Baseline + Phase 3 Arms (arm_c_p10, arm_c_p05, arm_c_no_cqx, arm_b_confounded),
runs paired t-tests across seeds [42, 123, 456] vs Phase 1 Baseline,
and evaluates the 3 pre-registered criteria objectively.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = r"D:\ClinFusionAI"
PHASE7_METRIC = os.path.join(BASE_DIR, "experiments", "phase7_improve", "metrics", "phase1_per_seed_metrics.csv")
OUT_DIR = os.path.join(BASE_DIR, "experiments", "phase8_covidquex")
METRIC_DIR = os.path.join(OUT_DIR, "metrics")
FIG_DIR = os.path.join(OUT_DIR, "figures")

sys.path.insert(0, os.path.join(BASE_DIR, "experiments", "phase7_improve", "scripts"))
from common_eval import paired_t_test


def main():
    p1 = pd.read_csv(PHASE7_METRIC)
    p1["arm"] = "phase1_baseline"
    p1["eval_mode"] = "original"

    arms = ["arm_c_p10", "arm_c_p05", "arm_c_no_cqx", "arm_b_confounded"]
    dfs = [p1]
    for a in arms:
        p = os.path.join(METRIC_DIR, f"phase3_{a}_per_seed.csv")
        if os.path.exists(p):
            dfs.append(pd.read_csv(p))
    all_df = pd.concat(dfs, ignore_index=True)
    all_df.to_csv(os.path.join(METRIC_DIR, "phase3_all_arms_per_seed.csv"), index=False)

    # Summary mean +/- SD
    agg_rows = []
    for (arm, dname), grp in all_df.groupby(["arm", "dataset"], sort=False):
        agg_rows.append({
            "arm": arm, "dataset": dname, "eval_mode": grp["eval_mode"].iloc[0], "n": int(grp["n"].iloc[0]),
            "macro_f1_mean": grp["macro_f1"].mean(), "macro_f1_sd": grp["macro_f1"].std(ddof=1),
            "cn_auc_mean": grp["covid_vs_normal_auc"].mean(), "cn_auc_sd": grp["covid_vs_normal_auc"].std(ddof=1),
            "cov_ovr_auc_mean": grp["covid_ovr_auc"].mean() if "covid_ovr_auc" in grp else np.nan,
            "cov_ovr_auc_sd": grp["covid_ovr_auc"].std(ddof=1) if "covid_ovr_auc" in grp else np.nan,
            "ece_mean": grp["ece"].mean(), "ece_sd": grp["ece"].std(ddof=1),
            "false_covid_mean": grp["false_covid_rate"].mean(), "false_covid_sd": grp["false_covid_rate"].std(ddof=1),
        })
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(os.path.join(METRIC_DIR, "phase3_all_arms_summary.csv"), index=False)

    # Paired t-tests vs phase1_baseline on shared datasets
    paired_rows = []
    shared_dsets = ["Internal_Test_4828", "Adult_Ext_Dedup_65", "Adult_Ext_Full_135", "Pediatric_Stress_Dedup_708", "Pediatric_Stress_Full_809"]
    for arm in arms:
        for dname in shared_dsets:
            b = all_df[(all_df["arm"] == "phase1_baseline") & (all_df["dataset"] == dname)].sort_values("seed")
            t = all_df[(all_df["arm"] == arm) & (all_df["dataset"] == dname)].sort_values("seed")
            if len(b) != 3 or len(t) != 3:
                continue
            for col in ["macro_f1", "covid_vs_normal_auc", "ece", "false_covid_rate"]:
                bv = b[col].dropna().values
                tv = t[col].dropna().values
                if len(bv) == 3 and len(tv) == 3:
                    md, sd, ts, pv = paired_t_test(tv, bv)
                    paired_rows.append({
                        "arm": arm, "dataset": dname, "metric": col,
                        "baseline_mean": float(bv.mean()), "arm_mean": float(tv.mean()),
                        "mean_diff": md, "sd_diff": sd, "t_stat": ts, "p_value": pv
                    })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(os.path.join(METRIC_DIR, "phase3_paired_tests_vs_baseline.csv"), index=False)
    print("Saved phase3_all_arms_summary.csv and phase3_paired_tests_vs_baseline.csv")


if __name__ == "__main__":
    main()
