"""
ClinFusion AI — Phase 3 Failure Analysis & Error Categorization Engine
Systematically categorizes classification errors, correlates with confidence levels,
and isolates clinical and radiographic failure modes.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple

CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]

FAILURE_CATEGORIES = [
    "Normal_as_Pneumonia", # y_true=0, y_pred=1
    "Normal_as_COVID",     # y_true=0, y_pred=2
    "Pneumonia_as_Normal", # y_true=1, y_pred=0
    "Pneumonia_as_COVID",  # y_true=1, y_pred=2
    "COVID_as_Normal",     # y_true=2, y_pred=0
    "COVID_as_Pneumonia"   # y_true=2, y_pred=1
]

def categorize_errors(df_test: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """
    Creates an enriched error analysis DataFrame containing:
    - image_identifier, source_dataset, file_path
    - y_true, y_pred, is_correct
    - error_category (or 'Correct')
    - prediction_confidence
    - confidence_tier (High-Confidence >=0.80, Moderate 0.60-0.79, Low <0.60)
    - prob_normal, prob_pneumonia, prob_covid
    """
    confidences = np.max(y_prob, axis=1)
    is_correct = (y_true == y_pred)
    
    error_cats = []
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            error_cats.append("Correct")
        else:
            cat = f"{CLASS_NAMES[yt]}_as_{CLASS_NAMES[yp]}".replace("Non-COVID ", "")
            error_cats.append(cat)
            
    conf_tiers = []
    for c, corr in zip(confidences, is_correct):
        if c >= 0.80:
            tier = "High_Confidence_Correct" if corr else "High_Confidence_Error"
        elif c >= 0.60:
            tier = "Moderate_Confidence_Correct" if corr else "Moderate_Confidence_Error"
        else:
            tier = "Low_Confidence_Correct" if corr else "Low_Confidence_Error"
        conf_tiers.append(tier)
        
    res_df = pd.DataFrame({
        "image_identifier": df_test["image_identifier"].values,
        "source_dataset": df_test["source_dataset"].values,
        "file_path": df_test["file_path"].values,
        "y_true": y_true,
        "y_pred": y_pred,
        "is_correct": is_correct,
        "error_category": error_cats,
        "confidence": confidences,
        "confidence_tier": conf_tiers,
        "prob_normal": y_prob[:, 0],
        "prob_pneumonia": y_prob[:, 1],
        "prob_covid": y_prob[:, 2]
    })
    return res_df

def summarize_failure_patterns(error_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generates summary statistics on misclassification distribution and high-confidence errors.
    """
    failures_only = error_df[~error_df["is_correct"]]
    total_failures = len(failures_only)
    
    cat_counts = failures_only["error_category"].value_counts().to_dict()
    source_counts = failures_only["source_dataset"].value_counts().to_dict()
    
    high_conf_failures = failures_only[failures_only["confidence"] >= 0.80]
    high_conf_cat_counts = high_conf_failures["error_category"].value_counts().to_dict()
    
    return {
        "total_test_samples": len(error_df),
        "total_errors": total_failures,
        "error_rate": float(total_failures / len(error_df)) if len(error_df) > 0 else 0.0,
        "category_distribution": cat_counts,
        "source_distribution": source_counts,
        "high_confidence_errors_count": len(high_conf_failures),
        "high_confidence_error_categories": high_conf_cat_counts
    }
