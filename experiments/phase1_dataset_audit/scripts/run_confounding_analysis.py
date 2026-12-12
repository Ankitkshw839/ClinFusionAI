import os
import sys
import time
import json
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def cramers_v(confusion_matrix):
    """Calculate Cramér's V statistic for categorical-categorical association."""
    chi2 = stats.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
    rcorr = r - ((r-1)**2)/(n-1)
    kcorr = k - ((k-1)**2)/(n-1)
    return np.sqrt(phi2corr / min((kcorr-1), (rcorr-1)))

def run_confounding_audit():
    print("=== CLIN FUSION AI: PHASE 1 - DATASET CONFOUNDING ANALYSIS ===")
    t_start = time.time()
    
    output_dir = r"D:\ClinFusionAI\experiments\phase1_dataset_audit"
    res_dir = os.path.join(output_dir, "results")
    vis_dir = os.path.join(output_dir, "visualizations")
    conf_dir = os.path.join(output_dir, "confounding_analysis")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(conf_dir, exist_ok=True)
    
    audit_csv = os.path.join(res_dir, "full_image_audit.csv.gz")
    if not os.path.exists(audit_csv):
        print(f"Error: {audit_csv} not found.")
        return
        
    print(f"Loading full image audit dataset from {audit_csv}...")
    df = pd.read_csv(audit_csv)
    print(f"Loaded {len(df)} image records.")
    
    # --- PART A: Source-versus-Disease Association ---
    ct = pd.crosstab(df['source'], df['label'])
    print("\nContingency Table (Source x Disease Class):")
    print(ct)
    
    chi2, p_val, dof, expected = stats.chi2_contingency(ct)
    v = cramers_v(ct)
    
    print(f"\nChi-Square Test of Independence:")
    print(f"  Chi2 Statistic: {chi2:.2f}")
    print(f"  p-value: {p_val:.2e}")
    print(f"  Degrees of Freedom: {dof}")
    print(f"  Cramér's V: {v:.4f} (1.0 = absolute deterministic confounding)")
    
    # Statistical tests on image properties by Source and by Class
    kw_intensity = stats.kruskal(df[df['source'] == 'RSNA']['mean_intensity'],
                                 df[df['source'] == 'COVID-19']['mean_intensity'])
    kw_std = stats.kruskal(df[df['source'] == 'RSNA']['std_intensity'],
                           df[df['source'] == 'COVID-19']['std_intensity'])
                           
    print(f"\nKruskal-Wallis Test on Mean Intensity by Source: H = {kw_intensity.statistic:.2f}, p = {kw_intensity.pvalue:.2e}")
    print(f"Kruskal-Wallis Test on Pixel StdDev by Source: H = {kw_std.statistic:.2f}, p = {kw_std.pvalue:.2e}")
    
    # Feature-based Source Classifier (Non-deep learning baseline)
    # Using only non-pathological metadata: width, height, aspect_ratio, mean_intensity, std_intensity, p01, p99, median, file_size
    feature_cols = ['width', 'height', 'aspect_ratio', 'mean_intensity', 'std_intensity', 
                    'median_intensity', 'p01_intensity', 'p99_intensity', 'file_size_bytes']
    
    train_mask = df['split'] == 'train'
    test_mask = df['split'] == 'test'
    
    X_train = df.loc[train_mask, feature_cols]
    y_train = (df.loc[train_mask, 'source'] == 'COVID-19').astype(int)
    
    X_test = df.loc[test_mask, feature_cols]
    y_test = (df.loc[test_mask, 'source'] == 'COVID-19').astype(int)
    
    # Standardize features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Logistic Regression on non-pathological metadata
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    y_prob_lr = lr.predict_proba(X_test_scaled)[:, 1]
    
    acc_lr = accuracy_score(y_test, y_pred_lr)
    auc_lr = roc_auc_score(y_test, y_prob_lr)
    prec_lr, rec_lr, f1_lr, _ = precision_recall_fscore_support(y_test, y_pred_lr, average='binary')
    cm_lr = confusion_matrix(y_test, y_pred_lr)
    
    print("\n--- Diagnostic Source Predictor (Metadata & Intensity Only - No Image Pixels) ---")
    print(f"Logistic Regression Accuracy: {acc_lr*100:.2f}%")
    print(f"ROC-AUC: {auc_lr:.4f}")
    print(f"F1-Score: {f1_lr:.4f}")
    print(f"Confusion Matrix:\n{cm_lr}")
    
    # Random Forest Feature Importance
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print(f"Random Forest Metadata Source Classifier Accuracy: {rf_acc*100:.2f}%")
    print("Metadata Feature Importances:")
    print(importances)
    
    # Save Confounding Metrics
    metrics = {
        'chi_square_statistic': float(chi2),
        'chi_square_p_value': float(p_val),
        'cramers_v': float(v),
        'kruskal_mean_intensity_stat': float(kw_intensity.statistic),
        'kruskal_mean_intensity_p': float(kw_intensity.pvalue),
        'kruskal_pixel_std_stat': float(kw_std.statistic),
        'kruskal_pixel_std_p': float(kw_std.pvalue),
        'metadata_source_classifier': {
            'model': 'LogisticRegression',
            'features': feature_cols,
            'test_accuracy': float(acc_lr),
            'test_roc_auc': float(auc_lr),
            'test_precision': float(prec_lr),
            'test_recall': float(rec_lr),
            'test_f1': float(f1_lr),
            'confusion_matrix': cm_lr.tolist()
        },
        'random_forest_accuracy': float(rf_acc),
        'feature_importances': importances.to_dict()
    }
    
    json_path = os.path.join(res_dir, "confounding_metrics.json")
    with open(json_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    with open(os.path.join(conf_dir, "confounding_metrics.json"), 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # --- PLOTS ---
    # Plot 7: Source vs Disease Heatmap
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(ct.values, cmap='Blues')
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('Number of Radiographs', rotation=-90, va="bottom")
    
    ax.set_xticks(np.arange(len(ct.columns)))
    ax.set_yticks(np.arange(len(ct.index)))
    ax.set_xticklabels(ct.columns, fontsize=11, fontweight='bold')
    ax.set_yticklabels(ct.index, fontsize=11, fontweight='bold')
    
    # Loop over data dimensions and create text annotations
    for i in range(len(ct.index)):
        for j in range(len(ct.columns)):
            text = ax.text(j, i, f"{ct.iloc[i, j]:,}\n({ct.iloc[i, j]/len(df)*100:.1f}%)",
                           ha="center", va="center", 
                           color="white" if ct.iloc[i, j] > 10000 else "black",
                           fontweight='bold', fontsize=11)
                           
    ax.set_title(f"Severe Dataset Confounding Matrix\nCramér's V = {v:.4f} (p < 10⁻³⁰⁰)", pad=15, fontweight='bold')
    ax.set_xlabel("Clinical Disease Label", labelpad=10, fontweight='bold')
    ax.set_ylabel("Dataset Source Repository", labelpad=10, fontweight='bold')
    plt.tight_layout()
    p7 = os.path.join(vis_dir, "07_source_vs_disease_confounding_heatmap.png")
    plt.savefig(p7, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p7}")
    
    # Plot 8: Feature Importance
    fig, ax = plt.subplots(figsize=(8, 4.5))
    importances.sort_values().plot(kind='barh', color='#1f77b4', edgecolor='black', ax=ax)
    ax.set_xlabel('Gini Feature Importance for Source Prediction')
    ax.set_title('Confounder Signal Strength: Image Acquisition & Metadata Features', pad=15, fontweight='bold')
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    p8 = os.path.join(vis_dir, "08_statistical_feature_importance.png")
    plt.savefig(p8, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p8}")
    
    # Plot 9: Intensity Boxplot by Source and Class
    fig, ax = plt.subplots(figsize=(8, 5))
    df_box = [df[df['source'] == 'RSNA']['mean_intensity'],
              df[df['source'] == 'COVID-19']['mean_intensity'],
              df[df['label'] == 'Normal']['mean_intensity'],
              df[df['label'] == 'Pneumonia']['mean_intensity'],
              df[df['label'] == 'COVID-19']['mean_intensity']]
    labels_box = ['RSNA\n(Source)', 'COVID-19\n(Source)', 'Normal\n(RSNA)', 'Pneumonia\n(RSNA)', 'COVID-19\n(Scraped)']
    
    bp = ax.boxplot(df_box, labels=labels_box, patch_artist=True,
                    boxprops=dict(facecolor='lightblue', color='black'),
                    medianprops=dict(color='red', linewidth=1.5))
    # Color source vs class
    colors = ['#1b9e77', '#e7298a', '#2b5c8f', '#d95f02', '#7570b3']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        
    ax.set_ylabel('Mean Pixel Intensity (0 - 255)')
    ax.set_title('Intensity Shift: Confounding Between Source Repositories & Classes', pad=15, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    p9 = os.path.join(vis_dir, "09_intensity_boxplot_by_source_and_class.png")
    plt.savefig(p9, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p9}")
    
    print(f"Confounding audit completed in {time.time()-t_start:.2f}s")

if __name__ == "__main__":
    run_confounding_audit()
