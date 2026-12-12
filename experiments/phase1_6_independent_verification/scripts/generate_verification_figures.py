import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def generate_figures():
    viz_dir = r"D:\ClinFusionAI\experiments\phase1_6_independent_verification\visualizations"
    os.makedirs(viz_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=300)
    
    # -------------------------------------------------------------------------
    # Panel 1: Cross-Split Leakage Verification (Exact Duplicate & Patient Leakage)
    # -------------------------------------------------------------------------
    split_pairs = ['Train vs Val', 'Train vs Test', 'Train vs Ext', 'Val vs Test', 'Val vs Ext', 'Test vs Ext']
    patient_leaks = [0, 0, 0, 0, 0, 0]
    exact_dup_leaks = [0, 0, 0, 0, 0, 0]
    
    x = np.arange(len(split_pairs))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, patient_leaks, width, label='Patient Overlap', color='#2b5c8f')
    axes[0, 0].bar(x + width/2, exact_dup_leaks, width, label='Exact SHA-256 Duplicate Overlap', color='#d95f02')
    axes[0, 0].set_ylabel('Number of Leaking Entities', fontsize=11, fontweight='bold')
    axes[0, 0].set_title('(A) Independent Cross-Split Leakage Audit (0.00% Across All Partitions)', fontsize=11, fontweight='bold')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(split_pairs, rotation=25, ha='right', fontsize=9)
    axes[0, 0].set_ylim(0, 5)
    axes[0, 0].grid(axis='y', linestyle='--', alpha=0.5)
    for i in x:
        axes[0, 0].text(i, 0.2, 'PASSED (0)', ha='center', va='bottom', fontsize=8, fontweight='bold', color='green')
    axes[0, 0].legend(loc='upper right')
    
    # -------------------------------------------------------------------------
    # Panel 2: Confounding Reduction (Cramér's V)
    # -------------------------------------------------------------------------
    phases = ['Phase 1\n(Baseline)', 'Phase 1.5\n(Reported)', 'Phase 1.6\n(Independent Reproduction)']
    cramers_vals = [1.0000, 0.6914, 0.6914]
    colors = ['#d95f02', '#2b5c8f', '#1b9e77']
    
    bars = axes[0, 1].bar(phases, cramers_vals, color=colors, width=0.5)
    axes[0, 1].set_ylabel("Cramér's V Statistic", fontsize=11, fontweight='bold')
    axes[0, 1].set_title("(B) Association Between Dataset Source and Disease Class", fontsize=11, fontweight='bold')
    axes[0, 1].set_ylim(0, 1.15)
    axes[0, 1].grid(axis='y', linestyle='--', alpha=0.5)
    for b in bars:
        h = b.get_height()
        axes[0, 1].text(b.get_x() + b.get_width()/2., h + 0.03, f"{h:.4f}", ha='center', va='bottom', fontsize=10, fontweight='bold')
    axes[0, 1].axhline(y=1.0, color='red', linestyle=':', label='Deterministic Confounding Threshold')
    axes[0, 1].legend(loc='lower left')
    
    # -------------------------------------------------------------------------
    # Panel 3: Swin-Tiny Feature-Space Silhouette Shift
    # -------------------------------------------------------------------------
    metrics = ['Source Silhouette\n(Confounding Signal)', 'Disease Silhouette\n(Clinical Signal)']
    phase1_sil = [0.6764, 0.3156]
    phase16_sil = [-0.0012, 0.0162]
    
    x_m = np.arange(len(metrics))
    axes[1, 0].bar(x_m - width/2, phase1_sil, width, label='Phase 1 (Baseline)', color='#d95f02')
    axes[1, 0].bar(x_m + width/2, phase16_sil, width, label='Phase 1.6 (Verified Reconstructed)', color='#1b9e77')
    axes[1, 0].set_ylabel('Silhouette Coefficient (-1 to +1)', fontsize=11, fontweight='bold')
    axes[1, 0].set_title('(C) Swin-Tiny Feature Space Representation Shift', fontsize=11, fontweight='bold')
    axes[1, 0].set_xticks(x_m)
    axes[1, 0].set_xticklabels(metrics, fontsize=10)
    axes[1, 0].axhline(0, color='black', linewidth=0.8)
    axes[1, 0].grid(axis='y', linestyle='--', alpha=0.5)
    axes[1, 0].set_ylim(-0.1, 0.8)
    axes[1, 0].legend(loc='upper right')
    
    # -------------------------------------------------------------------------
    # Panel 4: External COVID-19 Statistical Sensitivity & Error Bounds
    # -------------------------------------------------------------------------
    scenarios = ['Suboptimal\n(78.8%)', 'Moderate\n(90.9%)', 'High\n(93.9%)', 'Perfect\n(100.0%)']
    sensitivities = [78.79, 90.91, 93.94, 100.00]
    ci_lows = [62.25, 76.43, 80.39, 89.57]
    ci_highs = [89.32, 96.86, 98.32, 100.00]
    
    yerr = [
        [s - l for s, l in zip(sensitivities, ci_lows)],
        [h - s for s, h in zip(sensitivities, ci_highs)]
    ]
    
    axes[1, 1].errorbar(scenarios, sensitivities, yerr=yerr, fmt='o', color='#7570b3', ecolor='red', elinewidth=2.5, capsize=6, markersize=8)
    axes[1, 1].set_ylabel('Empirical Sensitivity (%) & 95% Wilson CI', fontsize=11, fontweight='bold')
    axes[1, 1].set_title('(D) External Test COVID-19 Statistical Uncertainty (N=33 Cases)', fontsize=11, fontweight='bold')
    axes[1, 1].grid(axis='y', linestyle='--', alpha=0.5)
    axes[1, 1].set_ylim(50, 105)
    for i, s in enumerate(sensitivities):
        margin = (ci_highs[i] - ci_lows[i]) / 2.0
        axes[1, 1].text(i, ci_lows[i] - 5, f"+/- {margin:.1f}%", ha='center', fontsize=9, fontweight='bold', color='red')
        
    plt.tight_layout()
    out_path = os.path.join(viz_dir, "phase1_6_independent_verification_summary.png")
    fig.savefig(out_path)
    plt.close()
    print(f"Saved 300 DPI Independent Verification Summary Figure to: {out_path}")

if __name__ == "__main__":
    generate_figures()
