import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PHASE5_DIR = r"D:\ClinFusionAI\experiments\phase5_ablation_statistical_analysis"
FIG_DIR = os.path.join(PHASE5_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Set publication style
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.0

# 1. Figure 1: Architecture Comparison (F1 vs Params vs Latency)
arch_df = pd.read_csv(os.path.join(PHASE5_DIR, 'architecture_ablation_results.csv'))
summary = arch_df.groupby('architecture').agg({
    'macro_f1': ['mean', 'std'],
    'accuracy': ['mean', 'std'],
    'roc_auc': ['mean', 'std'],
    'parameter_count': 'first',
    'inference_latency_ms': 'first'
}).reindex(['EfficientNet-B0', 'ResNet50', 'DenseNet121', 'Swin-Tiny'])

fig, ax1 = plt.subplots(figsize=(8, 4.5), dpi=300)

archs = summary.index.tolist()
x = np.arange(len(archs))
f1_means = summary[('macro_f1', 'mean')].values * 100
f1_stds = summary[('macro_f1', 'std')].values * 100
params_M = summary[('parameter_count', 'first')].values / 1e6

bars = ax1.bar(x, f1_means, yerr=f1_stds, capsize=5, color=['#4C72B0', '#55A868', '#C44E52', '#8172B3'], width=0.55, alpha=0.85, edgecolor='black', linewidth=1.0)
ax1.set_ylabel('Internal Test Macro-F1 (%)', fontsize=11, fontweight='bold')
ax1.set_ylim(70, 85)
ax1.set_xticks(x)
ax1.set_xticklabels(archs, fontsize=10, fontweight='bold')
ax1.grid(axis='y', linestyle='--', alpha=0.5)

for i, (b, p) in enumerate(zip(bars, params_M)):
    ax1.text(b.get_x() + b.get_width()/2., b.get_height() + 0.8, f"{f1_means[i]:.2f}%\n({p:.1f}M params)", ha='center', va='bottom', fontsize=8.5)

ax1.set_title('Figure 1: Classifier Architecture Benchmark (Mean ± SD across 3 Seeds, N=4,828)', fontsize=11, fontweight='bold', pad=12)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig1_architecture_ablation.png'))
plt.close(fig)

# 2. Figure 2: Preprocessing Ablation (Arm2 vs Arm4)
prep_df = pd.read_csv(os.path.join(PHASE5_DIR, 'preprocessing_ablation_results.csv'))

fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
labels = [f"{r['architecture'].replace('_', '-').title()} (s{r['seed']})" for _, r in prep_df.iterrows()]
diffs = prep_df['test_macro_f1_difference (Arm4 - Arm2)'].values * 100
colors = ['#C44E52' if d < 0 else '#55A868' for d in diffs]

bars = ax.barh(labels, diffs, color=colors, edgecolor='black', alpha=0.85, height=0.6)
ax.axvline(0, color='black', linewidth=1.2, linestyle='--')
ax.set_xlabel('Internal Test Macro-F1 Difference (%) [Arm 4 (CLAHE) - Arm 2 (Standard)]', fontsize=10, fontweight='bold')
ax.set_title('Figure 2: Preprocessing Ablation: Impact of CLAHE & Percentile Clipping', fontsize=11, fontweight='bold', pad=12)
ax.grid(axis='x', linestyle='--', alpha=0.5)

for b, d in zip(bars, diffs):
    ax.text(d + (0.08 if d >= 0 else -0.15), b.get_y() + b.get_height()/2., f"{d:+.2f}%", va='center', ha='left' if d >= 0 else 'right', fontsize=9, fontweight='bold')

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig2_preprocessing_ablation.png'))
plt.close(fig)

# 3. Figure 3: Forest Plot of Bootstrap 95% Confidence Intervals
ci_df = pd.read_csv(os.path.join(PHASE5_DIR, 'bootstrap_confidence_intervals.csv'))
mult_df = pd.read_csv(os.path.join(PHASE5_DIR, 'multiple_comparison_correction.csv'))

fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)

y_labels = []
y_pos = []
cur_y = 0

for idx, r in mult_df.iloc[::-1].iterrows():
    c_name = r['comparison']
    diff = r['macro_f1_difference'] * 100
    ci_l = r['macro_f1_bootstrap_95ci_lower'] * 100
    ci_u = r['macro_f1_bootstrap_95ci_upper'] * 100
    sig = r['statistically_significant_after_holm']
    
    col = '#2b5c8f' if sig else '#7f7f7f'
    ax.errorbar(diff, cur_y, xerr=[[diff - ci_l], [ci_u - diff]], fmt='o', color=col, ecolor=col, elinewidth=2, capsize=4, markersize=6)
    
    star = " *" if sig else " (n.s.)"
    y_labels.append(f"{c_name}{star}")
    y_pos.append(cur_y)
    cur_y += 1

ax.axvline(0, color='red', linestyle='--', linewidth=1.2, alpha=0.7)
ax.set_yticks(y_pos)
ax.set_yticklabels(y_labels, fontsize=9.5, fontweight='bold')
ax.set_xlabel('Paired Macro-F1 Difference (%) [Model 1 - Model 2] with 95% Bootstrap CI', fontsize=10, fontweight='bold')
ax.set_title('Figure 3: Paired Architectural Differences on Internal Test Set (Holm-Adjusted, B=2,500)', fontsize=11, fontweight='bold', pad=12)
ax.grid(axis='x', linestyle='--', alpha=0.5)

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig3_statistical_forest_plot.png'))
plt.close(fig)

print("All 3 Publication-Grade Figures Saved to:", FIG_DIR)
