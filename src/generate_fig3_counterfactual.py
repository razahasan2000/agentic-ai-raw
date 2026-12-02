#!/usr/bin/env python3
"""
Generate Figure 3: Counterfactual Pareto - Reach Rate vs Mean ||delta||_2 (SD units).

Every plotted value is read from canonical artifacts:
  - Loop 1 (LR): results/metrics_verified.json -> counterfactual
    (reach_rate, ellipsoid_containment, mean_delta_norm)
  - All other methods: results/tables/table4_counterfactuals.csv
Outputs 300-DPI PNG + PDF to results/figures/fig3_counterfactual_pareto.{png,pdf}.
"""

import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = r'C:\Users\Raza-SEAGUARD\Downloads\Agentic AI\reproducibility_package'
OUT_DIR = REPO + r'\results\figures'


def pct(x):
    return float(str(x).replace('%', '').strip())


# ── Loop 1 (LR): primary 20-seed pipeline ────────────────────────────────
with open(REPO + r'\results\metrics_verified.json', 'r', encoding='utf-8') as f:
    metrics = json.load(f)
cf = metrics['counterfactual']

# ── Comparison benchmark rows ────────────────────────────────────────────
bench = {}
with open(REPO + r'\results\tables\table4_counterfactuals.csv', 'r', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        bench[row['model'].strip().lower()] = row

methods, reach, containment, delta_norm = [], [], [], []

# Loop 1 (LR) from primary pipeline
methods.append('Loop 1\n(LR)')
reach.append(100.0 * cf['reach_rate'])
containment.append(100.0 * cf['ellipsoid_containment'])
delta_norm.append(cf['mean_delta_norm'])

# Remaining methods from the benchmark CSV
for key, label in [
    ('loop1 xgb', 'Loop 1\n(XGBoost)'),
    ('loop1 lgb', 'Loop 1\n(LightGBM)'),
    ('wachter unconstrained', 'Wachter\nUnconstrained'),
    ('static tier1 1x', 'Static\nTier 1 (1.0x)'),
    ('static tier3 2x', 'Static\nTier 3 (2.0x)'),
]:
    row = bench[key]
    methods.append(label)
    reach.append(pct(row['reach_rate']))
    containment.append(pct(row['ellipsoid_containment']))
    delta_norm.append(float(row['mean_delta_sd']))

colors = ['#2ecc71', '#27ae60', '#1e8c49', '#e74c3c', '#3498db', '#8e44ad']
markers = ['o', '^', 's', 'D', 'o', 's']

fig, ax = plt.subplots(figsize=(10, 6))

for i, (method, r, c, d) in enumerate(zip(methods, reach, containment, delta_norm)):
    size = 50 + c * 1.5  # marker size proportional to enforced containment
    ax.scatter(d, r, s=size, c=colors[i], marker=markers[i], label=method,
               edgecolors='black', linewidth=1.5, alpha=0.8, zorder=3)
    if i < 3:
        # Staggered offsets + leader lines so the three Loop 1 labels never overlap
        offsets = [(-38, 10), (+16, -16), (0, +18)]  # LR, XGBoost, LightGBM
        ax.annotate(method, (d, r), xytext=offsets[i], textcoords='offset points',
                    fontsize=9, fontweight='bold', color=colors[i],
                    arrowprops=dict(arrowstyle='->', color=colors[i], lw=0.8))
    else:
        ax.annotate(method, (d, r), xytext=(6, -3), textcoords='offset points',
                    fontsize=9, fontweight='bold', color=colors[i])

ax.set_xlabel(r'Mean $\|\delta\|_2$ (SD units)', fontsize=13)
ax.set_ylabel('Counterfactual reach rate (%)', fontsize=13)
ax.set_title('Counterfactual Reach vs. Plausibility Across Methods', fontsize=14, fontweight='bold')
ax.set_xlim(-0.08, 1.6)
ax.set_ylim(-5, 115)
ax.grid(True, alpha=0.3)
ax.legend(loc='lower right', fontsize=9, ncol=2)

plt.tight_layout()
plt.savefig(OUT_DIR + r'\fig3_counterfactual_pareto.png', dpi=300, bbox_inches='tight')
plt.savefig(OUT_DIR + r'\fig3_counterfactual_pareto.pdf', bbox_inches='tight')
print('Figure 3 saved! -> fig3_counterfactual_pareto.png / .pdf')
print('plotted data:')
for m, r, c, d in zip(methods, reach, containment, delta_norm):
    print('  %-22s reach=%5.1f  containment=%5.1f  delta=%.2f' % (m.replace(chr(10), ' '), r, c, d))
