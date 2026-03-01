"""
Generate a publication-quality visualization of PatientTrajectoryPredictor
showing clinical archetype shift detection with uncertainty quantification.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from trajectory_predictor import PatientTrajectoryPredictor

# ── Dark theme ──
plt.style.use('dark_background')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'figure.facecolor': '#0d1117',
    'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d',
    'axes.grid': True,
    'grid.color': '#21262d',
    'grid.alpha': 0.6,
    'text.color': '#e6edf3',
    'xtick.color': '#8b949e',
    'ytick.color': '#8b949e',
})

COLORS = {
    'improving':     '#3fb950',
    'stable':        '#58a6ff',
    'deteriorating': '#f85149',
    'prediction':    '#d2a8ff',
    'ci_band':       '#d2a8ff',
    'historical':    '#79c0ff',
    'accent':        '#ffa657',
    'grid_line':     '#30363d',
}

# ═══════════════════════════════════════════════════════════
# Simulate clinical scenario
# ═══════════════════════════════════════════════════════════

np.random.seed(123)

N = 8    # 8 clinical variables
T = 24   # 24 historical measurements (e.g. months)
H = 8    # Predict 8 future
K = 3

LABELS = ['Improving', 'Stable', 'Deteriorating']
VAR_NAMES = ['WBC', 'Hgb', 'Platelets', 'CRP', 'ESR', 'Creatinine', 'ALT', 'Albumin']

time_axis = np.linspace(0, 1, T + H)

# Build archetypal profiles (orthogonal in variable space)
X_profiles = []

# Profile 0: Improving — vars 0-2 high & decreasing, vars 3-7 low
X_0 = np.zeros((N, T + H))
for n in range(3):
    X_0[n, :] = 8 * (1 - time_axis) + 1 + np.random.normal(0, 0.15, T + H)
for n in range(3, N):
    X_0[n, :] = 0.5 + np.random.normal(0, 0.05, T + H)
X_profiles.append(np.maximum(X_0, 0.1))

# Profile 1: Stable — moderate everywhere
X_1 = np.zeros((N, T + H))
for n in range(N):
    X_1[n, :] = 3.5 + np.random.normal(0, 0.12, T + H)
X_profiles.append(np.maximum(X_1, 0.1))

# Profile 2: Deteriorating — vars 0-2 low, vars 3-7 high & increasing
X_2 = np.zeros((N, T + H))
for n in range(3):
    X_2[n, :] = 0.5 + np.random.normal(0, 0.05, T + H)
for n in range(3, N):
    X_2[n, :] = 2 + 7 * time_axis + np.random.normal(0, 0.15, T + H)
X_profiles.append(np.maximum(X_2, 0.1))

# Target patient: starts improving, gradually shifts to deteriorating
A = np.zeros((N, T))
true_weights = np.zeros((K, T))
for t in range(T):
    frac = t / (T - 1)
    w = np.array([
        0.7 * (1 - frac),
        0.3 * (1 - frac * 0.5),
        0.0 + 0.55 * frac,
    ])
    w = w / w.sum()
    true_weights[:, t] = w
    M = np.column_stack([X_k[:, t] for X_k in X_profiles])
    A[:, t] = M @ w + np.random.normal(0, 0.1, N)
A = np.maximum(A, 0)

# True future for reference
true_future = np.zeros((N, H))
true_future_weights = np.zeros((K, H))
for h in range(H):
    frac = (T + h) / (T + H - 1)
    w = np.array([
        0.7 * (1 - frac),
        0.3 * (1 - frac * 0.5),
        0.0 + 0.55 * frac,
    ])
    w = w / w.sum()
    true_future_weights[:, h] = w
    M_f = np.column_stack([X_k[:, T + h] for X_k in X_profiles])
    true_future[:, h] = M_f @ w

# ═══════════════════════════════════════════════════════════
# Run predictor with uncertainty
# ═══════════════════════════════════════════════════════════

pred = PatientTrajectoryPredictor(normalize_weights=True, forecast_method="linear")
result = pred.predict_with_uncertainty(
    A, X_profiles, H=H, n_bootstrap=300, confidence=0.95, random_state=42
)

A_hat = result['prediction']
ci_lower = result['prediction_ci']['lower']
ci_upper = result['prediction_ci']['upper']

# ═══════════════════════════════════════════════════════════
# Build the figure
# ═══════════════════════════════════════════════════════════

fig = plt.figure(figsize=(18, 11))
gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3,
                       left=0.06, right=0.97, top=0.91, bottom=0.07)

# ── TITLE ──
fig.suptitle(
    'Patient Trajectory Prediction with Uncertainty Quantification',
    fontsize=18, fontweight='bold', color='#e6edf3', y=0.97
)
fig.text(0.5, 0.935,
         'NNLS Archetype Decomposition  |  Bootstrap 95% CI  |  8 Clinical Variables  |  24 Historical + 8 Forecast',
         ha='center', fontsize=10, color='#8b949e')

t_hist = np.arange(T)
t_future = np.arange(T, T + H)
t_all = np.arange(T + H)

# Bridge arrays: prepend last historical point so forecast lines connect
# t_bridge = [T-1, T, T+1, ..., T+H-1]
t_bridge = np.concatenate([[T - 1], t_future])

def bridge(hist_val, forecast_arr):
    """Prepend last historical value to forecast array for visual continuity."""
    return np.concatenate([[hist_val], forecast_arr])

# ─────────────────────────────────────────────
# Panel 1: Key variable trajectory + CI
# ─────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])

var_idx = 4  # ESR — a good one to show deterioration
ax1.fill_between(t_bridge,
                 bridge(A[var_idx, -1], ci_lower[var_idx]),
                 bridge(A[var_idx, -1], ci_upper[var_idx]),
                 alpha=0.2, color=COLORS['ci_band'], label='95% CI')
ax1.plot(t_hist, A[var_idx, :], 'o-', color=COLORS['historical'],
         markersize=3, linewidth=1.5, label='Observed')
ax1.plot(t_bridge, bridge(A[var_idx, -1], A_hat[var_idx, :]),
         's-', color=COLORS['prediction'],
         markersize=5, linewidth=2, label='Predicted', zorder=5)
ax1.plot(t_bridge, bridge(A[var_idx, -1], true_future[var_idx, :]),
         '^--', color=COLORS['accent'],
         markersize=5, linewidth=1.5, alpha=0.8, label='True future')
ax1.axvline(T - 0.5, color=COLORS['grid_line'], linestyle='--', linewidth=1.5, alpha=0.7)
ax1.set_title(f'{VAR_NAMES[var_idx]} — Trajectory & Forecast')
ax1.set_xlabel('Time (months)')
ax1.set_ylabel('Value')
ax1.legend(loc='upper left', fontsize=8, framealpha=0.3)

# ─────────────────────────────────────────────
# Panel 2: Multi-variable trajectories (small multiples)
# ─────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])

show_vars = [0, 3, 5, 7]  # WBC, CRP, Creatinine, Albumin
var_colors = ['#3fb950', '#f85149', '#ffa657', '#58a6ff']

for i, (vi, vc) in enumerate(zip(show_vars, var_colors)):
    # Normalize for display
    full = np.concatenate([A[vi, :], A_hat[vi, :]])
    vmin, vmax = full.min(), full.max()
    if vmax - vmin < 0.01:
        vmax = vmin + 1
    a_norm = (A[vi, :] - vmin) / (vmax - vmin) + i * 1.15
    p_norm = (A_hat[vi, :] - vmin) / (vmax - vmin) + i * 1.15
    ci_l = (ci_lower[vi] - vmin) / (vmax - vmin) + i * 1.15
    ci_u = (ci_upper[vi] - vmin) / (vmax - vmin) + i * 1.15

    ci_l_b = bridge(a_norm[-1], ci_l)
    ci_u_b = bridge(a_norm[-1], ci_u)
    p_norm_b = bridge(a_norm[-1], p_norm)
    ax2.fill_between(t_bridge, ci_l_b, ci_u_b, alpha=0.15, color=vc)
    ax2.plot(t_hist, a_norm, '-', color=vc, linewidth=1.2, alpha=0.7)
    ax2.plot(t_bridge, p_norm_b, '-', color=vc, linewidth=2)
    ax2.text(-1.5, i * 1.15 + 0.5, VAR_NAMES[vi], fontsize=8,
             color=vc, fontweight='bold', ha='right', va='center')

ax2.axvline(T - 0.5, color=COLORS['grid_line'], linestyle='--', linewidth=1.5, alpha=0.7)
ax2.set_title('Multi-Variable Forecast')
ax2.set_xlabel('Time (months)')
ax2.set_yticks([])
ax2.set_ylabel('')

# ─────────────────────────────────────────────
# Panel 3: Weight composition (stacked area)
# ─────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])

all_beta = np.hstack([pred.beta_historical_, pred.beta_forecast_])

ax3.stackplot(
    t_all, all_beta,
    colors=[COLORS['improving'], COLORS['stable'], COLORS['deteriorating']],
    alpha=0.85,
    labels=[f'{LABELS[k]}' for k in range(K)]
)
ax3.axvline(T - 0.5, color='white', linestyle='--', linewidth=1.5, alpha=0.5)
ax3.set_title('Archetype Composition Over Time')
ax3.set_xlabel('Time (months)')
ax3.set_ylabel('Weight')
ax3.set_ylim(0, 1)
ax3.legend(loc='center left', fontsize=8, framealpha=0.3)

# Add annotation
ax3.annotate('Forecast\nregion', xy=(T + H/2, 0.5),
             fontsize=9, color='white', alpha=0.5,
             ha='center', va='center', fontstyle='italic')

# ─────────────────────────────────────────────
# Panel 4: Beta evolution with CI ribbons
# ─────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])

beta_ci_hist = result['beta_historical_ci']
beta_ci_fore = result['beta_forecast_ci']

for k, (label, color) in enumerate(zip(LABELS, [COLORS['improving'], COLORS['stable'], COLORS['deteriorating']])):
    # Historical
    ax4.fill_between(t_hist, beta_ci_hist['lower'][k], beta_ci_hist['upper'][k],
                     alpha=0.15, color=color)
    ax4.plot(t_hist, pred.beta_historical_[k, :], '-', color=color,
             linewidth=1.5, label=label)

    # Forecast (bridged from last historical point)
    last_hist_beta = pred.beta_historical_[k, -1]
    last_hist_ci_l = beta_ci_hist['lower'][k, -1]
    last_hist_ci_u = beta_ci_hist['upper'][k, -1]
    ax4.fill_between(t_bridge,
                     bridge(last_hist_ci_l, beta_ci_fore['lower'][k]),
                     bridge(last_hist_ci_u, beta_ci_fore['upper'][k]),
                     alpha=0.2, color=color)
    ax4.plot(t_bridge, bridge(last_hist_beta, pred.beta_forecast_[k, :]),
             '--', color=color, linewidth=2)

    # True weights (dotted)
    ax4.plot(t_hist, true_weights[k, :], ':', color=color, alpha=0.4, linewidth=1)

ax4.axvline(T - 0.5, color=COLORS['grid_line'], linestyle='--', linewidth=1.5, alpha=0.7)
ax4.set_title('Weight Trajectories with 95% CI')
ax4.set_xlabel('Time (months)')
ax4.set_ylabel('Weight (beta)')
ax4.set_ylim(-0.05, 1.05)
ax4.legend(loc='center left', fontsize=8, framealpha=0.3)

# ─────────────────────────────────────────────
# Panel 5: Reconstruction quality heatmap
# ─────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])

# Reconstruct historical
A_rec = np.zeros_like(A)
for t in range(T):
    M_t = np.column_stack([X_k[:, t] for X_k in X_profiles])
    A_rec[:, t] = M_t @ pred.beta_historical_[:, t]

rel_error = np.abs(A - A_rec) / (np.abs(A) + 1e-6) * 100  # percentage error

im = ax5.imshow(rel_error, aspect='auto', cmap='magma_r', vmin=0, vmax=15,
                interpolation='nearest')
ax5.set_yticks(range(N))
ax5.set_yticklabels(VAR_NAMES, fontsize=8)
ax5.set_xlabel('Time (months)')
ax5.set_title('Reconstruction Error (% per cell)')
cbar = plt.colorbar(im, ax=ax5, shrink=0.8, pad=0.02)
cbar.set_label('% Error', fontsize=9)

# ─────────────────────────────────────────────
# Panel 6: CI width across forecast horizon
# ─────────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])

ci_width = ci_upper - ci_lower  # (N, H)

# Box-like visualization per horizon step
bp_data = [ci_width[:, h] for h in range(H)]
bp = ax6.boxplot(bp_data, patch_artist=True, widths=0.6,
                 medianprops=dict(color='white', linewidth=2),
                 whiskerprops=dict(color='#8b949e'),
                 capprops=dict(color='#8b949e'),
                 flierprops=dict(marker='o', markerfacecolor=COLORS['accent'],
                                 markersize=4, alpha=0.7))

for patch, h in zip(bp['boxes'], range(H)):
    intensity = 0.3 + 0.7 * (h / max(H - 1, 1))
    patch.set_facecolor((*plt.cm.colors.to_rgb(COLORS['ci_band']), intensity))
    patch.set_edgecolor(COLORS['ci_band'])

ax6.set_xlabel('Forecast Horizon (months ahead)')
ax6.set_ylabel('95% CI Width')
ax6.set_title('Uncertainty Growth Over Horizon')
ax6.set_xticklabels([f'+{h+1}' for h in range(H)])

# Add trend line
means = ci_width.mean(axis=0)
ax6.plot(range(1, H + 1), means, 'o--', color=COLORS['accent'],
         linewidth=2, markersize=6, zorder=5, label='Mean width')
ax6.legend(fontsize=8, framealpha=0.3)

# ── Save ──
out_path = 'radassist_trajectory_forecast.png'
fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor(),
            edgecolor='none', bbox_inches='tight')
print(f"Saved to {out_path}")
plt.close()
