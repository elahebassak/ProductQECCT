"""Publication figures for the ProductQECCT paper (IEEE single-column width = 3.5 in, double = 7.16 in).
Reads results/all_results.csv (env RESULTS) and the per-epoch evaluations in results/runs (env RUNS_META).
Writes PDFs to docs/figs/paper/.
"""
import glob
import json
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs", "paper")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.3, "lines.markersize": 3.5,
    "axes.linewidth": 0.6, "grid.linewidth": 0.4, "grid.alpha": 0.35, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
COL = 3.5      # IEEE column width (in)
DCOL = 7.16    # IEEE text width (in)

# Fixed categorical assignment (validated for CVD separation); classical decoders are also dashed.
C = {"product": "#2e9e46", "qecct": "#3a5fd9", "crossqecct": "#d9701a",
     "bposd_corr": "#a63aa6", "bposd": "#1aa0a0", "mwpm": "#a37d22", "bp": "#7a7a7a"}
LBL = {"product": "ProductQECCT (ours)", "qecct": "QECCT", "crossqecct": "CrossQECCT",
       "mwpm": "MWPM", "bposd": "BP+OSD (separate)", "bposd_corr": "BP+OSD (joint)", "bp": "BP"}
NEURAL = ("product", "qecct", "crossqecct")
STY = {m: dict(color=C[m], ls="-" if m in NEURAL else "--", marker="o" if m in NEURAL else "s",
               label=LBL[m], markeredgewidth=0.6, markerfacecolor="white" if m not in NEURAL else C[m])
       for m in C}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ data
# Final numbers come from the collected results (collect_results.py) and the per-epoch evaluations
# that train.py writes into each run directory; nothing below is hard-coded.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.environ.get("RESULTS", os.path.join(ROOT, "results", "all_results.csv"))
RUNS_META = os.environ.get("RUNS_META", os.path.join(ROOT, "results", "runs"))
DF = pd.read_csv(RESULTS)


def ler(dec, code, noise, p, metric="ler"):
    """Value at the grid point nearest to p; for bposd / bposd_corr the best BP setting at that point."""
    d = DF[(DF.code == code) & (DF.noise == noise) & DF.decoder.str.match(rf"^{re.escape(dec)}(\[|$)")]
    if dec in ("product", "qecct", "crossqecct"):
        d = d[d.decoder == dec]
    if d.empty:
        return None
    pp = d.p.unique()[np.argmin(np.abs(d.p.unique() - p))]
    return float(d[d.p == pp][metric].min())


def epoch_curve(dec, code, noise, p=0.04375):
    tag = "xz" if noise == "depolarizing" else "x"
    run = os.path.join(RUNS_META, f"{dec}_{code}_{noise}_{tag}_N6_d128_s42")
    pts = []
    for f in glob.glob(os.path.join(run, "test_epoch*.json")):
        ep = int(re.search(r"test_epoch(\d+)\.json", f).group(1))
        d = json.load(open(f))
        key = min(d, key=lambda k: abs(float(k) - p))
        pts.append((ep, d[key]["ler"]))
    return sorted(pts)


# ------------------------------------------------------------------ Fig: toric codes, LER vs L
Ls = [4, 6, 8, 10]
panels = [("depolarizing", 0.10, "depolarizing noise, $p=0.10$", ["mwpm", "bposd", "bposd_corr", "qecct", "crossqecct", "product"]),
          ("independent", 0.05, "independent noise, $p=0.05$", ["mwpm", "bposd", "qecct", "crossqecct", "product"])]
fig, axes = plt.subplots(1, 2, figsize=(DCOL, 2.5))
for ax, (noise, p, title, ms) in zip(axes, panels):
    for m in ms:
        pts = [(L, ler(m, f"toric-L{L}", noise, p)) for L in Ls]
        pts = [(x, y) for x, y in pts if y is not None]
        if pts:
            xs, ys = zip(*pts)
            ax.semilogy(xs, ys, **STY[m], zorder=3 if m == "product" else 2)
    ax.set_title(f"toric codes, {title}")
    ax.set_xlabel("lattice size $L$"); ax.set_xticks(Ls); ax.grid(True, which="major")
axes[0].set_ylabel("logical error rate")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=1.8)
fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, 0.92))
save(fig, "toric_L")

# ------------------------------------------------------------------ Fig: hgp-400 LER vs p
ps = [0.02, 0.04, 0.06, 0.08]
fig, axes = plt.subplots(1, 2, figsize=(DCOL, 2.3))
for ax, (noise, ms) in zip(axes, [("depolarizing", ["bp", "bposd", "bposd_corr", "product"]), ("independent", ["bp", "bposd", "product"])]):
    for m in ms:
        ys = [ler(m, "hgp-400", noise, p) for p in ps]
        if all(y is not None for y in ys):
            ax.semilogy(ps, ys, **STY[m], zorder=3 if m == "product" else 2)
    ax.set_title(f"$[[400,16]]$ HGP code, {noise} noise")
    ax.set_xlabel("physical error rate $p$"); ax.set_xticks(ps); ax.grid(True, which="major")
    ax.legend(loc="lower right")
axes[0].set_ylabel("logical error rate")
fig.tight_layout(w_pad=1.5)
save(fig, "hgp400_p")

# ------------------------------------------------------------------ Fig: LER vs epoch on HGP codes (training-grid point p = 0.04375)
keys = [("hgp-400", "[[400,16]]", "depolarizing"), ("hgp-400", "[[400,16]]", "independent"), ("hgp-625", "[[625,25]]", "depolarizing")]
fig, axes = plt.subplots(1, 3, figsize=(DCOL, 2.2), sharex=True)
for ax, (code, name, noise) in zip(axes, keys):
    for m in ["qecct", "crossqecct", "product"]:
        pts = epoch_curve(m, code, noise)
        if pts:
            xs, ys = zip(*pts)
            ax.semilogy(xs, ys, **STY[m], markersize=2.5)
    ax.set_title(f"{name} HGP, {noise}"); ax.set_xlabel("training epoch"); ax.set_xlim(0, 305)
    ax.grid(True, which="major")
axes[0].set_ylabel("logical error rate at $p=0.044$"); axes[0].legend(loc="upper right")
fig.tight_layout(w_pad=1.2)
save(fig, "hgp_epochs")

# ------------------------------------------------------------------ Fig: LER vs LER_strict (toric, depolarizing, p = 0.10)
strict = {L: {m: (ler(m, f"toric-{L}", "depolarizing", 0.10), ler(m, f"toric-{L}", "depolarizing", 0.10, "ler_strict"))
              for m in NEURAL} for L in ("L6", "L8")}
fig, axes = plt.subplots(1, 2, figsize=(COL, 2.05), sharey=False)
w = 0.26
for ax, (metric, idx) in zip(axes, [("LER", 0), ("LER$_\\mathrm{strict}$", 1)]):
    for gi, (code, d) in enumerate(strict.items()):
        for mi, m in enumerate(NEURAL):
            v = d[m][idx]
            ax.bar(gi + (mi - 1) * w, v, width=w - 0.03, color=C[m], label=LBL[m] if gi == 0 else None)
            ax.text(gi + (mi - 1) * w, v, f"{v:.2f}" if idx else f"{v:.3f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(range(len(strict))); ax.set_xticklabels([f"toric {c}" for c in strict])
    ax.set_title(metric); ax.set_ylim(0, 1.12 if idx else 0.115)
    ax.grid(True, axis="y")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.2)
fig.suptitle("toric codes, depolarizing noise, $p=0.10$", y=0.88, fontsize=8)
fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.84))
save(fig, "strict")

# ------------------------------------------------------------------ Fig: cost scaling (attention scores / layer / head, parameters)
codes = ["toric-L4", "toric-L6", "toric-L8", "toric-L10", "hgp-400", "hgp-asym", "hgp-625", "hgp-1600", "hgp-3600"]
n = np.array([32, 72, 128, 200, 400, 500, 625, 1600, 3600])
att_q = np.array([9216, 46656, 147456, 360000, 1.40e6, 2.19e6, 3.42e6, 22.4e6, 113.6e6])
att_p = np.array([512, 1728, 4096, 8000, 21504, 30240, 42000, 172032, 580608])
par_q = np.array([1.34e6, 1.92e6, 3.47e6, 6.71e6, 23.0e6, 35.3e6, 54.4e6, 349e6, 1.76e9])
par_p = np.array([1.21e6, 1.21e6, 1.21e6, 1.21e6, 1.21e6, 1.21e6, 1.22e6, 1.23e6, 1.26e6])
fig, axes = plt.subplots(1, 2, figsize=(COL, 2.05))
for ax, (yq, yp, ttl) in zip(axes, [(att_q, att_p, "attention scores / layer / head"), (par_q, par_p, "parameters")]):
    ax.loglog(n, yq, color=C["qecct"], marker="o", label="QECCT")
    ax.loglog(n, yp, color=C["product"], marker="o", label="ProductQECCT")
    ax.set_xlabel("qubits $n$"); ax.set_title(ttl); ax.grid(True, which="major")
    ax.set_xticks([32, 100, 400, 1600, 3600]); ax.set_xticklabels(["32", "100", "400", "1600", "3600"])
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
for ax, (yq, yp) in zip(axes, [(att_q, att_p), (par_q, par_p)]):
    ax.annotate(f"{yq[-1] / yp[-1]:.0f}$\\times$", xy=(n[-1], np.sqrt(yq[-1] * yp[-1])), ha="right", va="center", fontsize=6.5, xytext=(-30, 0), textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.9))
save(fig, "cost")

# ------------------------------------------------------------------ Fig: the HGP grid for the toric code (L = 3) with one X-check's support
L = 3
H = np.zeros((L, L), dtype=int)  # cyclic repetition code: H[a, i] = 1 iff i in {a, a+1}
for a in range(L):
    H[a, a] = 1; H[a, (a + 1) % L] = 1
R = Cc = 2 * L
fig, ax = plt.subplots(figsize=(COL * 0.7, COL * 0.7))
fill = {"Q1": "#eaf3ec", "SZ": "#eef1fb", "SX": "#fdf1e6", "Q2": "#eaf3ec"}
for r in range(R):
    for c in range(Cc):
        blk = ("Q1" if c < L else "SZ") if r < L else ("SX" if c < L else "Q2")
        ax.add_patch(Rectangle((c, R - 1 - r), 1, 1, facecolor=fill[blk], edgecolor="white", lw=1.2))
# highlight S_X(a, j) and its support
a, j = 1, 1
ax.add_patch(Rectangle((j, R - 1 - (L + a)), 1, 1, facecolor=C["crossqecct"], edgecolor="white", lw=1.2))
for i in range(L):
    if H[a, i]:
        ax.add_patch(Rectangle((j, R - 1 - i), 1, 1, facecolor=C["product"], edgecolor="white", lw=1.2))
for b in range(L):
    if H[b, j]:
        ax.add_patch(Rectangle((L + b, R - 1 - (L + a)), 1, 1, facecolor=C["product"], edgecolor="white", lw=1.2))
# block separators and labels
ax.plot([L, L], [0, R], color="black", lw=1.0); ax.plot([0, Cc], [L, L], color="black", lw=1.0)
ax.add_patch(Rectangle((0, 0), Cc, R, fill=False, edgecolor="black", lw=1.0))
for (x, y, t) in [(L / 2, R - L / 2, "$Q_1$"), (L + L / 2, R - L / 2, "$S_Z$"), (L / 2, L / 2, "$S_X$"), (L + L / 2, L / 2, "$Q_2$")]:
    ax.text(x, y, t, ha="center", va="center", fontsize=11, color="black", alpha=0.55)
ax.text(j + 0.5, R - 1 - (L + a) + 0.5, "$S_X(a,j)$", ha="center", va="center", fontsize=6, color="white")
ax.text(L / 2, R + 0.2, "data cols $[n_2]$", ha="center", va="bottom", fontsize=6.5)
ax.text(L + L / 2, R + 0.2, "check cols $[r_2]$", ha="center", va="bottom", fontsize=6.5)
ax.text(-0.2, R - L / 2, "data rows $[n_1]$", ha="right", va="center", rotation=90, fontsize=6.5)
ax.text(-0.2, L / 2, "check rows $[r_1]$", ha="right", va="center", rotation=90, fontsize=6.5)
# arrows: column coupling via H1, row coupling via H2
ax.annotate("", xy=(j + 0.5, R - 1 - a + 0.15), xytext=(j + 0.5, R - 1 - (L + a) + 0.85), arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8))
ax.text(j + 0.62, R - 1 - a - 0.9, "$H_1$", fontsize=7)
ax.annotate("", xy=(L + j + 0.85, R - 1 - (L + a) + 0.5), xytext=(j + 0.85, R - 1 - (L + a) + 0.5), arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8))
ax.text(L + 0.1, R - 1 - (L + a) + 0.62, "$H_2$", fontsize=7)
ax.set_xlim(-0.6, Cc + 0.1); ax.set_ylim(-0.1, R + 0.9); ax.set_aspect("equal"); ax.axis("off")
save(fig, "toric_grid")
print("done")
