"""Figures and tables of the ProductQECCT supplementary material.

Everything is read from the released result files (nothing is hard-coded):
    results/all_results.csv          final evaluations (5e5 shots neural, 2e5 / 1e5 classical, 1e6 MWPM)
    results/runs/<run>/              history.json (per epoch), test_epoch*.json (every 20 epochs), results_final.json, args.json, log.txt
    results/benchmark_inference.csv  latency / throughput benchmark
    results/memory.csv               isolated-process inference memory
    results/model_stats.csv          FLOPs, parameters, BP / OSD statistics
    results/benchmark_training.csv   training-step benchmark
Writes docs/supplementary/figs/*.pdf and docs/supplementary/tables/*.tex; then compile supplementary.tex.

    python docs/supplementary/make_supplement.py && cd docs/supplementary && pdflatex supplementary && pdflatex supplementary
"""
import glob, json, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))
RUNS = os.path.join(RES, "runs")
FIG = os.path.join(HERE, "figs"); TAB = os.path.join(HERE, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "lines.linewidth": 1.1, "lines.markersize": 2.8,
    "axes.linewidth": 0.6, "grid.linewidth": 0.4, "grid.alpha": 0.35, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
W = 6.9  # text width (in)
C = {"product": "#2e9e46", "qecct": "#3a5fd9", "crossqecct": "#d9701a",
     "bposd_corr": "#a63aa6", "bposd": "#1aa0a0", "mwpm": "#a37d22", "bp": "#7a7a7a"}
LBL = {"product": "ProductQECCT (ours)", "qecct": "QECCT", "crossqecct": "CrossQECCT",
       "mwpm": "MWPM", "bposd": "BP+OSD (separate)", "bposd_corr": "BP+OSD (joint)", "bp": "BP"}
NEURAL = ("product", "qecct", "crossqecct")
STY = {m: dict(color=C[m], ls="-" if m in NEURAL else "--", marker="o" if m in NEURAL else "s",
               label=LBL[m], markeredgewidth=0.5, markerfacecolor=C[m] if m in NEURAL else "white") for m in C}
CODES_T = ["toric-L4", "toric-L6", "toric-L8", "toric-L10"]
CODES_H = ["hgp-400", "hgp-asym", "hgp-625"]
CODES_L = ["hgp-1600", "hgp-3600"]
NAME = {"toric-L4": "toric $L{=}4$", "toric-L6": "toric $L{=}6$", "toric-L8": "toric $L{=}8$", "toric-L10": "toric $L{=}10$",
        "hgp-400": "$[[400,16]]$", "hgp-asym": "$[[500,20]]$", "hgp-625": "$[[625,25]]$",
        "hgp-1600": "$[[1600,64]]$", "hgp-3600": "$[[3600,144]]$"}
TEX = {k: v for k, v in NAME.items()}
DF = pd.read_csv(os.path.join(RES, "all_results.csv"))
TAG = {"depolarizing": "xz", "independent": "x"}


def tidy(fig):
    """Readable log axes: no crowded minor labels; 1-2-5 major ticks when an axis spans less than two decades."""
    from matplotlib.ticker import LogLocator, NullFormatter, LogFormatterSciNotation
    for ax in fig.axes:
        if ax.get_yscale() == "log" and ax.has_data():
            lo, hi = ax.get_ylim()
            if hi / lo < 12:  # less than about a decade: a linear axis reads better
                ax.set_yscale("linear"); ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2g")); continue
            if hi / lo < 100:
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=20))
                ax.yaxis.set_major_formatter(LogFormatterSciNotation(labelOnlyBase=False))
            ax.yaxis.set_minor_formatter(NullFormatter())


def save(fig, name):
    tidy(fig)
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig); print("fig", name)


def wtab(name, body):
    open(os.path.join(TAB, name + ".tex"), "w").write(body); print("tab", name)


def fe(x, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "--"
    if x == 0: return "0"
    m, e = f"{x:.{nd}e}".split("e"); return f"{m}e{int(e)}"


def th(x):
    return f"{x:,.0f}".replace(",", "\\,")


def series(dec, code, noise, metric="ler"):
    """(p, value) over the 18-point grid; for bposd / bposd_corr the best of the BP settings at each p (as in the paper's tables)."""
    d = DF[(DF.code == code) & (DF.noise == noise)]
    d = d[d.decoder == dec] if dec in NEURAL or dec.startswith("product[") or dec in ("mwpm", "bp") else \
        d[d.decoder.str.match(rf"^{re.escape(dec)}(\[|$)")]
    if d.empty: return None
    g = d.groupby("p")[metric].min()
    return g.index.values, g.values


def run_dir(dec, code, noise, N=6, abl=""):
    return os.path.join(RUNS, f"{dec}_{code}_{noise}_{TAG[noise]}_N{N}_d128_s42" + (f"_abl-{abl}" if abl else ""))


def history(dec, code, noise, **kw):
    f = os.path.join(run_dir(dec, code, noise, **kw), "history.json")
    return json.load(open(f)) if os.path.exists(f) else None


def epoch_curve(dec, code, noise, p, **kw):
    pts = []
    for f in glob.glob(os.path.join(run_dir(dec, code, noise, **kw), "test_epoch*.json")):
        ep = int(re.search(r"test_epoch(\d+)\.json", f).group(1)); d = json.load(open(f))
        k = min(d, key=lambda s: abs(float(s) - p)); pts.append((ep, d[k]["ler"]))
    return sorted(pts)


SETTINGS = [(c, n) for c in CODES_T for n in ("independent", "depolarizing")] + \
           [(c, n) for c in CODES_H for n in ("independent", "depolarizing")] + [(c, "depolarizing") for c in CODES_L]

# =============================================================== S1 codes and hyperparameters
rows = []
for c in CODES_T + CODES_H + CODES_L:
    line = next(l for l in open(os.path.join(run_dir("product", c, "depolarizing"), "log.txt")) if "CSSCode(" in l)
    m = re.search(r"\[\[(\d+),(\d+)\]\], rx=(\d+), rz=(\d+), grid rows=(\d+)\+(\d+) cols=(\d+)\+(\d+)\)(?:, d <= min\((\d+),(\d+)\))?", line)
    n, k, rx, rz, n1, r1, n2, r2 = map(int, m.groups()[:8]); dub = m.group(9)
    mix = 2 * ((n1 + r1) ** 2 + (n2 + r2) ** 2)
    rows.append(f"{TEX[c]} & {n} & {k} & {r1}$\\times${n1} & {r2}$\\times${n2} & {rx} & {(n1 + r1)}$\\times${(n2 + r2)} & "
                f"{n + rx + rz} & {2 * n + rx + rz} & {('$\\le$' + dub) if dub else '--'} & {th(mix)}\\\\")
wtab("codes", "\n".join(rows) + "\n")

a6 = json.load(open(os.path.join(run_dir("product", "hgp-625", "depolarizing"), "args.json")))
a36 = json.load(open(os.path.join(run_dir("product", "hgp-3600", "depolarizing"), "args.json")))
hp = [("model width $d$ / heads $h$ / layers $N$", f"{a6['d_model']} / {a6['h']} / {a6['N_dec']}"),
      ("noise estimator $g_\\omega$: width $d_g$ / layers $N_g$", f"{a6['d_g']} / {a6['N_g']}"),
      ("dropout / weight decay", f"{a6['dropout']} / {a6['weight_decay']}"),
      ("optimizer, learning rate", f"Adam, {a6['lr']:g} (warm-up {a6['warmup_steps']} steps, cosine to {a6['lr_min']:g})"),
      ("epochs $\\times$ batches per epoch", f"{a6['epochs']} $\\times$ {a6['batches_per_epoch']}"),
      ("batch size", f"{a6['batch_size']} ({a36['batch_size']} on $[[3600,144]]$, 64 on $[[1600,64]]$)"),
      ("precision", "fp32 (bf16 autocast on the two large codes)"),
      ("gradient clipping", f"{a6['grad_clip']}"),
      ("loss weights $\\lambda_{\\mathrm{BER}}, \\lambda_{\\mathrm{LER}}, \\lambda_g$", f"{a6['lam_ber']}, {a6['lam_ler']}, {a6['lam_g']}"),
      ("$\\lambda_{\\mathrm{LER}}$ warm-up", f"none ({a36['ler_warmup_epochs']} epochs on the two large codes)"),
      ("training error rates", f"{a6['p_test'].replace(':', ', ')} (start, stop, points), {a6['p_sampling']} sampling"),
      ("output-mixing initialization", f"$A_t=0$, $B_t=I$ ({a6['out_mix_init']})"),
      ("periodic evaluation", f"every {a6['test_every']} epochs, {th(a6['test_samples'])} shots, 9 training-grid points"),
      ("final evaluation", f"{th(a6['final_samples'])} shots, 18 points ({a6['final_p_test'].replace(':', ', ')})"),
      ("seed", f"{a6['seed']} (one run per configuration)")]
wtab("hyper", "\n".join(f"{a} & {b}\\\\" for a, b in hp) + "\n")

# =============================================================== S2 LER vs p, all decoders
def panel_grid(metric, decs_fn, name, ylabel, ncol=4):
    fig, axes = plt.subplots(4, 4, figsize=(W, 7.4))
    for ax, (c, n) in zip(axes.flat, SETTINGS):
        for dcd in decs_fn(c, n):
            s = series(dcd, c, n, metric)
            if s is None: continue
            ax.semilogy(s[0], s[1], **STY[dcd], zorder=3 if dcd == "product" else 2)
        ax.set_title(f"{NAME[c]}, {'dep.' if n == 'depolarizing' else 'ind.'}", pad=2)
        ax.grid(True, which="major")
    for ax in axes[-1]: ax.set_xlabel("$p$")
    for ax in axes[:, 0]: ax.set_ylabel(ylabel)
    hs = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()): hs.setdefault(l, h)
    fig.legend(hs.values(), hs.keys(), loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.01), handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(h_pad=0.6, w_pad=0.4, rect=(0, 0, 1, 0.975)); save(fig, name)


def all_decs(c, n):
    d = ["bp", "mwpm", "bposd"] + (["bposd_corr"] if n == "depolarizing" else []) + list(NEURAL)
    return [x for x in d if series(x, c, n) is not None]


panel_grid("ler", all_decs, "ler_all", "LER")
panel_grid("ler_strict", lambda c, n: [x for x in NEURAL if series(x, c, n) is not None], "strict_all", "LER$_\\mathrm{strict}$")

# ProductQECCT at all 18 points
for fam, codes in [("toric", CODES_T), ("hgp", CODES_H + CODES_L)]:
    cols = [(c, n) for (c, n) in SETTINGS if c in codes]
    ps = sorted(DF[(DF.decoder == "product") & (DF.code == cols[0][0]) & (DF.noise == cols[0][1])].p.unique())
    lines = []
    for i, p in enumerate(ps):
        cells = []
        for (c, n) in cols:
            d = DF[(DF.decoder == "product") & (DF.code == c) & (DF.noise == n)].sort_values("p")
            r = d.iloc[i]; cells.append(f"{fe(r.ler)}/" + (f"{r.ler_strict:.3f}".replace("0.", ".", 1) if r.ler_strict >= 0.01 else fe(r.ler_strict, 1)))
        pstr = "/".join(sorted({f"{DF[(DF.decoder == 'product') & (DF.code == c) & (DF.noise == n)].sort_values('p').iloc[i].p:.4f}" for c, n in cols}))
        lines.append(f"{i + 1} & " + " & ".join(cells) + "\\\\")
    head = " & ".join(f"\\makecell{{{NAME[c]}\\\\{'dep.' if n == 'depolarizing' else 'ind.'}}}" for c, n in cols)
    grids = {}
    for (c, n) in cols:
        grids.setdefault(tuple(np.round(sorted(DF[(DF.decoder == 'product') & (DF.code == c) & (DF.noise == n)].p.unique()), 4)), []).append((c, n))
    wtab(f"full_{fam}", "point & " + head + "\\\\\n\\midrule\n" + "\n".join(lines) + "\n")
    gl = []
    for g, members in grids.items():
        gl.append(", ".join(f"{NAME[c]} {'dep.' if n == 'depolarizing' else 'ind.'}" for c, n in members) + ": $p$ = " + ", ".join(f"{x:.4f}" for x in g))
    wtab(f"full_{fam}_grids", "; ".join(gl) + ".\n")

# =============================================================== S3 per-type error rates and syndrome mismatch (depolarizing)
MID = {"toric": 0.102941, "hgp": 0.041765}
rows = []
for c in CODES_T + CODES_H + CODES_L:
    p = MID[c.split("-")[0]]; first = True
    for dcd in NEURAL:
        f = os.path.join(run_dir(dcd, c, "depolarizing"), "results_final.json")
        if not os.path.exists(f): continue
        r = json.load(open(f))["results"]; k = min(r, key=lambda s: abs(float(s) - p)); v = r[k]
        rows.append(f"{TEX[c] if first else ''} & {LBL[dcd].replace(' (ours)', '')} & "
                    f"{fe(v['ler_x'])} & {fe(v['ler_z'])} & {fe(v['ler'])} & {v['synd_mismatch_x']:.3f} & {v['synd_mismatch_z']:.3f} & {v['ler_strict']:.3f} & {fe(v['ber'])}\\\\"); first = False
    rows.append("\\addlinespace[2pt]")
wtab("pertype", "\n".join(rows[:-1]) + "\n")

# =============================================================== S4 BP settings grid
SET = ["ms0.625-parallel", "ms0.625-serial", "ms1.0-parallel", "ms1.0-serial"]
SC = {"ms0.625-parallel": "#1b9e77", "ms0.625-serial": "#d95f02", "ms1.0-parallel": "#7570b3", "ms1.0-serial": "#e7298a"}
fig, axes = plt.subplots(3, 5, figsize=(W, 5.0))
pan = [(c, "depolarizing", f) for c in CODES_T[1:] + CODES_H for f in ("bposd", "bposd_corr")]
pan = [(c, "depolarizing", "bposd_corr") for c in CODES_T + CODES_H] + [(c, "depolarizing", "bposd") for c in CODES_T + CODES_H] + []
pan = pan[:14]
for ax, (c, n, fam) in zip(axes.flat, pan):
    for st in SET:
        d = DF[(DF.decoder == f"{fam}[{st}]") & (DF.code == c) & (DF.noise == n)].sort_values("p")
        if not d.empty:
            ax.semilogy(d.p, d.ler, color=SC[st], marker="o", markersize=2, label=st.replace("ms", "scaling ").replace("-", ", "))
    ax.set_title(f"{NAME[c]}, {'joint' if fam == 'bposd_corr' else 'separate'}", pad=2); ax.grid(True)
for ax in axes.flat[len(pan):]: ax.axis("off")
for ax in axes[-1]: ax.set_xlabel("$p$")
for ax in axes[:, 0]: ax.set_ylabel("LER")
h, l = axes.flat[0].get_legend_handles_labels()
axes.flat[-1].legend(h, l, loc="center", fontsize=7)
fig.tight_layout(h_pad=0.6, w_pad=0.4); save(fig, "bp_grid")

rows = []
for c in CODES_T + CODES_H:
    for n in ("independent", "depolarizing"):
        for fam in (["bposd"] + (["bposd_corr"] if n == "depolarizing" else [])):
            d = DF[(DF.code == c) & (DF.noise == n) & DF.decoder.str.startswith(fam + "[")]
            if d.empty: continue
            win = d.loc[d.groupby("p").ler.idxmin()].decoder.str.extract(r"\[(.*)\]")[0].value_counts()
            cnt = [int(win.get(s, 0)) for s in SET]
            rows.append(f"{TEX[c]} & {'dep.' if n == 'depolarizing' else 'ind.'} & {'joint' if fam == 'bposd_corr' else 'separate'} & " + " & ".join(str(x) for x in cnt) + "\\\\")
wtab("bp_wins", "\n".join(rows) + "\n")

# =============================================================== S5 training dynamics
fig, axes = plt.subplots(4, 4, figsize=(W, 7.0))
for ax, (c, n) in zip(axes.flat, SETTINGS):
    for dcd in NEURAL:
        h = history(dcd, c, n)
        if h: ax.semilogy([x["epoch"] for x in h], [x["loss"] for x in h], color=C[dcd], lw=0.9, label=LBL[dcd])
    ax.set_title(f"{NAME[c]}, {'dep.' if n == 'depolarizing' else 'ind.'}", pad=2); ax.grid(True)
for ax in axes[-1]: ax.set_xlabel("epoch")
for ax in axes[:, 0]: ax.set_ylabel("training loss")
h, l = axes.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01))
fig.tight_layout(h_pad=0.6, w_pad=0.4, rect=(0, 0, 1, 0.975)); save(fig, "train_loss")

fig, axes = plt.subplots(4, 4, figsize=(W, 7.0))
PT = {"toric": {"independent": 0.0525, "depolarizing": 0.10625}, "hgp": {"independent": 0.04375, "depolarizing": 0.04375}}
for ax, (c, n) in zip(axes.flat, SETTINGS):
    p = PT[c.split("-")[0]][n]
    for dcd in NEURAL:
        pts = epoch_curve(dcd, c, n, p)
        if pts: ax.semilogy(*zip(*pts), color=C[dcd], marker="o", markersize=2, lw=0.9, label=LBL[dcd])
    key = json.load(open(glob.glob(os.path.join(run_dir("product", c, n), "test_epoch*.json"))[0]))
    pk = min(key, key=lambda s: abs(float(s) - p))
    ax.set_title(f"{NAME[c]}, {'dep.' if n == 'depolarizing' else 'ind.'}, $p={float(pk):.3f}$", pad=2); ax.grid(True)
for ax in axes[-1]: ax.set_xlabel("epoch")
for ax in axes[:, 0]: ax.set_ylabel("LER ($2\\times10^4$ shots)")
h, l = axes.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01))
fig.tight_layout(h_pad=0.6, w_pad=0.4, rect=(0, 0, 1, 0.975)); save(fig, "test_epochs")

# equal-epoch ratio table (best baseline / ProductQECCT), every 20 epochs, 14 settings
cols = [(c, n) for (c, n) in SETTINGS if c not in CODES_L]
lines = []; rng = {}
for ep in range(20, 301, 20):
    cells = []
    for (c, n) in cols:
        p = PT[c.split("-")[0]][n]
        o = dict(epoch_curve("product", c, n, p)).get(ep)
        b = [dict(epoch_curve(d, c, n, p)).get(ep) for d in ("qecct", "crossqecct")]
        b = [x for x in b if x]
        r = min(b) / o if (o and b) else None
        cells.append(f"{r:.2f}" if r else "--"); rng.setdefault((c, n), []).append(r)
    lines.append(f"{ep} & " + " & ".join(cells) + "\\\\")
head = " & ".join(f"\\makecell{{{NAME[c].replace('toric ', '')}\\\\{'d' if n == 'depolarizing' else 'i'}}}" for c, n in cols)
wtab("equal_epoch", "epoch & " + head + "\\\\\n\\midrule\n" + "\n".join(lines) + "\n")
allr = [x for v in rng.values() for x in v if x]
wtab("equal_epoch_stats", f"{min(allr):.2f}--{max(allr):.2f}\n")
below1 = [(c, n, i) for (c, n), v in rng.items() for i, x in enumerate(v) if x and x < 1]
print("equal-epoch ratios below 1:", below1)

# =============================================================== S6 output-mixing dynamics
fig, axes = plt.subplots(1, 3, figsize=(W, 2.1))
cm = plt.get_cmap("viridis")
groups = [("toric codes", [(c, n) for c in CODES_T for n in ("independent", "depolarizing")]),
          ("HGP codes", [(c, n) for c in CODES_H for n in ("independent", "depolarizing")] + [(c, "depolarizing") for c in CODES_L])]
fin = []
for gi, (title, members) in enumerate(groups):
    for j, (c, n) in enumerate(members):
        h = history("product", c, n)
        if not h or "mix_A_norm" not in h[-1]: continue
        col = cm(j / max(1, len(members) - 1))
        axes[gi].plot([x["epoch"] for x in h], [x["mix_A_norm"] for x in h], color=col, lw=0.9,
                      label=f"{NAME[c]} {'d' if n == 'depolarizing' else 'i'}")
        fin.append((c, n, h[0]["mix_A_norm"], h[-1]["mix_A_norm"], h[-1]["mix_B_minus_I_norm"], h[-1]["mix_gradA"], h[-1]["mix_gradB"]))
    axes[gi].set_title(f"$\\|A\\|$ during training, {title}", pad=2); axes[gi].set_xlabel("epoch"); axes[gi].grid(True)
    axes[gi].legend(fontsize=5, ncol=2, loc="lower right")
for (lab, kw) in [("full model", {}), ("no output mixing", {"abl": "nooutmix"})]:
    pts = epoch_curve("product", "hgp-625", "depolarizing", 0.04375, **kw)
    axes[2].semilogy(*zip(*pts), marker="o", markersize=2, lw=0.9, label=lab, color=C["product"] if not kw else "#999999")
axes[2].set_title("$[[625,25]]$ dep., LER at $p=0.044$", pad=2); axes[2].set_xlabel("epoch"); axes[2].legend(); axes[2].grid(True)
axes[0].set_ylabel("Frobenius norm")
fig.tight_layout(w_pad=0.8); save(fig, "mixing")
wtab("mixing", "\n".join(f"{TEX[c]} & {'dep.' if n == 'depolarizing' else 'ind.'} & {a0:.2f} & {a:.2f} & {b:.2f}\\\\" for c, n, a0, a, b, ga, gb in fin) + "\n")

# =============================================================== S7 ablations at all 18 points
VAR = [("abl-N10", "$N=10$ layers", dict(N=10, abl="N10")), ("abl-nog", "no $g_\\omega$", dict(abl="nog")),
       ("abl-noler", "$\\lambda_{\\mathrm{LER}}=0$", dict(abl="noler")), ("abl-nooutmix", "no output mixing", dict(abl="nooutmix")),
       ("abl-noshare", "unshared blocks", dict(abl="noshare")), ("abl-puniform", "continuous $p$", dict(abl="puniform"))]
VC = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#a6761d"]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.4))
for ax, c in zip(axes, ["toric-L8", "hgp-625"]):
    base = DF[(DF.decoder == "product") & (DF.code == c) & (DF.noise == "depolarizing")].set_index("p").ler
    for (tag, lab, _), col in zip(VAR, VC):
        d = DF[(DF.decoder == f"product[{tag}]") & (DF.code == c) & (DF.noise == "depolarizing")].set_index("p").ler
        r = (d / base).dropna()
        ax.plot(r.index, r.values, marker="o", markersize=2, color=col, lw=0.9, label=lab)
    ax.axhline(1, color="k", lw=0.6); ax.set_xlabel("$p$"); ax.grid(True)
    if c == "toric-L8": ax.set_yscale("log")
    ax.set_title(f"{NAME[c]}, depolarizing", pad=2)
axes[0].set_ylabel("LER(variant) / LER(full model)")
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.93)); save(fig, "ablations")

TP = {"toric-L8": [0.076471, 0.102941, 0.147059], "hgp-625": [0.020588, 0.041765, 0.057647, 0.078824]}
rows = []
for tag, lab, _ in [("", "full model ($N=6$)", None)] + VAR:
    cells = []
    for c in ["toric-L8", "hgp-625"]:
        dec = "product" + (f"[{tag}]" if tag else "")
        d = DF[(DF.decoder == dec) & (DF.code == c) & (DF.noise == "depolarizing")].set_index("p")
        cells += [f"{d.ler_strict.get(p, np.nan):.3f}" for p in TP[c]]
    rows.append(f"{lab} & " + " & ".join(cells) + "\\\\")
wtab("abl_strict", "\n".join(rows) + "\n")

# =============================================================== S8 inference cost, extended
I = pd.read_csv(os.path.join(RES, "benchmark_inference.csv"))
M = pd.read_csv(os.path.join(RES, "memory.csv")); S = pd.read_csv(os.path.join(RES, "model_stats.csv"))
T = pd.read_csv(os.path.join(RES, "benchmark_training.csv"))


def gi(c, dec, meas, col, p=None):
    d = I[(I.code == c) & (I.decoder == dec) & (I.measurement == meas)]
    if p is not None: d = d[np.isclose(d.p, p)]
    return None if d.empty else float(d[col].iloc[0])


# neural latency (independent of p): graph median/p95, device-resident graph, eager
rows = []
for c in CODES_T + CODES_H + CODES_L:
    p = I[I.code == c].p.unique()[1]
    for dcd in NEURAL:
        g = gi(c, dcd, "latency_b1_gpu_e2e_graph", "median_us", p)
        if g is None: continue
        rows.append(f"{TEX[c] if dcd == 'product' else ''} & {LBL[dcd].replace(' (ours)', '')} & {th(g)} [{th(gi(c, dcd, 'latency_b1_gpu_e2e_graph', 'p95_us', p))}] & "
                    f"{th(gi(c, dcd, 'latency_b1_gpu_device_graph', 'median_us', p))} & {th(gi(c, dcd, 'latency_b1_gpu_e2e_eager', 'median_us', p))}\\\\")
wtab("lat_neural", "\n".join(rows) + "\n")

# classical latency at the three p
rows = []
for c in CODES_T + CODES_H + CODES_L:
    ps = sorted(I[I.code == c].p.unique()); first = True
    for dcd in ["mwpm", "bp", "bposd", "bposd_corr"]:
        v = [(gi(c, dcd, "latency_b1_cpu1core", "median_us", p), gi(c, dcd, "latency_b1_cpu1core", "p95_us", p)) for p in ps]
        if v[0][0] is None: continue
        rows.append(f"{(TEX[c] + ' ($p$=' + ', '.join(f'{p:.3f}' for p in ps) + ')') if first else ''} & {LBL[dcd]} & " +
                    " & ".join(f"{th(a)} [{th(b)}]" for a, b in v) + "\\\\"); first = False
wtab("lat_classical", "\n".join(rows) + "\n")

# worker scaling
rows = []
for c in CODES_T + CODES_H + CODES_L:
    p = sorted(I[I.code == c].p.unique())[1]; first = True
    for dcd in ["mwpm", "bp", "bposd", "bposd_corr"]:
        v = [gi(c, dcd, f"throughput_cpu_workers{w}", "codewords_per_s", p) for w in (1, 4, 8)]
        if v[0] is None: continue
        rows.append(f"{TEX[c] if first else ''} & {LBL[dcd]} & " + " & ".join(th(x) for x in v) + f" & {v[2] / v[0]:.1f}\\\\"); first = False
wtab("workers", "\n".join(rows) + "\n")

# GPU throughput vs batch size, all codes
fig, axes = plt.subplots(2, 5, figsize=(W, 3.3))
for ax, c in zip(axes.flat, CODES_T + CODES_H + CODES_L):
    p = sorted(I[I.code == c].p.unique())[1]
    for dcd in NEURAL:
        Bs, e2e, dev = [], [], []
        for B in (1, 8, 32, 128, 512):
            a = gi(c, dcd, f"throughput_gpu_e2e_B{B}", "codewords_per_s", p); b = gi(c, dcd, f"throughput_gpu_B{B}", "codewords_per_s", p)
            if a: Bs.append(B); e2e.append(a); dev.append(b)
        if Bs:
            ax.loglog(Bs, e2e, color=C[dcd], marker="o", markersize=2, lw=0.9, label=LBL[dcd] + " (e2e)")
            ax.loglog(Bs, dev, color=C[dcd], ls=":", lw=0.9, label=LBL[dcd] + " (device)")
    ax.set_title(NAME[c], pad=2); ax.grid(True, which="major")
axes.flat[-1].axis("off")
for ax in axes[-1]: ax.set_xlabel("batch size $B$")
for ax in axes[:, 0]: ax.set_ylabel("codewords / s")
h, l = axes.flat[0].get_legend_handles_labels()
axes.flat[-1].legend(h, l, loc="center", fontsize=6)
fig.tight_layout(h_pad=0.6, w_pad=0.4); save(fig, "throughput_all")

# memory decomposition
rows = []
for c in CODES_T + CODES_H + CODES_L:
    first = True
    for dcd in NEURAL:
        for B in sorted(M[(M.code == c) & (M.model == dcd)].B.unique()):
            r = M[(M.code == c) & (M.model == dcd) & (M.B == B)].iloc[0]
            if pd.isna(r.peak_allocated_mib):
                cells = ["\\multicolumn{6}{c}{OOM}"]
            else:
                f = lambda x: (th(x) if x >= 100 else f"{x:.1f}")
                cells = [f(r.weights_mib), f(r.inputs_mib), f(r.workspace_mib), f(r.activation_mib), f(r.peak_allocated_mib), f(r.peak_reserved_mib)]
            rows.append(f"{TEX[c] if first else ''} & {LBL[dcd].replace(' (ours)', '')} & {B} & " + " & ".join(cells) + "\\\\"); first = False
    rows.append("\\addlinespace[1pt]")
wtab("memory", "\n".join(rows[:-1]) + "\n")

# independent-noise complexity
rows = []
for c in CODES_T + CODES_H:
    s = S[(S.code == c) & (S.noise == "independent")]
    fl = [s[s.decoder == d].flops_per_codeword_B1.iloc[0] / 1e9 for d in NEURAL]
    pa = [s[s.decoder == d].params_allocated.iloc[0] / 1e6 for d in NEURAL]
    b = s[s.decoder == "bposd"].iloc[0]
    rows.append(f"{TEX[c]} & " + " & ".join(f"{x:.2f}" for x in fl) + " & " + " & ".join(f"{x:.2f}" for x in pa) +
                f" & {b.bp_iters_mean:.0f} & {100 * b.osd_fraction:.0f} & {b.msg_updates_mean_total / 1e3:.0f}\\\\")
wtab("ind_complexity", "\n".join(rows) + "\n")

# large-code runs: loss and LER vs epoch
fig, axes = plt.subplots(1, 2, figsize=(W, 2.1))
for c, col in zip(CODES_L, ["#2e9e46", "#13612a"]):
    h = history("product", c, "depolarizing")
    axes[0].semilogy([x["epoch"] for x in h], [x["loss"] for x in h], color=col, lw=0.9, label=NAME[c])
    pts = epoch_curve("product", c, "depolarizing", 0.04375)
    axes[1].semilogy(*zip(*pts), color=col, marker="o", markersize=2, lw=0.9, label=NAME[c])
axes[0].set_ylabel("training loss"); axes[1].set_ylabel("LER at $p=0.044$ ($2\\times10^4$ shots)")
for ax in axes: ax.set_xlabel("epoch"); ax.grid(True); ax.legend()
fig.tight_layout(w_pad=1.0); save(fig, "large_training")
for c in CODES_L:
    h = history("product", c, "depolarizing"); L = [x["loss"] for x in h]
    print(c, "loss epoch 250 vs 300:", np.mean(L[245:255]), np.mean(L[-10:]))
print("done")
