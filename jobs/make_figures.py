"""Build all report figures from the ACT runs.
Reads ~/act_logs/results.csv (refreshed by collect_results.py) and the Slurm logs.
Writes PNGs + summary.md to ~/act_figures_out/. Missing runs are skipped, so it can be run anytime."""
import csv, pathlib, re, statistics as st, subprocess, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = pathlib.Path.home()
LOGS = HOME / "act_logs"
OUT = HOME / "act_figures_out"
OUT.mkdir(exist_ok=True)

# Validated default categorical palette (slots 1-3, fixed order) + neutral inks
C = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.dpi": 200, "legend.frameon": False, "lines.linewidth": 2,
})

# ---------- results ----------
collect = HOME / "act_jobs" / "collect_results.py"
if collect.exists():
    subprocess.run([sys.executable, str(collect)], stdout=subprocess.DEVNULL)
rows = list(csv.DictReader(open(LOGS / "results.csv"))) if (LOGS / "results.csv").exists() else []


def res(run, ev="TE", col="success"):
    for r in rows:
        if r["run"] == run and r["eval"] == ev and r.get(col) not in ("", None):
            return float(r[col])
    return None


def agg(runs, ev="TE", col="success"):
    vals = [v for v in (res(r, ev, col) for r in runs) if v is not None]
    if not vals:
        return None, None, 0
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0), len(vals)


SEEDS = [0, 1, 2]
summary = ["# ACT experiments - summary (auto-generated)\n",
           "Success = Transfer (%), mean over available seeds; n = number of seeds; 50 rollouts each.\n"]


def bar_groups(ax, groups, series, colors, ylabel="Success rate (%)"):
    """groups: list of x labels; series: list of (name, [ (mean,std,n) per group ])."""
    k = len(series)
    width = 0.8 / k
    for i, (name, vals) in enumerate(series):
        for g, (m, s, n) in enumerate(vals):
            x = g - 0.4 + width * (i + 0.5)
            if m is None:
                ax.text(x, 2, "pending", ha="center", va="bottom", rotation=90, color=MUTED, fontsize=7)
                continue
            ax.bar(x, m, width * 0.92, color=colors[i], label=name if g == 0 or not ax.get_legend_handles_labels()[1].count(name) else None)
            if n > 1:
                ax.errorbar(x, m, yerr=[[min(s, m)], [min(s, 100 - m)]], color=INK, capsize=3, lw=1)   # clipped to [0, 100]
            ax.text(x, m + (s or 0) + 1.5, f"{m:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    if len(series) > 1:
        ax.legend(seen.values(), seen.keys(), loc="upper center", ncol=len(series), fontsize=8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 125 if len(series) > 1 else 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)



def line_pts(ax, pts, col, ls, mk, label):
    """pts: (x, mean, std, n). Line + error bars; filled marker = several seeds, hollow = single seed."""
    xs, ms_, sd, ns = zip(*pts)
    ax.plot(xs, ms_, color=col, ls=ls, lw=2, label=label, marker=mk, ms=6, mfc=col)
    for x, m, s, n in pts:
        if n > 1:
            ax.errorbar([x], [m], yerr=[s], color=col, capsize=3, lw=1)
        else:
            ax.plot([x], [m], marker=mk, ms=6, mfc=SURF, mec=col, mew=1.5, ls="none")


# ---------- Fig 1: loss curves (log scale, L1 vs KL) ----------
def parse_log(path):
    val, mode = [], None
    for line in open(path, errors="ignore"):
        if "Val loss:" in line:
            mode = "val"
        elif "Train loss:" in line:
            mode = "train"
        m = re.search(r"l1: ([\d.]+) kl: ([\d.]+) loss: ([\d.]+)", line)
        if m and mode == "val":
            val.append(tuple(float(x) for x in m.groups()))
        if m:
            mode = None
    return val


curves = {}
for p in LOGS.glob("slurm_*.log"):
    run = p.name[len("slurm_"):].rsplit("_", 1)[0]
    v = parse_log(p)
    if len(v) > len(curves.get(run, [])):
        curves[run] = v

loss_runs = [("cube_scripted_baseline_seed0", "Original (7 layers, uses 1st)"),
             ("cube_scripted_dec1_seed0", "1 decoder layer"),
             ("cube_scripted_declast_seed0", "Fixed (7 layers, uses last)")]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for (run, label), col in zip(loss_runs, C):
    v = curves.get(run)
    if not v:
        continue
    ep = list(range(len(v)))
    for ax, j in [(axes[0], 0), (axes[1], 1)]:
        y = [max(x[j], 1e-4) for x in v]
        w = 25
        sm = [st.median(y[max(0, i - w // 2):i + w // 2 + 1]) for i in range(len(y))]   # centred rolling median
        ax.plot(ep, y, color=col, lw=0.6, alpha=0.18)
        ax.plot(ep, sm, color=col, lw=2, label=label)
for ax, t in zip(axes, ["Validation L1 (action reconstruction), rolling median (25 epochs)", "Validation KL (CVAE regulariser), rolling median (25 epochs)"]):
    ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_title(t, loc="left", fontsize=10)
axes[0].legend(loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "fig1_loss_curves.png"); plt.close(fig)

# ---------- Fig 2: success vs chunk size, original vs fixed decoder, TE vs no TE ----------
KS = [1, 10, 50, 100, 200, 400]
def orig_runs(k): return [f"cube_scripted_baseline_seed{s}" for s in SEEDS] if k == 100 else [f"cube_scripted_k{k}_seed{s}" for s in SEEDS]
def fixed_runs(k): return [f"cube_scripted_declast_seed{s}" for s in SEEDS] if k == 100 else [f"cube_scripted_declast_k{k}_seed{s}" for s in SEEDS]

fig, ax = plt.subplots(figsize=(9.5, 4.2))
summary.append("\n## Success vs chunk size k\n\n| decoder | eval | " + " | ".join(f"k={k}" for k in KS) + " |\n|---|---|" + "---|" * len(KS))
for (name, fn), col in zip([("Original decoder", orig_runs), ("Fixed decoder", fixed_runs)], C):
    for ev, ls, mk in [("TE", "-", "o"), ("noTE", "--", "s")]:
        pts = [(k, *agg(fn(k), ev)) for k in KS]
        summary.append(f"| {name} | {ev} | " + " | ".join("-" if m is None else f"{m:.0f} (n={n})" for _, m, s, n in pts) + " |")
        pts = [p for p in pts if p[1] is not None]
        if not pts:
            continue
        dodge = 1.0 if ev == "TE" else 1.07   # small horizontal offset so error bars don't overlap
        line_pts(ax, [(p[0] * dodge, p[1], p[2], p[3]) for p in pts], col, ls, mk,
                 f"{name}, {'with' if ev == 'TE' else 'without'} temporal ensemble")
ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
ax.set_xlabel("Chunk size k (log scale)"); ax.set_ylabel("Success rate (%)"); ax.set_ylim(0, 105)
ax.set_title("Success vs chunk size - scripted Cube Transfer", loc="left", fontsize=10)
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.text(0.01, 0.01, "Filled markers: mean +/- std over seeds. Hollow markers: single seed.", fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT / "fig2_chunk_size.png"); plt.close(fig)

# ---------- Fig 3: decoder variants (seeds), TE vs no TE ----------
variants = [("Original\n83.9M params", "baseline"), ("1 layer\n51.6M params", "dec1"), ("Fixed (last layer)\n83.9M params", "declast")]
series = []
summary.append("\n## Decoder variants (k=100)\n\n| variant | eval | success mean | std | n |\n|---|---|---|---|---|")
for ev, col in [("TE", C[0]), ("noTE", C[1])]:
    vals = []
    for lab, key in variants:
        m, s, n = agg([f"cube_scripted_{key}_seed{x}" for x in SEEDS], ev)
        vals.append((m, s, n))
        summary.append(f"| {lab.splitlines()[0]} | {ev} | {'-' if m is None else f'{m:.1f}'} | {'-' if s is None else f'{s:.1f}'} | {n} |")
    series.append(("With temporal ensemble" if ev == "TE" else "Without temporal ensemble", vals))
fig, ax = plt.subplots(figsize=(7, 4))
bar_groups(ax, [v[0] for v in variants], series, C)
ax.set_title("Decoder variants - mean +/- std over seeds", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig3_decoder_variants.png"); plt.close(fig)

# ---------- Fig 4: messy demonstrations (main extension) ----------
datasets = [("Clean (scripted)", None), ("Pauses", "pauses"), ("Two styles", "multimodal")]
def messy_run(d, v):
    if d is None:
        return {"k100": [f"cube_scripted_baseline_seed{s}" for s in SEEDS], "k1": ["cube_scripted_k1_seed0"],
                "nocvae": [f"cube_scripted_nocvae_seed{s}" for s in SEEDS]}[v]
    return {"k100": [f"{d}_k100_seed0"], "k1": [f"{d}_k1_seed0"], "nocvae": [f"{d}_nocvae_k100_seed0"]}[v]
mvars = [("ACT (k=100)", "k100"), ("No chunking (k=1)", "k1"), ("No CVAE (k=100)", "nocvae")]
series = []
summary.append("\n## Messy demonstrations (TE eval)\n\n| dataset | " + " | ".join(m[0] for m in mvars) + " |\n|---|" + "---|" * len(mvars))
table = {d[0]: [] for d in datasets}
for (vlab, v), col in zip(mvars, C):
    vals = [agg(messy_run(d, v), "TE") for _, d in datasets]
    for (dl, _), x in zip(datasets, vals):
        table[dl].append("-" if x[0] is None else f"{x[0]:.0f}")
    series.append((vlab, vals))
for dl, cells in table.items():
    summary.append(f"| {dl} | " + " | ".join(cells) + " |")
fig, ax = plt.subplots(figsize=(8, 4))
bar_groups(ax, [d[0] for d in datasets], series, C)
ax.set_title("Messy demonstrations - which ACT component handles which variability?", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig4_messy_demos.png"); plt.close(fig)

# ---------- Fig 5: KL weight beta ----------
betas = [0, 1, 10, 100]
def beta_runs(b): return [f"cube_scripted_baseline_seed{s}" for s in SEEDS] if b == 10 else [f"cube_scripted_beta{b}_seed0"]
vals = [agg(beta_runs(b), "TE") for b in betas]
summary.append("\n## KL weight beta (TE eval)\n\n| beta | " + " | ".join(str(b) for b in betas) + " |\n|---|" + "---|" * len(betas))
summary.append("| success | " + " | ".join("-" if m is None else f"{m:.0f}" for m, _, _ in vals) + " |")
fig, ax = plt.subplots(figsize=(6, 3.8))
bar_groups(ax, [f"\u03b2 = {b}" + (" (paper)" if b == 10 else "") for b in betas], [("Success", vals)], C)
ax.set_title("Sensitivity to the KL weight \u03b2", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig5_kl_weight.png"); plt.close(fig)


# ---------- Fig 6: data efficiency ----------
NS = [5, 10, 25, 50, 100, 200]
def n_runs(n): return [f"cube_scripted_baseline_seed{s}" for s in SEEDS] if n == 50 else [f"cube_n{n}_seed{s}" for s in SEEDS]
fig, ax = plt.subplots(figsize=(9.5, 4.2))
summary.append("\n## Data efficiency (1 demo = 8 s)\n\n| eval | " + " | ".join(f"n={n} ({n * 8 / 60:.1f} min)" for n in NS) + " |\n|---|" + "---|" * len(NS))
for (ev, ls, mk), col in zip([("TE", "-", "o"), ("noTE", "--", "s")], C):
    pts = [(n, *agg(n_runs(n), ev)) for n in NS]
    summary.append(f"| {ev} | " + " | ".join("-" if m is None else f"{m:.0f} (n={k})" for _, m, sd, k in pts) + " |")
    pts = [p for p in pts if p[1] is not None]
    if pts:
        line_pts(ax, pts, col, ls, mk, "With temporal ensemble" if ev == "TE" else "Without temporal ensemble")
ax.axvline(50, color=MUTED, lw=1, ls=":")
ax.text(52, 5, "our default\n(50 demos = 6.7 min)", color=MUTED, fontsize=8)
ax.set_xscale("log"); ax.set_xticks(NS); ax.set_xticklabels([f"{n}\n({n * 8 / 60:.1f} min)" for n in NS])
ax.set_xlabel("Number of demonstrations (minutes of data)"); ax.set_ylabel("Success rate (%)"); ax.set_ylim(0, 105)
ax.set_title("How much data does ACT need? - scripted Cube Transfer", loc="left", fontsize=10)
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.text(0.01, 0.01, "Filled markers: mean +/- std over seeds. Hollow markers: single seed.", fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT / "fig6_data_efficiency.png"); plt.close(fig)

# ---------- Fig 7: what information does ACT use? ----------
inputs = [("Full input", "full"), ("Blind\n(black images)", "blind"), ("No joint\nangles", "noqpos"),
          ("Half res.\n240x320", "half"), ("Quarter res.\n120x160", "quarter"), ("Grayscale", "gray")]
def in_runs(m): return [f"cube_scripted_baseline_seed{s}" for s in SEEDS] if m == "full" else [f"cube_input_{m}_seed{s}" for s in SEEDS]
series = []
summary.append("\n## Input ablation\n\n| eval | " + " | ".join(i[0].replace(chr(10), " ") for i in inputs) + " |\n|---|" + "---|" * len(inputs))
for ev in ["TE", "noTE"]:
    vals = [agg(in_runs(m), ev) for _, m in inputs]
    summary.append(f"| {ev} | " + " | ".join("-" if v[0] is None else f"{v[0]:.0f}" for v in vals) + " |")
    series.append(("With temporal ensemble" if ev == "TE" else "Without temporal ensemble", vals))
fig, ax = plt.subplots(figsize=(10, 4))
bar_groups(ax, [i[0] for i in inputs], series, C)
ax.set_title("What information does ACT actually use?", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig7_inputs.png"); plt.close(fig)

# ---------- Fig 8: reactivity - success vs chunk size, normal vs cube moved at t=40 ----------
PKS = [10, 50, 100, 200, 400]
P = "_perturb40"
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
summary.append("\n## Perturbation test (cube moved at t=40) vs chunk size\n\n| decoder | condition | eval | " + " | ".join(f"k={k}" for k in PKS) + " |\n|---|---|---|" + "---|" * len(PKS))
for ax, ev in zip(axes, ["TE", "noTE"]):
    for (name, fn), col in zip([("Original decoder", orig_runs), ("Fixed decoder", fixed_runs)], C):
        for cond, suffix, ls, mk in [("normal", "", "-", "o"), ("cube moved", P, "--", "s")]:
            pts = [(k, *agg([r + suffix for r in fn(k)], ev)) for k in PKS]
            summary.append(f"| {name} | {cond} | {ev} | " + " | ".join("-" if m is None else f"{m:.0f} (n={n})" for _, m, sd, n in pts) + " |")
            pts = [p_ for p_ in pts if p_[1] is not None]
            if pts:
                line_pts(ax, pts, col, ls, mk, f"{name}, {cond}")
    ax.set_xscale("log"); ax.set_xticks(PKS); ax.set_xticklabels([str(k) for k in PKS])
    ax.set_xlabel("Chunk size k (log scale)"); ax.set_ylim(0, 105)
    ax.set_title("With temporal ensemble" if ev == "TE" else "Without temporal ensemble", loc="left", fontsize=10)
axes[0].set_ylabel("Success rate (%)")
axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.suptitle("Reactivity: what happens when the cube is moved mid-episode (t = 40)?", x=0.01, ha="left", fontsize=11)
fig.text(0.01, 0.01, "Solid: normal test. Dashed: cube teleported at step 40. Filled markers: mean +/- std over seeds; hollow: single seed.", fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig(OUT / "fig8_perturbation.png"); plt.close(fig)

# ---------- Fig 9: recovery demonstrations ----------
models = [("Baseline k=100\n50 demos", [f"cube_scripted_baseline_seed{s}" for s in SEEDS]),
          ("Recovery v1 k=100\n50 demos", [f"recovery_k100_seed{s}" for s in SEEDS]),
          ("Baseline k=100\n100 demos", [f"cube_n100_seed{s}" for s in SEEDS]),
          ("Recovery v2 k=100\n100 demos", [f"recovery100_seed{s}" for s in SEEDS]),
          ("Baseline k=50\n50 demos", [f"cube_scripted_k50_seed{s}" for s in SEEDS]),
          ("Recovery v2 k=50\n100 demos", [f"recovery100_k50_seed{s}" for s in SEEDS])]
series = []
summary.append("\n## Recovery demonstrations (TE eval)\n\n| model | normal | cube moved t=40 |\n|---|---|---|")
vals_n = [agg(r, "TE") for _, r in models]
vals_p = [agg([x + P for x in r], "TE") for _, r in models]
for (lab, _), vn, vp in zip(models, vals_n, vals_p):
    f = lambda v: "-" if v[0] is None else f"{v[0]:.0f} (n={v[2]})"
    summary.append(f"| {lab.replace(chr(10), ', ')} | {f(vn)} | {f(vp)} |")
fig, ax = plt.subplots(figsize=(12, 4.2))
bar_groups(ax, [m[0] for m in models], [("Normal test", vals_n), ("Cube moved at t = 40", vals_p)], C)
ax.set_title("Does training on recovery demonstrations make ACT more robust? (with temporal ensemble)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig9_recovery.png"); plt.close(fig)

# ---------- Fig 10: camera dropout - does ACT start using joint positions? ----------
CD = [("Baseline\n(no dropout)", [f"cube_scripted_baseline_seed{s}" for s in SEEDS]),
      ("Camera dropout\np = 0.3", [f"cube_camdrop30_seed{s}" for s in SEEDS]),
      ("Camera dropout\np = 0.5", [f"cube_camdrop50_seed{s}" for s in SEEDS])]
CONDS = [("Normal test", ""), ("Joint positions zeroed at test", "_noqpos"), ("Camera black t=100-200", "_blackout")]
summary.append("\n## Camera dropout (patch 07)\n\n| model | eval | normal | qpos zeroed | camera blackout |\n|---|---|---|---|---|")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, ev in zip(axes, ["TE", "noTE"]):
    series = [(cn, [agg([r + suf for r in runs], ev) for _, runs in CD]) for cn, suf in CONDS]
    for (lab, runs) in CD:
        cells = []
        for cn, suf in CONDS:
            m, sd, n = agg([r + suf for r in runs], ev)
            cells.append("-" if m is None else f"{m:.0f} (n={n})")
        summary.append(f"| {lab.replace(chr(10), ' ')} | {ev} | " + " | ".join(cells) + " |")
    bar_groups(ax, [m[0] for m in CD], series, C)
    ax.set_title("With temporal ensemble" if ev == "TE" else "Without temporal ensemble", loc="left", fontsize=10)
axes[1].set_ylabel("")
fig.suptitle("Camera dropout in training: robustness to a camera blackout vs dependence on joint positions", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "fig10_camera_dropout.png"); plt.close(fig)

# ---------- Fig 11: image augmentation vs test-time corruptions (TE) ----------
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
AM = [("Baseline", [f"cube_scripted_baseline_seed{s}" for s in SEEDS]),
      ("Aug: shift", [f"cube_aug_shift_seed{s}" for s in SEEDS]),
      ("Aug: color", [f"cube_aug_color_seed{s}" for s in SEEDS]),
      ("Aug: shift + color", [f"cube_aug_both_seed{s}" for s in SEEDS])]
AC = [("Clean", ""), ("Dark\n(x0.6)", "_dark"), ("Warm tint", "_tint"), ("Camera shift\n(20 px)", "_shift"), ("Pixel noise\n(std 0.05)", "_noise")]
grid = np.full((len(AM), len(AC)), np.nan); lab = [["" for _ in AC] for _ in AM]
summary.append("\n## Image augmentation vs corruptions (TE)\n\n| model | " + " | ".join(c[0].replace(chr(10), ' ') for c in AC) + " |\n|---|" + "---|" * len(AC))
for i, (mn, runs) in enumerate(AM):
    for j, (cn, suf) in enumerate(AC):
        m, sd, n = agg([r + suf for r in runs], "TE")
        if m is not None:
            grid[i, j] = m; lab[i][j] = f"{m:.0f}" + (f"\n±{sd:.0f} (n={n})" if n > 1 else "\n(n=1)")
    summary.append(f"| {mn} | " + " | ".join(l.replace(chr(10), ' ') or '-' for l in lab[i]) + " |")
cmap = LinearSegmentedColormap.from_list("seq", ["#f2f6fc", "#9dc0ee", "#2a78d6", "#123f78"])
fig, ax = plt.subplots(figsize=(10, 4.2))
im = ax.imshow(np.nan_to_num(grid, nan=-1), cmap=cmap, vmin=0, vmax=100, aspect="auto")
ax.grid(False)
for i in range(len(AM)):
    for j in range(len(AC)):
        v = grid[i, j]
        txt = "pending" if np.isnan(v) else lab[i][j]
        ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=("#ffffff" if (not np.isnan(v) and v > 55) else INK))
ax.set_xticks(range(len(AC))); ax.set_xticklabels([c[0] for c in AC])
ax.set_yticks(range(len(AM))); ax.set_yticklabels([m[0] for m in AM])
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Success rate (%)"); cb.outline.set_visible(False)
ax.set_title("Image augmentation: success under test-time image corruptions (with temporal ensemble)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig11_augmentation.png"); plt.close(fig)

# ---------- summary ----------
summary.append("\n## Paper reference (Table I, scripted Cube Transfer): Touched 97 / Lifted 90 / Transfer 86\n")
(OUT / "summary.md").write_text("\n".join(summary) + "\n")
print(f"Figures + summary.md written to {OUT}")
for f in sorted(OUT.iterdir()):
    print("  ", f.name)
