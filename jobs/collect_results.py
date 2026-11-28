"""Collect all ACT eval results into ~/act_logs/results.csv and print a table."""
import pathlib, re, csv
CKPT = pathlib.Path.home() / "act_ckpt"
OUT = pathlib.Path.home() / "act_logs" / "results.csv"
rows = []
for run in sorted(CKPT.iterdir()):
    if not run.is_dir() or run.name.startswith("test"):
        continue
    files = {"noTE": run / "result_noTE.txt", "TE": run / "result_TE.txt"}
    if not files["noTE"].exists() and not files["TE"].exists():   # seed-0 runs used script v1 (TE only)
        files = {"TE": run / "result_policy_best.txt"}
    for mode, f in files.items():
        if not f.exists():
            continue
        txt = f.read_text()
        r = {"run": run.name, "eval": mode}
        m = re.search(r"Success rate:\s*([\d.]+)", txt)
        r["success"] = round(float(m.group(1)) * 100, 1) if m else ""
        for k, a, b in re.findall(r"Reward >= (\d): (\d+)/(\d+)", txt):
            r[f"reward>={k}"] = round(100 * int(a) / int(b), 1)
        rows.append(r)
cols = ["run", "eval", "success", "reward>=1", "reward>=2", "reward>=3", "reward>=4"]
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
print(f"{'run':36s} {'eval':5s} {'succ%':>6s} {'touch':>6s} {'lift':>6s} {'r>=3':>6s} {'transf':>6s}")
for r in rows:
    print(f"{r['run']:36s} {r['eval']:5s} " + " ".join(f"{str(r.get(c, '')):>6s}" for c in cols[2:]))
print(f"\nSaved {len(rows)} rows to {OUT}")
