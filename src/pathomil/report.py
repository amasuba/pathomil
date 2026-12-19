"""Tables and the main figure from a finished run."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import evaluate


def figure(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summary.copy()
    s["row"] = s["encoder"] + " / " + s["aggregator"]
    rows = list(dict.fromkeys(s["row"]))
    fig, ax = plt.subplots(figsize=(3.5 + 0.5 * len(rows), 2.8))
    for scheme, dx, marker, label in (("random", -0.12, "o", "random split"), ("site", 0.12, "s", "hospital held out")):
        g = s[s["scheme"] == scheme].set_index("row").reindex(rows)
        x = [i + dx for i in range(len(rows))]
        ax.errorbar(x, g["auc"], yerr=[g["auc"] - g["auc_lo"], g["auc_hi"] - g["auc"]], fmt=marker,
                    capsize=3, ms=5, lw=1, label=label, color="0.15" if scheme == "random" else "tab:red")
    ax.set_xticks(range(len(rows)), rows, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Slide-level AUC")
    ax.set_title("Random split against hospital held out", loc="left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    ax.margins(x=0.15)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _md(df: pd.DataFrame, floats: int = 3) -> str:
    d = df.copy()
    for c in d.select_dtypes("float").columns:
        d[c] = d[c].map(lambda v: f"{v:.{floats}f}")
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False))


def run(cfg: dict, probe_table: pd.DataFrame | None = None) -> Path:
    run_dir = Path(cfg["paths"]["runs"]) / cfg["run_name"]
    out = run_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    preds = evaluate.collect(run_dir)
    nb = cfg["eval"].get("n_boot", 2000)
    summary = evaluate.summary_table(preds, nb)
    comps = evaluate.comparisons(preds, nb)
    summary.to_csv(out / "summary.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    figure(summary, out / "auc_random_vs_site.png")
    parts = [f"# Results: {cfg['run_name']}", "",
             "AUC is pooled over the out-of-fold predictions (probabilities averaged over seeds); the interval is a "
             "95% bootstrap interval that resamples hospitals. `fold_auc_mean` and `fold_auc_sd` are over every "
             "seed and fold.", "", _md(summary), "",
             "## Paired comparisons", "", "Differences in AUC with 95% hospital-resampling intervals; "
             "`resolved` means the interval excludes zero.", "", _md(comps), ""]
    if probe_table is None and (out / "site_probe.csv").exists():
        probe_table = pd.read_csv(out / "site_probe.csv")
    if probe_table is not None:
        probe_table.to_csv(out / "site_probe.csv", index=False)
        parts += ["## Site probe", "", "Balanced accuracy of predicting the hospital from the slide's mean "
                  "tile embedding (5-fold CV), against chance and against the label-only control.", "",
                  _md(probe_table), ""]
    parts += ["![AUC under the two schemes](auc_random_vs_site.png)", ""]
    (out / "results.md").write_text("\n".join(parts))
    print(f"report written to {out}")
    return out
