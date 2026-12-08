"""Aggregate tables (markdown and CSV) and figures.

Only aggregate results are written to the output directory. The single
subject-level table goes to ``<out>/subject_level/`` which is gitignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from labelaudit.config import Config  # noqa: E402
from labelaudit.evaluate import H1Result, H3Result, MainAudit  # noqa: E402
from labelaudit.io_adni import LABEL  # noqa: E402

SERIES = ["#257de0", "#f47230"]  # categorical slots 1 and 2
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------------------------------------------------------------- markdown

def _fmt(v: object, digits: int = 3) -> str:
    if isinstance(v, bool | np.bool_):
        return "yes" if v else "no"
    if isinstance(v, int | np.integer):
        return str(int(v))
    if isinstance(v, float | np.floating):
        if np.isnan(v):
            return "NA"
        if 0 < v < 10 ** (-digits):  # small positive values such as p-values
            return f"{v:.2e}"
        return f"{v:.{digits}f}"
    if isinstance(v, tuple):
        return "(" + ", ".join(_fmt(x, digits) for x in v) + ")"
    return str(v)


def md_table(df: pd.DataFrame, digits: int = 3) -> str:
    """Render a DataFrame as a GitHub markdown table."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(_fmt(v, digits) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def _write(path: Path, title: str, parts: list[str]) -> None:
    path.write_text(f"# {title}\n\n" + "\n\n".join(parts).rstrip() + "\n", encoding="utf-8")


def _ci(lo: float, hi: float) -> str:
    return f"{_fmt(lo)} to {_fmt(hi)}"


# ---------------------------------------------------------------- figures

def _style(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def fig_w_heldout(main: MainAudit, path: Path) -> None:
    """Histograms of held-out CN W-scores per region against the N(0, 1) target."""
    w = main.normative.w[main.normative.role.eq("validation_cn")]
    n = w.shape[1]
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), squeeze=False)
    grid = np.linspace(-4, 4, 200)
    for ax, region in zip(axes.flat, w.columns, strict=False):
        ax.hist(w[region], bins=np.arange(-4, 4.25, 0.5), density=True, color=SERIES[0],
                edgecolor="white", linewidth=1)
        ax.plot(grid, stats.norm.pdf(grid), color=INK, linewidth=1.5, linestyle="--")
        ax.set_title(f"{region} (n={len(w)})", fontsize=9)
        ax.set_xlabel("W-score")
        _style(ax)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Held-out CN W-scores; dashed line = N(0, 1) target", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_hippocampus(main: MainAudit, cfg: Config, path: Path) -> None:
    """Hippocampus W by baseline label with the criterion 2 threshold."""
    hip = cfg.columns.regions.hippocampus
    t = main.table
    thr = cfg.criterion2.hippocampus_w_threshold
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bins = np.arange(-5, 4.25, 0.25)
    for k, (lab, name) in enumerate(zip((0, 1), cfg.cohort.groups, strict=True)):
        vals = t.loc[t[LABEL] == lab, f"w_{hip}"]
        ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=2,
                color=SERIES[k], label=f"{name} (n={len(vals)})")
    ax.axvline(thr, color=INK, linestyle="--", linewidth=1.2,
               label=f"Criterion 2 threshold (W = {thr:g})")
    ax.set_xlabel("Hippocampus W-score")
    ax.set_ylabel("Density")
    ax.set_title("Hippocampus W by baseline label", fontsize=10)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_roc(res: H3Result, path: Path) -> None:
    """Test-set ROC curves of M0 and M3."""
    y = res.roc_inputs["y"]
    auc = res.aucs.set_index("model")["auc"]
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    styles = {"M0": (SERIES[0], "-"), "M3": (SERIES[1], "--")}
    for m, (color, ls) in styles.items():
        fpr, tpr, _ = roc_curve(y, res.roc_inputs[m])
        ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2,
                label=f"{m} (AUC {auc[m]:.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"Test-set ROC (n CN={res.n_test[0]}, n EMCI={res.n_test[1]})", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- results

@dataclass
class Results:
    """Everything the report needs."""

    data_dir: str
    flow: pd.DataFrame
    normative_check: pd.DataFrame
    flags: pd.DataFrame
    true_precision: pd.DataFrame | None
    h1: H1Result
    h2_rates: pd.DataFrame
    h2_diffs: pd.DataFrame
    h3: H3Result
    sensitivity: pd.DataFrame
    main: MainAudit
    runtime_s: float = 0.0


def _write_flow(r: Results, out: Path) -> None:
    _write(out / "flow_table.md", "Participant flow", [
        "Number of participants remaining after each step.", md_table(r.flow)])


def _write_normative(r: Results, out: Path) -> None:
    chk = r.normative_check
    overall = chk[chk["group"] == "all"]
    n_val = int(overall["n"].iloc[0]) if len(overall) else 0
    show = chk[["group", "region", "n", "mean_w", "mean_ci_low", "mean_ci_high", "sd_w",
                "r_age", "p_age", "mean_ok", "sd_ok", "age_ok"]]
    _write(out / "normative_check.md", "Normative model calibration (held-out CN)", [
        "W-scores of CN never used to fit the normative model. Targets: mean 0 +/- 0.1, "
        "SD 1 +/- 0.1, Pearson r(W, age) not significant (p >= 0.05).",
        f"Sampling error: the standard error of the mean W is about 1/sqrt(n). With the "
        f"{n_val} held-out CN here it is about {1 / np.sqrt(max(n_val, 1)):.3f}; with about "
        "35-55 held-out CN it is about 0.14-0.17. The mean can therefore miss the "
        "0 +/- 0.1 target through sampling error alone, so read the target together with "
        "the 95% CI of the mean. Per-manufacturer rows have even fewer people.",
        "## Overall", md_table(show[show["group"] == "all"]),
        "## Per manufacturer", md_table(show[show["group"] != "all"]),
    ])


def _write_flags(r: Results, out: Path) -> None:
    parts = [md_table(r.flags)]
    if r.true_precision is not None:
        parts += ["## Synthetic data only: true precision against the known truth",
                  "Precision = share of flagged EMCI-labelled people who are truly CN.",
                  md_table(r.true_precision)]
    _write(out / "flags_summary.md", "Flag summary", parts)


def _write_h1(r: Results, out: Path) -> None:
    h = r.h1
    model = pd.DataFrame([{
        "method": h.method, "adjusted_or_double_flag": h.odds_ratio,
        "or_ci_low": h.or_ci[0], "or_ci_high": h.or_ci[1], "p": h.p_value,
        "covariates": ", ".join(c for c in h.covariates if c != "flag"),
    }])
    fisher = pd.DataFrame([{"fisher_or_unadjusted": h.fisher_or, "fisher_p": h.fisher_p}])
    parts = [
        "EMCI-labelled people with an eligible follow-up visit; flags are out-of-fold "
        "from the full cohort (no train/test split). Outcome: reversion to normal by "
        "Jak/Bondi criteria at the earliest complete visit 12-24 months after baseline.",
        "## Reversion rates (Wilson 95% CI)", md_table(h.rates),
        "## Adjusted logistic model: reversion ~ double_flag + age + sex + education",
        md_table(model),
        "## Fisher's exact test (unadjusted)", md_table(fisher),
    ]
    if h.note:
        parts.append(f"Note: {h.note}")
    _write(out / "h1.md", "H1: reversion in double-confirmed vs unflagged EMCI", parts)


def _write_h2(r: Results, cfg: Config, out: Path) -> None:
    _write(out / "h2.md", "H2: precision (reversion rate, PPV proxy) by flag set", [
        "Same sample as H1. The confirmatory comparison is double confirmation against "
        "each criterion used alone (all of its flags). Exclusive subsets are descriptive.",
        "## Reversion rate per flag set (Wilson 95% CI)", md_table(r.h2_rates),
        f"## Differences, double minus single (bootstrap 95% CI, {cfg.bootstrap.n} resamples)",
        md_table(r.h2_diffs),
    ])


def _write_h3(r: Results, out: Path) -> None:
    h = r.h3
    m3 = h.comparisons.set_index("comparison").loc["M3 - M0"]
    flags = pd.DataFrame([h.train_flags])
    _write(out / "h3.md", "H3: non-inferiority of weighted M3 vs unweighted M0", [
        f"Subject-level stratified split. Training: {h.n_train[0]} CN, {h.n_train[1]} EMCI. "
        f"Test: {h.n_test[0]} CN, {h.n_test[1]} EMCI. The normative model, both criteria "
        "and the weights use the training split only; the test split is touched only for "
        "the final evaluation. Features: W-scores of all regions including hippocampus.",
        "## Flags in the training split", md_table(flags),
        "## Test AUC (DeLong 95% CI)", md_table(h.aucs),
        "## Paired differences against M0 (DeLong)", md_table(h.comparisons),
        f"## Verdict: {h.verdict}",
        f"Lower 95% CI bound of AUC_M3 - AUC_M0 = {_fmt(m3['ci_low'])}; non-inferiority "
        f"margin = {_fmt(h.margin)}. Non-inferiority is concluded only when the lower "
        "bound exceeds the margin. A non-significant DeLong p-value on its own is not "
        "evidence of non-inferiority.",
    ])


def _write_sensitivity(r: Results, out: Path) -> None:
    _write(out / "sensitivity.md", "Sensitivity to the hippocampus W threshold", [
        "Criterion 1 and the normative model are unchanged; criterion 2, double "
        "confirmation, H1 and H2 are re-run for each threshold.",
        md_table(r.sensitivity)])


def _write_summary(r: Results, cfg: Config, out: Path) -> None:
    flow_last = r.flow.iloc[-1]
    h1, h3 = r.h1, r.h3
    diffs = r.h2_diffs.set_index("comparison")
    rates = r.h2_rates.set_index("group")
    m3 = h3.comparisons.set_index("comparison").loc["M3 - M0"]
    nc = r.normative_check[r.normative_check["group"] == "all"]
    fl = r.flags.set_index("quantity")["value"]
    analysis_n = r.flow[r.flow["step"].str.startswith("Age, sex")].iloc[0]
    g0, g1 = cfg.cohort.groups
    lines = [
        f"Data directory: `{r.data_dir}`. Run time: {r.runtime_s:.1f} s.",
        "## Cohort",
        f"- Analysis cohort after QC: {int(analysis_n[f'n_{g0}'])} {g0}, "
        f"{int(analysis_n[f'n_{g1}'])} {g1}.",
        f"- {g1} with an eligible follow-up visit (H1/H2 sample): {int(flow_last[f'n_{g1}'])}.",
        "## Normative model (held-out CN)",
        f"- Regions meeting the mean target: {int(nc['mean_ok'].sum())}/{len(nc)}; "
        f"SD target: {int(nc['sd_ok'].sum())}/{len(nc)}; no significant age correlation: "
        f"{int(nc['age_ok'].sum())}/{len(nc)}. See normative_check.md.",
        "## Flags",
        f"- Criterion 1: {int(fl['Criterion 1 flags, EMCI-labelled'])} EMCI and "
        f"{int(fl['Criterion 1 flags, CN-labelled'])} CN flagged.",
        f"- Criterion 2: {int(fl['Criterion 2 flags, EMCI-labelled (CN never flagged)'])} "
        "EMCI flagged.",
        f"- Double-confirmed: {int(fl['Double-confirmed (both criteria, EMCI only)'])}; "
        f"Jaccard overlap among EMCI {_fmt(fl['Overlap among EMCI: Jaccard index'])}.",
        "## H1",
        f"- Reversion: flagged {_fmt(h1.rates.loc[0, 'rate'])} "
        f"({int(h1.rates.loc[0, 'reverted'])}/{int(h1.rates.loc[0, 'n'])}) vs unflagged "
        f"{_fmt(h1.rates.loc[1, 'rate'])} "
        f"({int(h1.rates.loc[1, 'reverted'])}/{int(h1.rates.loc[1, 'n'])}).",
        f"- Adjusted OR ({h1.method}) {_fmt(h1.odds_ratio)}, 95% CI {_ci(*h1.or_ci)}, "
        f"p = {_fmt(h1.p_value)}. H1 {'supported' if h1.or_ci[0] > 1 else 'not supported'} "
        "(criterion: lower CI bound above 1).",
        "## H2",
        f"- Reversion rate (PPV proxy): double {_fmt(rates.loc['Double confirmation', 'rate'])}, "
        f"criterion 1 {_fmt(rates.loc['Criterion 1 (any)', 'rate'])}, "
        f"criterion 2 {_fmt(rates.loc['Criterion 2 (any)', 'rate'])}.",
    ]
    for comp, row in diffs.iterrows():
        lines.append(f"- {comp}: {_fmt(row['difference'])}, 95% CI "
                     f"{_ci(row['ci_low'], row['ci_high'])}.")
    h2_ok = (diffs["ci_low"] > 0).all()
    lines.append(f"- H2 {'supported' if h2_ok else 'not supported'} "
                 "(criterion: both lower CI bounds above 0).")
    lines += [
        "## H3",
        "- Test AUC: " + ", ".join(
            f"{row.model} {_fmt(row.auc)}" for row in h3.aucs.itertuples()) + ".",
        f"- AUC_M3 - AUC_M0 = {_fmt(m3['difference'])}, 95% CI "
        f"{_ci(m3['ci_low'], m3['ci_high'])}; margin {_fmt(h3.margin)}. "
        f"Verdict: **{h3.verdict}**.",
        "## Sensitivity (hippocampus threshold)",
        md_table(r.sensitivity[["threshold", "n_crit2", "n_double", "h1_or", "h1_or_ci_low",
                                "h1_or_ci_high", "h2_rate_double", "h2_diff_vs_crit1",
                                "h2_diff_vs_crit2"]]),
    ]
    if r.true_precision is not None:
        tp = r.true_precision.set_index("group")["precision"]
        lines += [
            "## Synthetic data only: true precision",
            "- " + ", ".join(f"{g}: {_fmt(v)}" for g, v in tp.items()) + ".",
        ]
    lines += ["## Files",
              "flow_table.md, normative_check.md, flags_summary.md, h1.md, h2.md, h3.md, "
              "sensitivity.md; figures/; tables/ (CSV copies)."]
    _write(out / "summary.md", "Summary", lines)


def write_report(r: Results, cfg: Config, out_dir: str | Path) -> list[Path]:
    """Write all aggregate markdown, CSV and figure outputs, plus the subject-level table."""
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "subject_level").mkdir(parents=True, exist_ok=True)
    _write_flow(r, out)
    _write_normative(r, out)
    _write_flags(r, out)
    _write_h1(r, out)
    _write_h2(r, cfg, out)
    _write_h3(r, out)
    _write_sensitivity(r, out)
    _write_summary(r, cfg, out)
    csvs = {"flow_table": r.flow, "normative_check": r.normative_check, "flags_summary": r.flags,
            "h1_rates": r.h1.rates, "h2_rates": r.h2_rates, "h2_differences": r.h2_diffs,
            "h3_auc": r.h3.aucs, "h3_comparisons": r.h3.comparisons,
            "sensitivity": r.sensitivity}
    if r.true_precision is not None:
        csvs["synthetic_true_precision"] = r.true_precision
    for name, df in csvs.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False)
    fig_w_heldout(r.main, out / "figures" / "w_heldout_cn.png")
    fig_hippocampus(r.main, cfg, out / "figures" / "hippocampus_w_by_label.png")
    fig_roc(r.h3, out / "figures" / "roc_m0_m3.png")
    keep = ["subject_id", LABEL, "crit1", "crit2", "double", "own_prob",
            "weight_M0", "weight_M1", "weight_M2", "weight_M3", "eligible", "reversion"]
    r.main.table[keep].to_csv(out / "subject_level" / "audit_table.csv", index=False)
    return sorted(out.rglob("*"))
