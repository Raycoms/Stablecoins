#!/usr/bin/env python3
"""
Paper tables and figures from the CSVs written by trends.py (and non_usd.py).

Run trends.py (and optionally non_usd.py) first, then this. Nothing is
re-estimated here: every number comes from the results CSVs.

Tables (.tex, booktabs + threeparttable; also printed to the console):
  Table 1  Main estimates: compliant relative to non-compliant activity at the
           GENIUS dates - level jump and trend change, all chains and by chain
  Table 2  Robustness of the main estimate (all chains, GENIUS signing)
  Table 3  Adjusted growth per month in each regulatory period (all chains)
  Table 4  Non-USD stablecoins: sanctions on A7A5, JPYC launch (if available)
  Table A1 Confounders removed (appendix)

Figures (PDF, sized for a 6.5in text width):
  Figure 1  Weekly activity of compliant vs non-compliant stablecoins (index)
  Figure 2  Compliant share of activity with the fitted segmented trend
  Figure 3  Effect at the GENIUS signing: main estimate, robustness, by chain,
            falsification (EURC)
  Figure A1 Compliant share by chain (appendix)

Layout: graphs_adjusted/ (trends.py), graphs_non_usd/ (non_usd.py) -> paper/
"""
import math
import re
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import trends as T

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
IN_TRENDS = T.OUT                    # graphs_adjusted/
IN_NONUSD = Path("graphs_non_usd")
OUT = Path("paper")

HEADLINE_UNIT = T.ALL
CHAIN_ORDER = ["Ethereum", "Binance Smart Chain", "Polygon", "Tron"]
DISPLAY = {"Binance Smart Chain": "BNB Chain", T.ALL: "All chains"}
EVENT_SHORT = {"GENIUS introduced": "GENIUS intro.", "GENIUS signed into law": "GENIUS signed",
               "MiCA fully applies": "MiCA", "Senate passes": "Senate"}   # figure labels
STARS = [(0.01, "***"), (0.05, "**"), (0.10, "*")]     # on BH q-values
# What goes under each estimate in the tables:
#   "se"   standard error in parentheses, on the same % scale as the estimate
#          (delta method) - the usual format in finance/economics journals
#   "ci"   95% confidence interval in brackets
#   "none" stars only (uncertainty then only in Figure 3)
UNCERTAINTY = "se"
DAGGER = "†"                                      # placebo test passed (p < 0.05)

FIG_WIDTH = 6.5                      # inches (text width); single column ~3.3
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.2, "savefig.bbox": "tight",
    "pdf.fonttype": 42})
C_COMP, C_NON, C_REL, C_FIT, C_RAW = "#2a78d6", "#eb6834", "#222222", "#2a78d6", "#b5b5b5"
C_EVENT, C_SHADE = "#555555", "#1baf7a"
# ----------------------------------------------------------------------------

REL, REL_MAIN, MAIN = T.REL_LABEL, T.REL_MAIN, T.MAIN_ADJUSTMENT
BREAKS = [l for _, l in T.REGULATORY_BREAKS]
SIGN = BREAKS[-1]
METRICS = ["Volume", "Transfers"]


def name(u):
    return DISPLAY.get(u, u)


# ------------------------------------------------------------- loading ------
def read(path, required=True):
    if not path.exists():
        if required:
            raise SystemExit(f"Missing {path} - run trends.py first (current version).")
        return None
    return pd.read_csv(path)


def load():
    d = dict(bt=read(IN_TRENDS / "results_break_tests.csv"),
             gr=read(IN_TRENDS / "results_growth_by_period.csv"),
             cf=read(IN_TRENDS / "results_confounder_coefficients.csv"),
             se=read(IN_TRENDS / "results_series.csv"),
             rt=read(IN_TRENDS / "results_robustness_tests.csv", required=False),
             nu=read(IN_NONUSD / "results_non_usd.csv", required=False))
    if "level_se" not in d["bt"]:
        raise SystemExit("results_break_tests.csv has no level_se - rerun the current trends.py.")
    d["se"]["week"] = pd.to_datetime(d["se"]["week"])
    return d


def pick(df, **kw):
    if df is None:
        return None
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        if k not in df:
            return None
        m &= df[k] == v
    r = df[m]
    return r.iloc[0] if len(r) else None


# ---------------------------------------------------------- formatting ------
def stars(q):
    if q is None or not np.isfinite(q):
        return ""
    return next((s for lim, s in STARS if q < lim), "")


def pct(v, digits=0):
    if not np.isfinite(v):
        return "–"
    x = round(v * 100, digits)
    return f"{x:+.{digits}f}%" if x != 0 else f"{0:.{digits}f}%"


B_ON, B_OFF = "\x01", "\x02"          # bold markers (placebo test passed)


def num(x, digits=0):
    """Plain number, minus sign only, no -0."""
    if not np.isfinite(x):
        return "\u2013"
    x = round(x, digits)
    return f"{x:.{digits}f}" if x != 0 else f"{0:.{digits}f}"


def tagged(text, q=None, p_plac=None):
    bold = p_plac is not None and np.isfinite(p_plac) and p_plac < 0.05
    return (B_ON + text + B_OFF if bold else text) + stars(q)


def below(est, lo, hi, se_pct, digits):
    """Text under an estimate, per UNCERTAINTY."""
    if UNCERTAINTY == "se":
        return f"({num(se_pct, digits)})"
    if UNCERTAINTY == "ci":
        return f"[{num(lo, digits)}, {num(hi, digits)}]"
    return ""


def level_cells(b, se, q=None, p_plac=None):
    """'93***' (bold if placebo passed) + uncertainty, from a log level coefficient, in %."""
    if b is None or not np.isfinite(b):
        return "\u2013", ""
    lo, hi = math.expm1(b - 1.96 * se) * 100, math.expm1(b + 1.96 * se) * 100
    se_pct = math.exp(b) * se * 100                       # delta method: d(e^b - 1)/db = e^b
    return tagged(num(math.expm1(b) * 100), q, p_plac), below(None, lo, hi, se_pct, 0)


def trend_cells(b, se, q=None, p_plac=None):
    """'10.9***' + uncertainty, from a log/week slope change, in pp per month."""
    if b is None or not np.isfinite(b):
        return "\u2013", ""
    lo, hi = T.pm(b - 1.96 * se) * 100, T.pm(b + 1.96 * se) * 100
    se_pm = T.PER_MONTH * math.exp(b * T.PER_MONTH) * se * 100   # delta method
    return tagged(num(T.pm(b) * 100, 1), q, p_plac), below(None, lo, hi, se_pm, 1)


def plain(cell):
    return cell.replace(B_ON, "").replace(B_OFF, "")


def row_cells(r):
    """level + trend cells from a trends.py break-test row."""
    if r is None:
        return ["–", "", "–", ""]
    lv = level_cells(r["level_log"], r["level_se"], r.get("q_level"), r.get("p_level_placebo"))
    tr = trend_cells(r["change_log_week"], r["se"], r.get("q_hac"), r.get("p_placebo"))
    return [lv[0], lv[1], tr[0], tr[1]]


# --------------------------------------------------------------- tables -----
class Table:
    """Rows of (label, [cells]) with optional CI rows and panel headers;
    written as LaTeX (estimate row + CI row), Markdown and CSV."""

    def __init__(self, title, label, header, groups=None, units=None):
        self.title, self.label, self.header, self.groups = title, label, header, groups
        self.units = units
        self.rows, self.notes = [], []

    def panel(self, text):
        self.rows.append(("panel", text, None, None))

    def add(self, label, est, ci=None):
        self.rows.append(("row", label, est, ci))

    def write(self, stem):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{stem}.tex").write_text(self.latex())

    def flat_header(self):
        if not self.groups:
            return self.header
        names = [g for g, span in self.groups for _ in range(span)]
        units = self.units or [""] * len(self.header)
        return [f"{g}: {h} {u}".strip() for g, h, u in zip(names, self.header, units)]

    def frame(self):
        out = []
        for kind, label, est, ci in self.rows:
            if kind == "panel":
                out.append([label] + [""] * len(self.header))
            else:
                out.append([label] + [plain(f"{e} {c}").strip() for e, c in zip(est, ci or [""] * len(est))])
        return pd.DataFrame(out, columns=[""] + self.flat_header())

    def markdown(self):
        f = self.frame()
        lines = [f"**{self.title}**", "", "| " + " | ".join(f.columns) + " |",
                 "|" + "|".join(["---"] + [":-:"] * (len(f.columns) - 1)) + "|"]
        for kind, label, est, ci in self.rows:
            if kind == "panel":
                cells = [f"_{label}_"] + [""] * len(self.header)
            else:
                cells = [label] + [f"{e} {c}".strip().replace("*", "\\*").replace(B_ON, "**").replace(B_OFF, "**")
                                   for e, c in zip(est, ci or [""] * len(est))]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines + [""] + [f"_{n}_" for n in self.notes]) + "\n"

    def latex(self):
        def esc(s):
            s = str(s).replace("\\", r"\textbackslash{}")
            s = s.replace("->", "→")
            for a, b in (("%", r"\%"), ("&", r"\&"), ("_", r"\_"), ("#", r"\#"),
                         ("–", "--"), ("→", r"$\rightarrow$"), ("≥", r"$\geq$"),
                         (" ", r"\quad ")):
                s = s.replace(a, b)
            s = re.sub(r"(\*{1,3})", lambda m: r"$^{" + m.group(1) + "}$", s)
            s = s.replace("<", "$<$").replace(">", "$>$")
            s = re.sub(r"(?<![A-Za-z0-9])-(?=\d)", "$-$", s)        # true minus signs
            s = s.replace(B_ON, r"\textbf{").replace(B_OFF, "}")
            return s.replace(DAGGER, r"$^{\dagger}$")
        n = len(self.header)
        L = [r"\begin{table}[htbp]", r"\centering", r"\begin{threeparttable}",
             rf"\caption{{{esc(self.title)}}}", rf"\label{{tab:{self.label}}}",
             r"\small", rf"\begin{{tabular}}{{l{'c' * n}}}", r"\toprule"]
        if self.groups:
            cells, rules, col = [""], [], 2
            for g, span in self.groups:
                cells.append(rf"\multicolumn{{{span}}}{{c}}{{{esc(g)}}}")
                rules.append(rf"\cmidrule(lr){{{col}-{col + span - 1}}}")
                col += span
            L += [" & ".join(cells) + r" \\", " ".join(rules)]
        L += [" & ".join([""] + [esc(h) for h in self.header]) + r" \\"]
        if self.units:
            L += [" & ".join([""] + [rf"\footnotesize {esc(u)}" for u in self.units]) + r" \\"]
        L += [r"\midrule"]
        for kind, label, est, ci in self.rows:
            if kind == "panel":
                L.append(rf"\addlinespace[2pt]\multicolumn{{{n + 1}}}{{l}}{{\textit{{{esc(label)}}}}} \\")
                continue
            L.append(" & ".join([esc(label)] + [esc(e) for e in est]) + r" \\")
            if ci and any(ci):
                L.append(" & ".join([""] + [rf"\footnotesize {esc(c)}" for c in ci]) + r" \\")
                L.append(r"\addlinespace[3pt]")
        L += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}[flushleft]", r"\footnotesize"]
        if self.notes:
            L += [r"\item \textit{Notes:} " + " ".join(esc(x) for x in self.notes)]
        L += [r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}", ""]
        return "\n".join(L)


UNC_NOTE = {"se": "Standard errors in parentheses (Newey-West, in percent via the delta method).",
            "ci": "95% confidence intervals in brackets (Newey-West).",
            "none": "Confidence intervals in Figure 3."}[UNCERTAINTY]
COMMON_NOTE = (UNC_NOTE + " Stars: Benjamini-Hochberg q < 0.10 (*), 0.05 (**), 0.01 (***). "
               "Bold: larger than at every placebo date.")
JUMP_NOTE = ("Jump: level change at the date relative to the earlier trend. Trend change: change "
             "in monthly growth afterwards.")


def table1(d):
    bt = d["bt"]
    t = Table("Compliant relative to non-compliant stablecoin activity at the GENIUS dates",
              "main", ["Jump", "Trend change"] * 2, [("Volume", 2), ("Transfers", 2)],
              units=["(%)", "(pp/month)"] * 2)
    units = [HEADLINE_UNIT] + [c for c in CHAIN_ORDER
                               if pick(bt, unit=c, group=REL) is not None]
    for brk in reversed(BREAKS):
        t.panel(f"{'Panel A' if brk == SIGN else 'Panel B'}: {brk}")
        for u in units:
            est, ci = [], []
            for m in METRICS:
                c = row_cells(pick(bt, unit=u, group=REL, metric=m, market_adjustment=REL_MAIN, **{"break": brk}))
                est += [c[0], c[2]]
                ci += [c[1], c[3]]
            t.add(name(u), est, ci)
    t.notes = ["Weekly log ratio of compliant to non-compliant activity on the same chains; "
               "the October 2025 crash and chain-specific events are removed.", JUMP_NOTE, COMMON_NOTE,
               "Panel B falls five weeks after MiCA became fully applicable; the two cannot be "
               "separated."]
    return t


def table2(d):
    bt, rt, nu = d["bt"], d["rt"], d["nu"]
    t = Table(f"Robustness of the main estimate ({name(HEADLINE_UNIT).lower()}, {SIGN})",
              "robust", ["Jump", "Trend change"] * 2, [("Volume", 2), ("Transfers", 2)],
              units=["(%)", "(pp/month)"] * 2)

    def add_row(label, rows):
        est, ci = [], []
        for r in rows:
            c = row_cells(r)
            est += [c[0], c[2]]
            ci += [c[1], c[3]]
        t.add(label, est, ci)

    get = lambda df, **kw: [pick(df, metric=m, **{"break": SIGN}, **kw) for m in METRICS]
    t.panel("Specification")
    add_row("Baseline", get(bt, unit=HEADLINE_UNIT, group=REL, market_adjustment=REL_MAIN))
    add_row("With estimated market control", get(bt, unit=HEADLINE_UNIT, group=REL, market_adjustment=MAIN))
    if rt is not None:
        for run in [r for r in rt["run"].unique() if r != "all data"]:
            add_row(run[0].upper() + run[1:], get(rt, unit=HEADLINE_UNIT, group=REL,
                                                 market_adjustment=REL_MAIN, run=run))
    base = get(bt, unit=HEADLINE_UNIT, group=REL, market_adjustment=REL_MAIN)
    est = []
    for r in base:
        est += ["–", (num(r["curved_change_pct_month"] * 100, 1) + stars(r["p_curved"]))
                if r is not None and "curved_change_pct_month" in r else "–"]
    t.add("Curved (quadratic) baseline trend", est, [""] * 4)
    t.panel("Falsification: same issuer, other currency (Ethereum)")
    if nu is not None and "trend_se" in nu:
        for comp in ["USDC vs non-compliant USD", "EURC vs non-compliant USD", "EURC vs USDC"]:
            est, ci = [], []
            for m in METRICS:
                r = pick(nu, comparison=comp, metric=m, event=SIGN)
                if r is None:
                    est += ["–", "–"]
                    ci += ["", ""]
                    continue
                lv = level_cells(r["level_log"], r["level_se"], r.get("q_level"), r.get("p_level_placebo"))
                tr = trend_cells(r["trend_log"], r["trend_se"], r.get("q_trend"), r.get("p_trend_placebo"))
                est += [lv[0], tr[0]]
                ci += [lv[1], tr[1]]
            t.add(comp, est, ci)
    else:
        t.add("(run non_usd.py for the EURC test)", ["–"] * 4, [""] * 4)
    t.notes = ["Baseline as in Table 1, Panel A. Market control: native-token transfer count. "
               "Leave-out rows re-estimate the model without that chain or coin. Curved trend: "
               "quadratic instead of linear baseline (stars on unadjusted p-values). EURC is issued "
               "by Circle like USDC but is euro-denominated.", COMMON_NOTE]
    return t


def table3(d):
    gr = d["gr"]
    periods = [c[:-5] for c in gr.columns if c.endswith(" %/mo")]
    groups = [("Compliant", "Compliant"), ("Non-compliant", "Non-compliant"),
              ("All stablecoins", "All stablecoins"), (REL, "Compliant vs non-compliant")]
    short = [p.replace("GENIUS introduced -> GENIUS signed into law", "introduced → signed")
              .replace("before GENIUS introduced", "before introduction")
              .replace("after GENIUS signed into law", "after signing") for p in periods]
    t = Table(f"Growth per month in each regulatory period, % ({name(HEADLINE_UNIT).lower()})",
              "growth", short)
    for metric in METRICS:
        t.panel(metric)
        for g, lab in groups:
            adj = REL_MAIN if g == REL else MAIN
            r = pick(gr, unit=HEADLINE_UNIT, group=g, metric=metric, market_adjustment=adj)
            if r is None:
                continue
            est = [num(r[f"{p} %/mo"] * 100, 1) for p in periods]
            ci = [below(None, r[f"{p} lo"] * 100, r[f"{p} hi"] * 100,
                        (r[f"{p} hi"] - r[f"{p} lo"]) * 100 / 3.92, 1) for p in periods]
            t.add(lab, est, ci)
            if g != REL:
                rng = gr[(gr.unit == HEADLINE_UNIT) & (gr.group == g) & (gr.metric == metric)]
                t.add("\u2003range across market adjustments",
                      [f"{num(rng[f'{p} %/mo'].min() * 100, 1)} to {num(rng[f'{p} %/mo'].max() * 100, 1)}"
                       for p in periods], [""] * len(periods))
    t.notes = ["Growth per month implied by the model in each period, after removing confounders. "
               "Group levels depend on how the crypto cycle is accounted for: the range row gives the "
               "estimate with no, estimated and one-for-one market control. The relative series "
               "(last row of each panel) needs none.",
               UNC_NOTE.replace("Confidence intervals in Figure 3.", "")]
    return t


def table4(d):
    nu = d["nu"]
    if nu is None:
        return None
    t = Table("Non-USD stablecoins: sanctions on A7A5 and the licensed JPYC launch", "nonusd",
              ["Jump (%)", {"se": "SE", "ci": "95% CI", "none": ""}[UNCERTAINTY]])
    a = nu[nu["part"].str.startswith("2")]
    if len(a):
        t.panel("A7A5 (ruble) relative to USDT on the same chain, transfers")
        for _, r in a[(a["metric"] == "Transfers") & a["comparison"].str.contains("vs")
                      & (a["variant"] == "crash window in")].iterrows():
            e, c = level_cells(r["level_log"], r["level_se"], r["q_level"], r["p_level_placebo"])
            t.add(f"{name(r['chain'])}: {r['event']}", [e, c])
    j = nu[nu["part"].str.startswith("3")]
    if len(j):
        t.panel("JPYC (yen) around the licensed launch, transfers per day")
        for _, r in j[j["metric"] == "Transfers"].iterrows():
            cols = [c for c in r.index if c.startswith("mean ")]
            if r.get("from_zero", False) in (True, "True"):
                t.add(f"{name(r['chain'])}: launched from ~zero",
                      [f"{r[cols[0]]:,.1f} → {r[cols[1]]:,.0f}", "(mean before → after)"])
            else:
                e, c = level_cells(r["level_log"], r["level_se"], r["q_level"], r["p_level_placebo"])
                t.add(name(r["chain"]), [e, c])
    t.notes = ["A7A5: jumps at the US (14 Aug 2025) and EU (23 Oct 2025) sanctions; data start "
               "in May 2025, after the UK sanctions. JPYC: mean daily transfers in the 8 weeks before "
               "and after the 27 Oct 2025 launch.", COMMON_NOTE]
    return t


def table_a1(d):
    cf = d["cf"]
    c = T.main_rows(cf) if hasattr(T, "main_rows") else cf
    c = c[c["group"].isin(["All stablecoins", REL])]
    t = Table("Confounders removed (coefficients)", "confounders", ["All stablecoins", "Compl. vs non-compl."],
              None)
    for u in [x for x in CHAIN_ORDER + [HEADLINE_UNIT] if x in set(c["unit"])]:
        for m in METRICS:
            cu = c[(c.unit == u) & (c.metric == m)]
            if not len(cu):
                continue
            t.panel(f"{name(u)}, {m.lower()}")
            for term in dict.fromkeys(cu["term"]):
                cells = []
                for g in ["All stablecoins", REL]:
                    r = pick(cu, term=term, group=g)
                    if r is None:
                        cells.append("–")
                    elif term == "native":
                        cells.append(f"{r['coef']:.2f}{stars(r['p'])} (elasticity)")
                    else:
                        cells.append(f"{pct(math.expm1(r['coef']))}{stars(r['p'])}")
                t.add("market (native transfers)" if term == "native" else term, cells, ["", ""])
    t.notes = ["Level effects of the confounder dummies (windows: during; steps: from the date on) and "
               "the market elasticity; stars on unadjusted p-values. All chains: only all-chain "
               "confounders, since chains are cleaned of their own first."]
    return t


# -------------------------------------------------------------- figures -----
def events(ax):
    """Event lines and the crash window on a data panel (labels go in the strip)."""
    for d, l in T.REGULATORY_MARKERS:
        ax.axvline(d, color=C_EVENT, ls=":", lw=0.8, zorder=1)
    for d, l in T.REGULATORY_BREAKS:
        ax.axvline(d, color=C_EVENT, ls="--", lw=0.9, zorder=1)
    for s_, e_, l, ch, k in T.CONFOUNDERS:
        if ch is None and k == "window":
            ax.axvspan(s_, e_, color=C_SHADE, alpha=0.10, lw=0, zorder=0)


def event_strip(ax):
    """Thin axis above the panels: event names, staggered so close dates don't collide."""
    ev = sorted([(d, EVENT_SHORT.get(l, l), ":", "#777777") for d, l in T.REGULATORY_MARKERS] +
                [(d, EVENT_SHORT.get(l, l), "--", "#222222") for d, l in T.REGULATORY_BREAKS])
    for k, (d, lab, ls, col) in enumerate(ev):
        # pairs of close dates share a row: first label left of its line, second right
        y = 0.1 if (k // 2) % 2 == 0 else 0.55
        ax.plot([d, d], [0, y + 0.32], color=C_EVENT, ls=ls, lw=0.8)
        ax.text(d, y, (lab + " ") if k % 2 == 0 else (" " + lab), ha="right" if k % 2 == 0 else "left",
                va="bottom", fontsize=7, color=col)
    for s_, e_, l, ch, k in T.CONFOUNDERS:
        if ch is None and k == "window":
            ax.axvspan(s_, e_, ymax=0.12, color=C_SHADE, alpha=0.3, lw=0)
            ax.text(s_ + (e_ - s_) / 2, 0.14, "crash", ha="center", va="bottom", fontsize=6,
                    color="#1a8a60")
    ax.set_ylim(0, 1.1)
    ax.axis("off")


def stack(nrows, row_h=1.9, strip_h=0.38, hspace=0.32):
    """Full-width panels stacked vertically under one event strip (shared x)."""
    fig = plt.figure(figsize=(FIG_WIDTH, strip_h + row_h * nrows + 0.45))
    gs = fig.add_gridspec(nrows + 1, 1, height_ratios=[strip_h] + [row_h] * nrows, hspace=hspace)
    first = fig.add_subplot(gs[1, 0])
    axes = [first] + [fig.add_subplot(gs[i + 1, 0], sharex=first) for i in range(1, nrows)]
    strip = fig.add_subplot(gs[0, 0], sharex=first)
    for ax in axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    event_strip(strip)
    return fig, axes


def date_axis(ax):
    loc = mdates.MonthLocator(bymonth=[1, 4, 7, 10])
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def series(d, unit, group, metric):
    s = d["se"]
    s = s[(s.unit == unit) & (s.group == group) & (s.metric == metric)].set_index("week")
    return s if len(s) else None


def fig1(d):
    """Weekly activity index, compliant vs non-compliant (all chains, raw)."""
    fig, axes = stack(len(METRICS))
    b0, b1 = map(pd.Timestamp, T.INDEX_BASE)
    for ax, m in zip(axes, METRICS):
        for g, col in (("Compliant", C_COMP), ("Non-compliant", C_NON)):
            s = series(d, HEADLINE_UNIT, g, m)
            if s is None:
                continue
            raw = s["raw_log"]
            base = raw[(raw.index >= b0) & (raw.index <= b1)].mean()
            ax.plot(raw.index, 100 * np.exp(raw - base), color=col, lw=1.2, label=g)
        ax.axhline(100, color="#999999", lw=0.7)
        events(ax)
        ax.set_title(m, loc="left", fontweight="bold")
        ax.set_ylabel(f"Index ({b0:%b %Y} = 100)")
        date_axis(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, -0.01))
    return fig


def fig2(d):
    """Compliant share (all chains): observed, confounders removed, fitted trend."""
    bt = d["bt"]
    fig, axes = stack(len(METRICS))
    share = lambda x: 100 / (1 + np.exp(-x))
    for ax, m in zip(axes, METRICS):
        s = series(d, HEADLINE_UNIT, REL, m)
        if s is None:
            continue
        ax.plot(s.index, share(s["raw_log"]), color=C_RAW, lw=0.9, label="Observed")
        ax.plot(s.index, share(s["adjusted_log"]), color=C_REL, lw=1.2, label="Confounders removed")
        ax.plot(s.index, share(s["trend_fit_log"]), color=C_FIT, lw=1.4, label="Segmented trend fit")
        events(ax)
        ax.set_title(m, loc="left", fontweight="bold")
        r = pick(bt, unit=HEADLINE_UNIT, group=REL, metric=m, market_adjustment=REL_MAIN, **{"break": SIGN})
        if r is not None:
            b, se = r["level_log"], r["level_se"]
            lo, hi = math.expm1(b - 1.96 * se) * 100, math.expm1(b + 1.96 * se) * 100
            ax.set_title(f"Jump at signing: {num(math.expm1(b) * 100)}%  "
                         f"(95% CI {num(lo)} to {num(hi)}%)", loc="right", fontsize=7.5,
                         color="#333333")
        lo = np.nanmin(share(s["raw_log"]))
        hi = np.nanmax(share(s["raw_log"]))
        pad = 0.08 * (hi - lo)
        ax.set_ylim(max(0, lo - pad), min(100, hi + pad))
        ax.set_ylabel("Share in compliant\ncoins (%)")
        date_axis(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, -0.01))
    return fig


def fig3(d):
    """Effect at the GENIUS signing: level jump and trend change, with CIs."""
    bt, rt, nu = d["bt"], d["rt"], d["nu"]
    rows = []      # (section, label, metric, b_level, se_level, q_level, b_trend, se_trend, q_trend)

    def from_bt(sec, lab, df, **kw):
        for m in METRICS:
            r = pick(df, metric=m, **{"break": SIGN}, **kw)
            if r is not None:
                rows.append((sec, lab, m, r["level_log"], r["level_se"], r["q_level"],
                             r["change_log_week"], r["se"], r["q_hac"]))

    from_bt("Main estimate", "All chains", bt, unit=HEADLINE_UNIT, group=REL, market_adjustment=REL_MAIN)
    from_bt("Robustness", "+ market control", bt, unit=HEADLINE_UNIT, group=REL, market_adjustment=MAIN)
    if rt is not None:
        for run in [r for r in rt["run"].unique() if r != "all data"]:
            from_bt("Robustness", run, rt, unit=HEADLINE_UNIT, group=REL, market_adjustment=REL_MAIN, run=run)
    for c in CHAIN_ORDER:
        from_bt("By chain", name(c), bt, unit=c, group=REL, market_adjustment=REL_MAIN)
    if nu is not None and "trend_se" in nu:
        for comp, lab in (("EURC vs USDC", "EURC vs USDC (Eth.)"),
                          ("EURC vs non-compliant USD", "EURC vs non-compl. (Eth.)")):
            for m in METRICS:
                r = pick(nu, comparison=comp, metric=m, event=SIGN)
                if r is not None:
                    rows.append(("Falsification", lab, m, r["level_log"], r["level_se"], r["q_level"],
                                 r["trend_log"], r["trend_se"], r.get("q_trend", np.nan)))
    R = pd.DataFrame(rows, columns=["sec", "lab", "metric", "bl", "sl", "ql", "bt", "st", "qt"])
    labels = list(dict.fromkeys(zip(R["sec"], R["lab"])))
    gaps, y, ypos, prev = [], 0, {}, None
    for sec, lab in labels:
        if prev is not None and sec != prev:
            y += 0.6
            gaps.append(y - 0.8)
        ypos[(sec, lab)] = -y
        y += 1
        prev = sec
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 0.9 + 0.27 * y), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    mk = {"Volume": ("o", C_COMP, -0.15), "Transfers": ("s", C_NON, 0.15)}
    for _, r in R.iterrows():
        mrk, col, off = mk[r["metric"]]
        yy = ypos[(r["sec"], r["lab"])] - off
        for ax, b, s, q, f in ((axes[0], r["bl"], r["sl"], r["ql"], lambda v: v),
                               (axes[1], r["bt"], r["st"], r["qt"], lambda v: math.expm1(v * T.PER_MONTH) * 100)):
            if not np.isfinite(b):
                continue
            ax.plot([f(b - 1.96 * s), f(b + 1.96 * s)], [yy, yy], color=col, lw=1)
            ax.plot(f(b), yy, mrk, ms=3.8, color=col, mfc=col if (np.isfinite(q) and q < 0.05) else "white",
                    mew=1, zorder=3)
    axes[0].axvline(0, color="#999999", lw=0.8)
    axes[1].axvline(0, color="#999999", lw=0.8)
    # log-ratio axis; keep only ticks far enough apart that labels can't overlap
    lo, hi = axes[0].get_xlim()
    keep = []
    for v in [-0.75, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, 3, 5, 10]:
        x = math.log1p(v)
        if lo <= x <= hi and (not keep or x - keep[-1] >= 0.14 * (hi - lo)):
            keep.append(x)
    axes[0].set_xticks(keep)
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{math.expm1(v) * 100:+.0f}%"))
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+g}" if v else "0"))
    axes[0].set_xlabel("Level jump at signing (log scale)")
    axes[1].set_xlabel("Trend change after signing (pp per month)")
    axes[0].set_yticks(list(ypos.values()))
    axes[0].set_yticklabels([lab for _, lab in ypos])
    for ax in axes:
        ax.grid(axis="y", visible=False)
        for g in gaps:
            ax.axhline(-g, color="#dddddd", lw=0.7)
    for sec in dict.fromkeys(R["sec"]):
        first = next(ypos[k] for k in ypos if k[0] == sec)
        axes[0].annotate(sec, xy=(0, first + 0.55), xycoords=("axes fraction", "data"), fontsize=6.5,
                         fontstyle="italic", color="#555555", ha="left", va="bottom")
    h = [Line2D([], [], marker=mk[m][0], color=mk[m][1], lw=1, ms=4, label=m) for m in METRICS]
    h.append(Line2D([], [], marker="o", color="#555555", mfc="white", lw=0, ms=4, label="hollow: q ≥ 0.05"))
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def fig_a1(d):
    """Compliant share by chain and metric (confounders removed) with fitted trend."""
    panels_ = [(c, m) for c in CHAIN_ORDER for m in METRICS if series(d, c, REL, m) is not None]
    if not panels_:
        return None
    fig, axes = stack(len(panels_), row_h=1.2, hspace=0.62)
    share = lambda x: 100 / (1 + np.exp(-x))
    for ax, (c, m) in zip(axes, panels_):
        s = series(d, c, REL, m)
        ax.plot(s.index, share(s["raw_log"]), color=C_RAW, lw=0.8)
        ax.plot(s.index, share(s["adjusted_log"]), color=C_REL, lw=1.1)
        ax.plot(s.index, share(s["trend_fit_log"]), color=C_FIT, lw=1.3)
        events(ax)
        ax.set_title(f"{name(c)}, {m.lower()}", loc="left", fontweight="bold", fontsize=8)
        date_axis(ax)
    h = [Line2D([], [], color=C_RAW, lw=1, label="Observed"),
         Line2D([], [], color=C_REL, lw=1.2, label="Confounders removed"),
         Line2D([], [], color=C_FIT, lw=1.3, label="Segmented trend fit")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.035))
    fig.supylabel("Share in compliant coins (%)", fontsize=9)
    return fig


# ----------------------------------------------------------------- main -----
def main():
    d = load()
    OUT.mkdir(parents=True, exist_ok=True)
    tables = [("table1_main", table1(d)), ("table2_robustness", table2(d)),
              ("table3_growth_by_period", table3(d)), ("table4_non_usd", table4(d)),
              ("tableA1_confounders", table_a1(d))]
    for stem, t in tables:
        if t is None:
            continue
        t.write(stem)
        print(t.markdown())
    figs = [("fig1_activity_index", fig1(d)), ("fig2_compliant_share", fig2(d)),
            ("fig3_effects_at_signing", fig3(d)), ("figA1_share_by_chain", fig_a1(d))]
    for stem, f in figs:
        if f is not None:
            f.savefig(OUT / f"{stem}.pdf")
    print(f"Wrote {sum(t is not None for _, t in tables)} tables (.tex) and "
          f"{sum(f is not None for _, f in figs)} figures (.pdf) to {OUT}/")
    print("LaTeX: \\usepackage{booktabs, threeparttable}")
    plt.show()


if __name__ == "__main__":
    main()