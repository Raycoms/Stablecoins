#!/usr/bin/env python3
# Non-USD stablecoins: three things they add to the regulation analysis.
#
#   1. EURC vs USDC (falsification test). Same issuer (Circle), same chains,
#      same compliance status, different currency and home market. If the
#      shift toward compliant coins at the GENIUS signing is about US dollar
#      regulation, USDC should jump relative to non-compliant USD coins and
#      EURC should not (EURC vs USDC drops).
#   2. A7A5 (rouble) and sanctions: regulation as prohibition. Level shifts at
#      the US (OFAC) and EU sanction dates, for A7A5 alone and relative to USDT
#      on the same chain.
#   3. JPYC (yen): what a licensed launch looks like on-chain (descriptive +
#      a simple level test at the launch).
#
# Same model, tests and conventions as trends.py (imported from the same
# folder): segmented regression on weekly log activity, Newey-West SEs,
# Benjamini-Hochberg FDR, placebo-in-time test, events counted from the first
# week with most days on or after them, day checks. References: see trends.py.
#
# Gaps: a single small coin often has no row on days without transfers, so a
# missing day inside its active span counts as zero. A sum over several coins
# (the non-compliant USD reference) is missing on any day one of them lacks,
# so a gap never shows up as a dip.
#
# FX: activity_usd.csv volume is in USD, so a EUR, RUB or JPY coin's volume also
# moves with the exchange rate. Transfer counts are the FX-free measure and the
# main one here. Optional FX_FILES convert volume back into the coin's currency.
#
# Layout: chains/<chain>/<coin>/activity_usd.csv     Output: graphs_non_usd/
# Requires: trends.py in the same folder; pip install statsmodels scipy
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

import trends as T

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
OUT = Path("graphs_non_usd")
NON_USD = {"EURC", "EURS", "EURT", "EURI", "EURCV", "EURE", "AEUR", "EUROE",
           "A7A5", "JPYC", "GYEN", "XSGD", "BRZ", "TRYB", "CNHT", "XAUT", "PAXG"}

# 1. EURC test: uses trends.py's REGULATORY_BREAKS, markers and confounders
EURC, USDC = "EURC", "USDC"

# 2. Sanctions on A7A5 (level shifts; data start ~May 2025, after the UK sanctions)
A7A5, A7A5_CONTROL = "A7A5", "USDT"
SANCTIONS = [("2025-08-14", "US OFAC sanctions"),
             ("2025-10-23", "EU sanctions announced")]
SANCTION_MARKERS = [("2025-11-25", "EU ban in force")]

# 3. JPYC launch
JPYC = "JPYC"
JPYC_TEST = ("2025-10-27", "Regulated JPYC launched")
JPYC_MARKERS = [("2025-08-18", "JPYC registered (Payment Services Act)")]
JPYC_WINDOW_WEEKS = 8       # before/after comparison window
JPYC_FROM_ZERO = 1.0        # < this many transfers/day before the launch =
                            # "launched from ~zero": % change not meaningful

PLACEBO_GAP_WEEKS = 3       # A7A5/JPYC have < 1 year of data: 4 weeks leaves fewer than
                            # T.MIN_PLACEBOS (20) placebo weeks for A7A5, 3 leaves >= 23

# Optional FX conversion of USD volume -> coin currency:
#   {coin: "path.csv"} with columns time,usd_per_unit (daily). None = keep USD.
FX_FILES = {"EURC": None, "A7A5": None, "JPYC": None}

ALPHA = T.ALPHA
COLORS = {"USDC": "#2a78d6", "EURC": "#1baf7a", "noncompliant": "#eb6834",
          "A7A5": "#e34948", "USDT": "#eb6834", "JPYC": "#6250d6"}
SANCTION_COLOR = "#e34948"
# ----------------------------------------------------------------------------

as_dates = lambda events: [(pd.Timestamp(d), l) for d, l in events]
SANCTIONS, SANCTION_MARKERS = as_dates(SANCTIONS), as_dates(SANCTION_MARKERS)
JPYC_TEST, JPYC_MARKERS = as_dates([JPYC_TEST])[0], as_dates(JPYC_MARKERS)
METRICS = [("transfer_count", "Transfers"), ("volume", "Volume")]   # FX-free first


# ---------------------------------------------------------------- data ------
def load():
    # All coins (no balanced-panel filter; trends.load also runs the day checks),
    # plus the USD non-compliant coins active through the whole window per chain
    # (the reference group).
    T.BALANCED = False
    data = T.load(T.ROOT)
    weeks = data["time"].dt.to_period("W").nunique()
    act = data[data["transfer_count"] > 0]
    share = act.groupby(["chain", "coin"])["time"].apply(lambda t: t.dt.to_period("W").nunique() / weeks)
    group = data.groupby(["chain", "coin"])["group"].first()
    ref = {}
    for (chain, coin), s in share.items():
        if group[(chain, coin)] == "noncompliant" and coin.upper() not in NON_USD \
                and s >= T.BALANCE_MIN_SHARE:
            ref.setdefault(chain, []).append(coin)
    return data, ref


def fx_rate(coin):
    f = FX_FILES.get(coin)
    if not f:
        return None
    return pd.read_csv(f, parse_dates=["time"]).set_index("time")["usd_per_unit"].sort_index()


def weekly(data, chain, coins, col):
    # Weekly mean of daily activity summed over coins (None if no data); no day is
    # dropped. A coin's missing day (no row) means no transfers, so it counts as
    # zero; a value the day checks set missing is left out of that week's mean.
    # One coin: the series runs from its first to its last record. Several coins:
    # it runs over the whole window, a coin counting as zero before its launch.
    d = data[(data.chain == chain) & data.coin.str.upper().isin({c.upper() for c in coins})]
    if d.empty:
        return None
    if len(coins) == 1:
        days = pd.date_range(d["time"].min(), d["time"].max(), freq="D")
    else:
        days = pd.date_range(data["time"].min(), data["time"].max(), freq="D")
    parts = []
    for coin, dc in d.groupby("coin"):
        grp = dc.groupby("time")[col]
        daily = grp.sum(min_count=1).reindex(days)
        daily = daily.where(grp.size().reindex(days).notna(), 0.0)
        fx = fx_rate(coin.upper()) if col == "volume" else None
        if fx is not None:
            daily = daily / fx.reindex(daily.index).ffill()
        parts.append(daily)
    daily = pd.concat(parts, axis=1)
    r = daily.resample(T.WEEK, label="left", closed="left")
    wk = r.mean().where(r.count() >= 4).sum(axis=1, min_count=len(parts)).dropna()
    return wk if len(wk) else None


def from_first_activity(s):
    on = s[s > 0]
    return s[s.index >= on.index[0]] if len(on) else None


def logs(s):
    return np.log1p(s.astype(float).clip(lower=0))


# --------------------------------------------------------------- model ------
def its(y, events, windows=(), markers=(), kinks=True, levels=True):
    # Segmented regression: const + trend + per event a bend (kink<k>) and/or a
    # jump (level<k>) + confounder dummies (win<j>), with named columns for
    # trends.test. Returns a dict usable by trends.placebo_t.
    y = y.dropna()
    if len(y) < 30:
        return None
    idx = y.index
    t = ((idx - idx[0]).days / 7).to_numpy(float)
    week = lambda d: (T.week_of(d) - idx[0]).days / 7
    used = [(d, l) for d, l in events if T.around_ok(t, week(d))]
    X = pd.DataFrame({"const": 1.0, "trend": t}, index=idx)
    for k, (d, l) in enumerate(used if kinks else []):
        X[f"kink{k}"] = np.clip(t - week(d), 0, None)
    for k, (d, l) in enumerate(used if levels else []):
        X[f"level{k}"] = (idx >= T.week_of(d)).astype(float)
    marks = [d for d, _ in used] + [d for d, _ in markers]
    for j, (s, e, l) in enumerate(windows):
        D = (idx >= T.week_of(s)) & ((idx < T.week_of(e + pd.Timedelta(days=1))) if e is not None else True)
        if 4 <= D.sum() <= len(D) - 4:
            X[f"win{j}"] = np.asarray(D, float)
            marks.append(s)
    res = T.ols_hac(y, X)
    results = []
    for k, (d, l) in enumerate(used):
        row = dict(event=l, date=d.date())
        if kinks:
            row["kink"] = T.test(res, f"kink{k} = 0")
        if levels:
            row["level"] = T.test(res, f"level{k} = 0")
        results.append(row)
    return dict(results=results, X=X, y=y, t=t, idx=idx, marks=marks)


def test_rows(r, key):
    # One row per event: level jump and trend change, HAC p, placebo p.
    if r is None:
        return []
    has = lambda part: any(part in x for x in r["results"])
    pl_step = T.placebo_t(r, "step", PLACEBO_GAP_WEEKS) if has("level") else np.array([])
    pl_kink = T.placebo_t(r, "kink", PLACEBO_GAP_WEEKS) if has("kink") else np.array([])
    rows = []
    for x in r["results"]:
        row = dict(key, event=x["event"], date=x["date"])
        if "level" in x:
            b, se, p = x["level"]
            row.update(level_pct=math.expm1(b), level_lo=math.expm1(b - T.Z * se),
                       level_hi=math.expm1(b + T.Z * se), level_log=b, level_se=se, p_level=p,
                       p_level_placebo=T.placebo_p(b / se, pl_step), n_level_placebo=len(pl_step))
        if "kink" in x:
            b, se, p = x["kink"]
            row.update(trend_change_pct_month=T.pm(b), trend_log=b, trend_se=se, p_trend=p,
                       p_trend_placebo=T.placebo_p(b / se, pl_kink), n_trend_placebo=len(pl_kink))
        rows.append(row)
    return rows


def windows_for(chain, kinds=("window", "coin")):
    # trends.py confounders that apply to a relative series on this chain
    return [(s, e if kind == "window" else None, l)
            for s, e, l, kind in T.confounders_for(chain) if kind in kinds]


# ------------------------------------------------------------ analyses ------
def eurc_test(data, ref):
    # USDC vs non-compliant USD, EURC vs non-compliant USD, EURC vs USDC
    rows, series = [], {}
    chains = sorted(set(data.loc[data.coin.str.upper() == EURC, "chain"]) &
                    set(data.loc[data.coin.str.upper() == USDC, "chain"]))
    pairs = [("USDC vs non-compliant USD", "USDC", "noncompliant"),
             ("EURC vs non-compliant USD", "EURC", "noncompliant"),
             ("EURC vs USDC", "EURC", "USDC")]
    for chain in chains:
        if not ref.get(chain):
            continue
        for col, mlabel in METRICS:
            s = {"USDC": weekly(data, chain, [USDC], col), "EURC": weekly(data, chain, [EURC], col),
                 "noncompliant": weekly(data, chain, ref[chain], col)}
            if any(v is None for v in s.values()):
                continue
            series[(chain, col)] = s
            for label, a, b in pairs:
                r = its((logs(s[a]) - logs(s[b])).dropna(), T.REGULATORY_BREAKS, windows_for(chain),
                        T.REGULATORY_MARKERS, kinks=True, levels=T.REGULATORY_LEVEL_SHIFT)
                rows += test_rows(r, dict(part="1 EURC test", chain=chain, comparison=label, metric=mlabel))
        comp = data[(data.chain == chain) & (data.group == "compliant")]
        for col, mlabel in METRICS:
            tot = comp[col].sum()
            if tot > 0:
                sh = comp.loc[comp.coin.str.upper() == EURC, col].sum() / tot
                print(f"  {chain}: EURC is {sh:.1%} of compliant {mlabel.lower()} "
                      f"(trends.py counts it as compliant)")
    return rows, series


def sanctions_test(data):
    rows, series = [], {}
    for chain in sorted(set(data.loc[data.coin.str.upper() == A7A5, "chain"])):
        for col, mlabel in METRICS:
            a = weekly(data, chain, [A7A5], col)
            a = from_first_activity(a) if a is not None else None
            if a is None:
                continue
            u = weekly(data, chain, [A7A5_CONTROL], col)
            series[(chain, col)] = dict(A7A5=a, USDT=u)
            if col == METRICS[0][0]:
                print(f"  {chain} A7A5: {len(a)} weeks from {a.index[0]:%Y-%m-%d}, "
                      f"{(a > 0).mean():.0%} with transfers")
            variants = [("A7A5 alone", logs(a))]
            if u is not None:
                variants.append((f"A7A5 vs {A7A5_CONTROL}", (logs(a) - logs(u)).dropna()))
            for label, y in variants:
                for wname, w in (("crash window in", windows_for(chain, ("window",))), ("no crash window", [])):
                    r = its(y, SANCTIONS, w, SANCTION_MARKERS, kinks=False, levels=True)
                    rows += test_rows(r, dict(part="2 A7A5 sanctions", chain=chain, comparison=label,
                                              metric=mlabel, variant=wname))
    return rows, series


def jpyc_launch(data):
    rows, series = [], {}
    w = pd.Timedelta(weeks=JPYC_WINDOW_WEEKS)
    day = JPYC_TEST[0]
    mean_in = lambda s, lo, hi: s[(s.index >= lo) & (s.index < hi)].mean() if s is not None else np.nan
    for chain in sorted(set(data.loc[data.coin.str.upper() == JPYC, "chain"])):
        tr = weekly(data, chain, [JPYC], "transfer_count")
        for col, mlabel in METRICS:
            j = weekly(data, chain, [JPYC], col)
            j = from_first_activity(j) if j is not None else None
            if j is None:
                continue
            series[(chain, col)] = j
            r = its(logs(j), [JPYC_TEST], [], JPYC_MARKERS, kinks=False, levels=True)
            if r is None:
                print(f"  {chain} JPYC {mlabel.lower()}: only {len(j)} weeks of data - chart only")
            out = test_rows(r, dict(part="3 JPYC launch", chain=chain, comparison="JPYC alone", metric=mlabel))
            for x in out:
                x[f"mean {JPYC_WINDOW_WEEKS}w before"] = mean_in(j, day - w, day)
                x[f"mean {JPYC_WINDOW_WEEKS}w after"] = mean_in(j, day, day + w)
                x["from_zero"] = bool(mean_in(tr, day - w, day) < JPYC_FROM_ZERO)
            rows += out
    return rows, series


# ------------------------------------------------------------- reading ------
def verdict(r):
    if not r["q_level"] < ALPHA:
        return "no clear jump"
    word = "jump up" if r["level_log"] > 0 else "drop"
    if r["n_level_placebo"] < T.MIN_PLACEBOS:
        return word + " (placebo underpowered)"
    return ("ROBUST: " + word) if r["p_level_placebo"] < ALPHA else word + " (placebo not confirming)"


# -------------------------------------------------------------- figures -----
def index(s, base=None):
    b = np.nan
    if base is not None:
        b = s[(s.index >= pd.Timestamp(base[0])) & (s.index <= pd.Timestamp(base[1]))].mean()
    if not np.isfinite(b) or b <= 0:
        b = s.iloc[:4].mean()
    return 100 * s / b


def mark(ax, events, color, ls="--", label=True):
    for d, l in events:
        ax.axvline(d, color=color, ls=ls, lw=1.1, zorder=3)
        if label:
            ax.text(d, 0.97, l + " ", rotation=90, va="top", ha="right", fontsize=6.5,
                    color=color, transform=ax.get_xaxis_transform(),
                    bbox=dict(fc="white", ec="none", alpha=0.6, pad=0.3))


def fig_eurc(series):
    keys = sorted(series)
    fig, axes = plt.subplots(len(keys), 2, sharex=True, squeeze=False, figsize=(11, 0.9 + 2.3 * len(keys)))
    names = (("USDC", "USDC"), ("EURC", "EURC"), ("noncompliant", "non-compliant USD coins"))
    for i, (chain, col) in enumerate(keys):
        s = series[(chain, col)]
        ax, ax2 = axes[i]
        for k, lab in names:
            ax.plot(index(s[k], T.INDEX_BASE), color=COLORS[k], lw=1.3, label=lab)
        ax2.plot(index(np.exp(logs(s["EURC"]) - logs(s["USDC"])).dropna(), T.INDEX_BASE), color="#222222", lw=1.3)
        for a in (ax, ax2):
            a.axhline(100, color="#999999", lw=0.8)
            T.decorate(a, chain, label=(i == 0))
            a.tick_params(labelsize=7.5)
        ax.set_ylabel(f"{chain}\n{dict(METRICS)[col]} index", fontsize=9)
        if i == 0:
            ax.set_title("Activity (Jan 2025 = 100)", fontsize=10)
            ax2.set_title("EURC relative to USDC (Jan 2025 = 100)", fontsize=10)
    T.month_axis(axes[-1])
    h = [Line2D([], [], color=COLORS[k], lw=1.6, label=l) for k, l in names]
    h.append(Line2D([], [], color="#222222", lw=1.6, label="EURC / USDC"))
    T.finish(fig, "EURC vs USDC: same issuer, different currency (weekly)", h)
    return fig


def fig_a7a5(series):
    keys = sorted(series)
    fig, axes = plt.subplots(len(keys), 2, sharex=True, squeeze=False, figsize=(11, 0.9 + 2.3 * len(keys)))
    for i, (chain, col) in enumerate(keys):
        s = series[(chain, col)]
        ax, ax2 = axes[i]
        ax.plot(index(s["A7A5"]), color=COLORS["A7A5"], lw=1.3)
        if s["USDT"] is not None:
            ax.plot(index(s["USDT"][s["USDT"].index >= s["A7A5"].index[0]]), color=COLORS["USDT"],
                    lw=1.1, alpha=0.8)
            ax2.plot(index(np.exp(logs(s["A7A5"]) - logs(s["USDT"])).dropna()), color="#222222", lw=1.3)
        for a in (ax, ax2):
            a.axhline(100, color="#999999", lw=0.8)
            mark(a, SANCTIONS, SANCTION_COLOR, label=(i == 0))
            mark(a, SANCTION_MARKERS, SANCTION_COLOR, ls=":", label=(i == 0))
            for s0, e0, l in windows_for(chain, ("window",)):
                a.axvspan(s0, e0, color=T.CONF_COLOR, alpha=0.12, zorder=0)
            a.tick_params(labelsize=7.5)
        ax.set_ylabel(f"{chain}\n{dict(METRICS)[col]} index", fontsize=9)
        if i == 0:
            ax.set_title("Activity (first 4 weeks = 100)", fontsize=10)
            ax2.set_title(f"A7A5 relative to {A7A5_CONTROL} on the same chain", fontsize=10)
    T.month_axis(axes[-1], 1)
    h = [Line2D([], [], color=COLORS["A7A5"], lw=1.6, label="A7A5"),
         Line2D([], [], color=COLORS["USDT"], lw=1.6, label=A7A5_CONTROL),
         Line2D([], [], color="#222222", lw=1.6, label=f"A7A5 / {A7A5_CONTROL}"),
         Line2D([], [], color=SANCTION_COLOR, ls="--", lw=1.1, label="sanctions")]
    T.finish(fig, "A7A5 (rouble stablecoin) around the sanctions (weekly)", h)
    return fig


def fig_jpyc(series):
    keys = sorted(series)
    fig, axes = plt.subplots(len(keys), 1, sharex=True, squeeze=False, figsize=(10, 0.9 + 2.0 * len(keys)))
    for i, (chain, col) in enumerate(keys):
        ax = axes[i][0]
        ax.plot(series[(chain, col)], color=COLORS["JPYC"], lw=1.3)
        mark(ax, JPYC_MARKERS + [JPYC_TEST], "#555555", label=(i == 0))
        ax.set_ylabel(f"{chain}\n{dict(METRICS)[col]}\n(daily avg per week)", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    T.month_axis([axes[-1][0]], 1)
    T.finish(fig, "JPYC (yen stablecoin) around its licensed launch",
             [Line2D([], [], color=COLORS["JPYC"], lw=1.6, label="JPYC")])
    return fig


def fig_forest(res):
    # Level jumps with CI on a log-ratio axis (a halving and a doubling are
    # equally far from 0), labelled in %.
    d = res[res["level_pct"].notna()].copy()
    if "from_zero" in d:
        d = d[~d["from_zero"].fillna(False).astype(bool)]   # % from ~0 is meaningless
    if "variant" in d:
        d = d[d["variant"].isna() | (d["variant"] == "crash window in")]
    d["row"] = d["part"].str[2:] + " · " + d["chain"] + " · " + d["comparison"] + " · " + d["event"]
    rows = list(dict.fromkeys(d["row"]))
    fig, axes = plt.subplots(1, len(METRICS), sharey=True, squeeze=False, figsize=(11, 1.4 + 0.3 * len(rows)))
    ypos = {r: len(rows) - 1 - k for k, r in enumerate(rows)}
    part_color = {"1": "#2a78d6", "2": SANCTION_COLOR, "3": COLORS["JPYC"]}
    for j, (col, mlabel) in enumerate(METRICS):
        ax = axes[0][j]
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_xlim(math.log1p(-0.8), math.log1p(4.5))
        for _, r in d[d["metric"] == mlabel].iterrows():
            y, c, b, se = ypos[r["row"]], part_color[r["part"][0]], r["level_log"], r["level_se"]
            ax.plot([b - T.Z * se, b + T.Z * se], [y, y], color=c, lw=1)
            ax.plot(b, y, "o", ms=4.5, mec=c, mfc=c if r["q_level"] < ALPHA else "white", zorder=3)
        lo, hi = ax.get_xlim()
        ax.set_xticks([math.log1p(v) for v in [-0.75, -0.5, -0.25, 0, 0.5, 1, 2, 4] if lo <= math.log1p(v) <= hi])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{math.expm1(v):+.0%}"))
        ax.set_title(mlabel, fontsize=10)
        ax.set_xlabel(f"level jump at the event ({1 - ALPHA:.0%} CI)", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
    axes[0][0].set_yticks([ypos[r] for r in rows])
    axes[0][0].set_yticklabels(rows, fontsize=7)
    T.finish(fig, "Level jumps at regulatory events, non-USD stablecoins",
             [Line2D([], [], color="#555555", marker="o", mfc="white", lw=0, label=f"filled = FDR q < {ALPHA}")])
    return fig


# ----------------------------------------------------------------- main -----
def main():
    plt.style.use(T.STYLE if T.STYLE in plt.style.available else "default")
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Reading {T.ROOT} ...")
    data, ref = load()
    if T.DAY_CHECKS:
        pd.DataFrame(T.DAY_CHECKS).to_csv(OUT / "day_checks.csv", index=False)
        print(f"  all {len(T.DAY_CHECKS)} flagged days in {OUT}/day_checks.csv")
    for chain, coins in sorted(ref.items()):
        print(f"  non-compliant USD reference on {chain}: {', '.join(sorted(coins))}")

    print("\n1. EURC vs USDC")
    r1, s1 = eurc_test(data, ref)
    print("2. A7A5 and sanctions")
    r2, s2 = sanctions_test(data)
    print("3. JPYC launch")
    r3, s3 = jpyc_launch(data)
    res = pd.DataFrame(r1 + r2 + r3)
    if res.empty:
        print("None of EURC (with USDC), A7A5 or JPYC found under", T.ROOT)
        return
    res["q_level"] = T.bh_q(res["p_level"])          # FDR family: all rows of this script
    if "p_trend" in res:
        res["q_trend"] = T.bh_q(res["p_trend"])
    res["level_verdict"] = res.apply(verdict, axis=1)
    fz = res["from_zero"].fillna(False).astype(bool) if "from_zero" in res else pd.Series(False, index=res.index)
    res.loc[fz, "level_verdict"] = "launched from ~zero: % change not meaningful"
    res.to_csv(OUT / "results_non_usd.csv", index=False)
    few = res["n_level_placebo"] < T.MIN_PLACEBOS
    if few.any():
        print(f"\nWARNING: {few.sum()} of {len(res)} level tests have fewer than {T.MIN_PLACEBOS} placebo "
              f"weeks (min {res['n_level_placebo'].min()}): their placebo p can't reach {ALPHA}.")

    pd.set_option("display.width", 230)
    pd.set_option("display.max_rows", 300)
    show = res.assign(**{"level jump": res["level_pct"].map("{:+.0%}".format),
                         f"{1 - ALPHA:.0%} CI": [f"{a:+.0%} .. {b:+.0%}" for a, b in zip(res.level_lo, res.level_hi)]})
    show.loc[fz, ["level jump", f"{1 - ALPHA:.0%} CI"]] = "n/a"
    for c in [c for c in show.columns if c.startswith("mean ")]:
        show[c] = show[c].map(lambda v: f"{v:,.2f}" if np.isfinite(v) else "")
    for part, d in show.groupby("part", sort=True):
        cols = ["chain", "comparison", "metric"]
        cols += ["variant"] if "variant" in d and d["variant"].notna().any() else []
        cols += ["event", "level jump", f"{1 - ALPHA:.0%} CI", "level_verdict"]
        if part.startswith("1"):
            d = d.assign(**{"trend change %/mo": d["trend_change_pct_month"].map("{:+.1%}".format)})
            cols.insert(-1, "trend change %/mo")
        if part.startswith("3"):
            cols += [c for c in d.columns if c.startswith("mean ")]
        print(f"\n{part.upper()}:")
        print(d[cols].to_string(index=False))

    figs = [(name, f(s)) for name, f, s in (("eurc_vs_usdc", fig_eurc, s1), ("a7a5_sanctions", fig_a7a5, s2),
                                             ("jpyc_launch", fig_jpyc, s3)) if s]
    figs.append(("level_jumps_non_usd", fig_forest(res)))
    with PdfPages(OUT / "all_graphs.pdf") as pdf:
        for name, fig in figs:
            fig.savefig(OUT / f"{name}.pdf")
            pdf.savefig(fig)
    print(f"\nWrote {len(figs)} figures + results_non_usd.csv to {OUT}/")
    plt.show()


if __name__ == "__main__":
    main()