#!/usr/bin/env python3
# How did stablecoin activity change over time across the regulatory periods,
# once confounding events are taken out?
#
# Design: interrupted time series (segmented regression) with covariates, on
# weekly log activity per chain x group:
#
#   log activity_t = a + b t + sum_k [c_k (t - R_k)+ + l_k 1(t >= R_k)]   <- regulatory breaks
#                    + g * log native activity_t                          <- market activity
#                    + sum_j d_j D_j,t                                    <- confounder events
#                    + e_t
#
#   * R_k: REGULATORY_BREAKS, where the trend may bend (c_k) and jump (l_k).
#     Growth per month in each period = b + sum of c_k so far.
#   * native activity (native TRANSFER count by default) controls for chain-wide
#     swings; g is estimated, fixed at 0, or fixed at 1 (ADJUSTMENTS).
#   * D_j: CONFOUNDERS, temporary windows or permanent level steps.
#   * Balanced panel: only coins active through the whole window.
#   "Adjusted activity" = actual minus the fitted market and confounder parts.
#
# Inference: OLS with Newey-West standard errors, Benjamini-Hochberg FDR over
# all break tests, and a placebo-in-time test (one extra bend at every ordinary
# week; the real break's |t| must beat them).
#
# Conventions
#   * Weeks are labelled by their Monday. An event counts from the first week
#     in which most days (>= 4 of 7) fall on or after it (week_of).
#   * A group's day is missing unless every coin of the group reports that day,
#     so a coin's gap never shows up as a dip in the group total.
#   * Days that are zero, missing, or far from a coin's 4-week median are
#     logged and written to OUT/day_checks.csv.
#
# References
#   Segmented regression ITS     Wagner et al. 2002, J Clin Pharm Ther 27(4):299-309;
#                                Lopez Bernal, Cummins & Gasparrini 2017, Int J Epidemiol 46(1):348-355
#   Controls / covariates in ITS Lopez Bernal, Cummins & Gasparrini 2018, Int J Epidemiol 47(6):2082-2093
#   Newey-West HAC SEs           Newey & West 1987, Econometrica 55(3):703-708 (statsmodels OLS, cov_type="HAC")
#   HAC lag rule 4(T/100)^(2/9)  Newey & West 1994, Rev Econ Stud 61(4):631-653
#   Benjamini-Hochberg FDR       Benjamini & Hochberg 1995, JRSS B 57(1):289-300 (scipy false_discovery_control);
#                                valid under positive dependence: Benjamini & Yekutieli 2001, Ann Stat 29(4)
#   Placebo-in-time test         Abadie, Diamond & Hainmueller 2015, AJPS 59(2):495-510;
#                                Bertrand, Duflo & Mullainathan 2004, QJE 119(1):249-275
#   Placebo p = (1 + k)/(1 + N)  Phipson & Smyth 2010, Stat Appl Genet Mol Biol 9(1)
#   % effect = exp(coef) - 1     Halvorsen & Palmquist 1980, AER 70(3):474-475
#   Own choices (no reference): quadratic-baseline check, collinearity rule,
#   OLS floor on the SE, dust filter threshold.
#
# Layout: chains/<chain>/<coin>/activity_usd.csv     Output: graphs_adjusted/
# Requires: pip install statsmodels scipy
import math
import re
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
ROOT = Path("chains")
OUT = Path("graphs_adjusted")
FILENAME = "activity_usd.csv"
START, END = "2024-09-01", None     # analysis window (None = end of data)

REGULATORY_BREAKS = [               # tested: the trend may bend and jump here
    ("2025-02-04", "GENIUS introduced"),
    ("2025-07-18", "GENIUS signed into law"),
]
REGULATORY_MARKERS = [              # drawn only, but kept free of placebos
    ("2024-12-30", "MiCA fully applies"),   # move to REGULATORY_BREAKS to test MiCA
    ("2025-06-17", "Senate passes"),
]

# Confounders: (start, end, label, chains, kind); chains None = every chain
#   "window": temporary effect between start and end (end inclusive)
#   "step":   permanent level shift on the whole chain (cancels in "rel")
#   "coin":   permanent level shift that hits compliant and non-compliant
#             coins differently (kept in "rel")
CONFOUNDERS = [
    ("2025-10-10", "2025-11-30", "Oct 10 crash + aftermath", None, "window"),
    # Ethereum
    ("2025-05-07", None, "Pectra", ["Ethereum"], "step"),
    ("2025-07-22", None, "Gas limit 45M", ["Ethereum"], "step"),
    ("2025-12-03", None, "Fusaka + 60M gas", ["Ethereum"], "step"),
    # BNB Smart Chain
    ("2025-04-25", "2025-06-17", "Binance Alpha points farming", ["Binance Smart Chain"], "window"),
    ("2025-04-29", None, "Lorentz + gas 1->0.1 gwei", ["Binance Smart Chain"], "step"),
    ("2025-06-30", None, "Maxwell (0.75s blocks)", ["Binance Smart Chain"], "step"),
    ("2025-10-01", None, "Gas 0.1->0.05 gwei", ["Binance Smart Chain"], "step"),
    # BNB Chain sponsored "0 Fee Carnival": which stablecoins move gas-free
    #   Jul 1 2025 - Oct 31 2025:  USDT + USD1 free, USDC no longer free
    #   from Nov 1 2025:           USDC + USD1 free, USDT no longer free
    ("2025-07-01", None, "0-fee: USDC out (USDT, USD1 stay)", ["Binance Smart Chain"], "coin"),
    ("2025-11-01", None, "0-fee: USDC in, USDT out", ["Binance Smart Chain"], "coin"),
]

# "All chains" = sum of the chains, each first cleaned of its own confounders
# (estimated in that chain's model); the total is then fitted with only the
# all-chain confounders. Events on different chains a few days apart could
# not be told apart in the total.
CLEAN_ALL_BY_CHAIN = True
REL_CONFOUNDER_KINDS = {"window", "coin"}   # chain-wide steps cancel in "rel"

REGULATORY_LEVEL_SHIFT = True   # False = breaks only bend, no jump
MIN_WEEKS_AROUND_BREAK = 6      # weekly points needed before and after a break, else the
                                # break (and with it the fit) is dropped
COLLINEAR_WEEKS = 3             # confounder steps this close to a break are left
                                # out (reported): the break's jump includes them
CURVATURE_CHECK = True          # refit with a quadratic baseline; a real break survives
HAC_FLOOR_AT_OLS = True         # report max(Newey-West SE, OLS SE); False = textbook

NATIVE_CONTROL = "transfer_count"   # native column as market control; None = none;
                                    # NATIVE_CONST = native volume at a constant price;
                                    # or a dict per metric
NATIVE_UNITS_FILE = "activity.csv"  # native volume in token units (time, volume)
NATIVE_CONST = "native_volume_const_price"
DUST_FILE = "amount_distribution_usd.csv"   # daily transfer counts per USD size bucket
DUST_BELOW_EXP = -2                 # transfers below 10^-2 USD = dust (None = keep dust)
DUST_MIN_COVER = 0.9                # dust file must cover >= 90% of active days
VOLUME_MAX = 1e12                   # daily volumes above this are a known data bug -> missing

# Day checks: zero / missing days inside a coin's active span, and days more than
# DAY_FACTOR x above or below the centred DAY_WINDOW-day median.
DAY_FACTOR = 10
DAY_WINDOW = 28
DAY_SHOW = 5                        # examples printed per coin and kind

ADJUSTMENTS = [("no market control", 0.0), ("estimated", "estimated"), ("one-for-one", 1.0)]
MAIN_ADJUSTMENT = "estimated"
BALANCED = True
BALANCE_MIN_SHARE = 0.9
MINOR_SHARE = 0.01          # coins below this share of their group's total: a missing
                            # day counts as zero instead of making the group day missing
EXCLUDE_COINS = []
ROBUSTNESS_RUNS = [("without BNB Chain", dict(chains=["Binance Smart Chain"])),
                   ("without USDe", dict(coins=["USDe"]))]

METRICS = [("volume", "Volume"), ("transfer_count", "Transfers")]
NATIVE = {"BNB", "WBNB", "ETH", "WETH", "POL", "WPOL", "MATIC", "TRON", "TRX", "WTRX"}
MICA = {"USDC", "EURC", "USDG"}
GENIUS = {"USDC", "EURC", "PYUSD", "USDP", "RLUSD", "GUSD", "USD1"}
COMPLIANT_RULE = "any"      # "any" (MiCA or GENIUS), "both", "mica", "genius"
GROUPS = ["stable", "compliant", "noncompliant", "rel"]
GROUP_LABEL = {"stable": "All stablecoins", "compliant": "Compliant",
               "noncompliant": "Non-compliant",
               "rel": "Compliant relative to non-compliant"}
REL_LABEL = GROUP_LABEL["rel"]
REL_MAIN = "not needed (cancels)"
REL_ADJUSTMENTS = [(REL_MAIN, 0.0), ("estimated", "estimated")]

PLACEBO_GAP_WEEKS = 4       # placebo bends this far from breaks, markers, confounders, ends;
                            # 8 left too few placebos (< 20) for p < 0.05 on this window
INDEX_BASE = ("2025-01-01", "2025-01-31")
ALPHA = 0.05                # FDR family = every break test of a run (all units, groups,
                            # metrics and market adjustments)

STYLE = "seaborn-v0_8-notebook"
GROUP_COLORS = {"stable": "#6250d6", "compliant": "#2a78d6",
                "noncompliant": "#eb6834", "rel": "#222222"}
ADJ_COLORS = ["#eb6834", "#2a78d6", "#1baf7a"]
EVENT_COLOR = "#555555"
CONF_COLOR = "#1baf7a"
# ----------------------------------------------------------------------------

REGULATORY_BREAKS = sorted((pd.Timestamp(d), l) for d, l in REGULATORY_BREAKS)
REGULATORY_MARKERS = [(pd.Timestamp(d), l) for d, l in REGULATORY_MARKERS]
CONFOUNDERS = [(pd.Timestamp(s), pd.Timestamp(e) if e else None, l, c, k)
               for s, e, l, c, k in CONFOUNDERS]
COLS = [m for m, _ in METRICS]
MLABEL = dict(METRICS)
COMPLIANT = {"any": MICA | GENIUS, "both": MICA & GENIUS, "mica": MICA, "genius": GENIUS}[COMPLIANT_RULE]
ALL = "All chains"
WEEK = "W-MON"
PER_MONTH = 30.44 / 7
Z = stats.norm.ppf(1 - ALPHA / 2)               # 1.96 for ALPHA = 0.05
MIN_PLACEBOS = next(n for n in range(1, 10 ** 6) if 1 / (n + 1) < ALPHA)   # fewer -> placebo p >= ALPHA always
CHAIN_SPECIFIC = {l for _, _, l, ch, _ in CONFOUNDERS if ch is not None}
DUST_REPORT, DAY_CHECKS = [], []


def ctrl_col(col):
    # Native column used as market control for metric col (None = none).
    return NATIVE_CONTROL.get(col) if isinstance(NATIVE_CONTROL, dict) else NATIVE_CONTROL


COLS_READ = COLS + sorted({ctrl_col(c) for c in COLS} - set(COLS) - {None, NATIVE_CONST})
USES_UNITS = bool(NATIVE_UNITS_FILE) and any(ctrl_col(c) == NATIVE_CONST for c in COLS)


def week_of(d):
    # Monday of the first week in which most days (>= 4 of 7) are on or after d:
    # shift by 3 days, then take the Monday of that week (pandas period W-SUN)
    return (d + pd.Timedelta(days=3)).to_period("W-SUN").start_time


def to_day(t):
    t = pd.to_datetime(t)
    return (t.dt.tz_localize(None) if t.dt.tz is not None else t).dt.normalize()


# ---------------------------------------------------------------- data ------
def clean(df, name):
    # Per-coin cleaning hook (addresses.py replaces it). Default: nothing.
    return df


def native_const_price(f, usd, name):
    # Native volume at a constant price: token units x median daily USD price.
    u = pd.read_csv(f, usecols=["time", "volume"])
    u["time"] = to_day(u["time"])
    units = pd.to_numeric(u["volume"], errors="coerce").groupby(u["time"]).sum(min_count=1)
    units = units.where(units > 0).sort_index()
    if len(units) >= 8 and units.iloc[-1] < 0.05 * units.iloc[-8:-1].median():
        units = units.iloc[:-1]                                   # partial last day
    price = pd.Series(dtype=float)
    if "volume" in usd:
        price = (usd["volume"] / units).replace([np.inf, -np.inf], np.nan).dropna()
        price = price[price > 0]
    if len(price) >= 7:
        p = float(price.median())
        print(f"  {name}: native volume in token units x {p:.4g} USD (median price)")
    else:
        p = 1.0
        print(f"  WARNING {name}: no USD volume to set a price -> raw token units")
    return (units * p).rename(NATIVE_CONST)


def remove_dust(df, f, name):
    # transfer_count x (1 - daily share of transfers below 10^DUST_BELOW_EXP USD).
    # Coverage is measured inside the dust file's own date range (from START on);
    # active days it does not cover get the share interpolated from neighbouring
    # days, so no day is dropped. Below DUST_MIN_COVER the raw counts are kept.
    d = pd.read_csv(f, usecols=["time", "bucket_exponent", "transfer_count"])
    d["time"] = to_day(d["time"])
    d[["bucket_exponent", "transfer_count"]] = d[["bucket_exponent", "transfer_count"]].apply(
        pd.to_numeric, errors="coerce")
    tot = d.groupby("time")["transfer_count"].sum()
    dust = d[d["bucket_exponent"] < DUST_BELOW_EXP].groupby("time")["transfer_count"].sum()
    share_f = (dust.reindex(tot.index, fill_value=0) / tot).where(tot > 0)
    share = share_f.reindex(df.index)
    raw = df["transfer_count"].copy()
    in_range = (df.index >= pd.Timestamp(START)) & (df.index <= share_f.index.max())
    active = (raw > 0) & in_range
    both = active & share.notna()
    cover = both.sum() / active.sum() if active.any() else 0.0
    gaps = int((active & share.isna()).sum())
    if cover >= DUST_MIN_COVER:
        filled = share.interpolate(limit_area="inside").ffill().bfill()
        df["transfer_count"] = (raw * (1 - filled)).where(raw != 0, raw)
        if gaps:
            name += f" ({gaps} uncovered day(s): share interpolated)"
    else:
        name += f" (dust file covers {cover:.0%}: RAW counts kept)"
    DUST_REPORT.append(dict(
        coin=name, dust_share=(raw[both] * share[both]).sum() / raw[both].sum() if both.any() else np.nan,
        days_covered=cover,
        file_vs_activity=tot.reindex(df.index)[both].sum() / raw[both].sum() if both.any() else np.nan))
    return df


def print_dust_report():
    if not DUST_REPORT:
        return
    r = pd.DataFrame(DUST_REPORT)
    print(f"\nDust (< ${10.0 ** DUST_BELOW_EXP:g}) taken out of transfer counts:")
    print(r.to_string(index=False, formatters={"dust_share": "{:.1%}".format,
                                               "days_covered": "{:.0%}".format,
                                               "file_vs_activity": "{:.2f}".format}))
    print("  file_vs_activity far from 1.00 = the dust file counts something else than activity_usd.csv")
    bad = r[(r["days_covered"] < DUST_MIN_COVER) | ((r["file_vs_activity"] - 1).abs() > 0.1)]
    if len(bad):
        print("  CHECK: " + ", ".join(bad["coin"]))
    DUST_REPORT.clear()


def check_days(data):
    # Log zero, missing, unusually high or low days per coin and column.
    # Only the active span of each coin (first to last non-zero day) is checked.
    cols = [c for c in COLS_READ + [NATIVE_CONST] if c in data]
    for (chain, coin), d in data.groupby(["chain", "coin"]):
        lines = []
        for col in cols:
            s = d.set_index("time")[col]
            on = s[s > 0]
            if on.empty:
                continue
            s = s.loc[on.index[0]:on.index[-1]].asfreq("D")
            med = s.rolling(DAY_WINDOW, center=True, min_periods=7).median()
            flags = {"zero": s == 0, "missing": s.isna(),
                     "high": s > DAY_FACTOR * med, "low": (s > 0) & (s < med / DAY_FACTOR)}
            for kind, m in flags.items():
                days = s.index[m.to_numpy()]
                for t in days:
                    DAY_CHECKS.append(dict(chain=chain, coin=coin, metric=col, date=t.date(),
                                           kind=kind, value=s[t], median=med[t]))
                if len(days):
                    ex = ", ".join(f"{t:%Y-%m-%d}" + ("" if kind in ("zero", "missing") else
                                                     f" ({s[t]:.3g} vs {med[t]:.3g})")
                                   for t in days[:DAY_SHOW])
                    lines.append(f"    {col} {kind}: {len(days)} day(s): {ex}"
                                 + (" ..." if len(days) > DAY_SHOW else ""))
        if lines:
            print(f"  {chain}/{coin}:\n" + "\n".join(lines))


def load(root):
    frames = []
    dust_on = DUST_BELOW_EXP is not None and "transfer_count" in COLS_READ
    for chain_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for coin_dir in sorted(p for p in chain_dir.iterdir() if p.is_dir()):
            name = f"{chain_dir.name}/{coin_dir.name}"
            f, fu = coin_dir / FILENAME, coin_dir / NATIVE_UNITS_FILE
            has_units = USES_UNITS and coin_dir.name.upper() in NATIVE and fu.exists()
            if (not f.exists() and not has_units) or \
                    coin_dir.name.upper() in {c.upper() for c in EXCLUDE_COINS}:
                continue
            if f.exists():
                df = pd.read_csv(f, usecols=["time", *COLS_READ])
                df["time"] = to_day(df["time"])
                df[COLS_READ] = df[COLS_READ].apply(pd.to_numeric, errors="coerce").astype(float)
                if "volume" in COLS_READ:
                    bug = df["volume"] > VOLUME_MAX
                    if bug.any():
                        print(f"  {name}: {bug.sum()} volume row(s) above {VOLUME_MAX:.0e} set missing: "
                              + ", ".join(f"{t:%Y-%m-%d}" for t in df.loc[bug, "time"][:DAY_SHOW]))
                    df.loc[bug, "volume"] = np.nan
                df = df.groupby("time")[COLS_READ].sum(min_count=1).sort_index()
            else:
                df = pd.DataFrame(columns=COLS_READ, dtype=float,
                                  index=pd.DatetimeIndex([], name="time"))
            if has_units:
                df = df.join(native_const_price(fu, df, name), how="outer")
                df.index.name = "time"
            if dust_on and f.exists():
                if (coin_dir / DUST_FILE).exists():
                    df = remove_dust(df, coin_dir / DUST_FILE, name)
                else:
                    DUST_REPORT.append(dict(coin=f"{name} (no dust file, kept)", dust_share=np.nan,
                                            days_covered=np.nan, file_vs_activity=np.nan))
            df = clean(df, name)
            last = df[COLS[-1]]
            if len(df) >= 8 and last.iloc[-1] < 0.05 * last.iloc[-8:-1].median():
                df = df.iloc[:-1]                                  # partial last day
            frames.append(df.reset_index().assign(chain=chain_dir.name, coin=coin_dir.name))
    if not frames:
        sys.exit(f"No {FILENAME} files under {root}")
    data = pd.concat(frames, ignore_index=True)
    print_dust_report()
    # window = days the stablecoin files cover (native files may reach further)
    stable = ~data["coin"].str.upper().isin(NATIVE)
    lo, hi = data.loc[stable, "time"].min(), data.loc[stable, "time"].max()
    data = data[(data["time"] >= max(lo, pd.Timestamp(START))) &
                (data["time"] <= (min(hi, pd.Timestamp(END)) if END else hi))]
    up = data["coin"].str.upper()
    data["group"] = np.where(up.isin(NATIVE), "native",
                             np.where(up.isin(COMPLIANT), "compliant", "noncompliant"))
    if BALANCED:
        data = balance(data)
    print("\nCoins used per chain:")
    for chain, d in data.groupby("chain"):
        g = d.groupby("group")["coin"].unique()
        print(f"  {chain}: " + " | ".join(f"{k}: {', '.join(sorted(v))}" for k, v in g.items()))
    print(f"\nDay checks (zero / missing / more than {DAY_FACTOR}x above or below the "
          f"{DAY_WINDOW}-day median):")
    check_days(data)
    return data


def balance(data):
    # Keep coins with activity in >= BALANCE_MIN_SHARE of all weeks (natives always).
    weeks = data["time"].dt.to_period("W").nunique()
    act = data[data[COLS[-1]] > 0]
    share = act.groupby(["chain", "coin"])["time"].apply(lambda t: t.dt.to_period("W").nunique() / weeks)
    natives = set(map(tuple, data.loc[data["group"] == "native", ["chain", "coin"]].to_numpy()))
    is_native = share.index.isin(list(natives))
    low = (share < BALANCE_MIN_SHARE).to_numpy()
    for key in share.index[is_native & low]:
        print(f"  note: native {key[0]}/{key[1]} only has data on {share[key]:.0%} of weeks - "
              f"kept as market control")
    dropped = share[~is_native & low]
    if len(dropped):
        print("Balanced panel - left out (not active through the window):")
        for (c, coin), s in dropped.items():
            first = act[(act.chain == c) & (act.coin == coin)]["time"].min()
            print(f"  {c}/{coin}: active {s:.0%} of weeks, first {first:%Y-%m-%d}")
    keep = share.index[~low | is_native]
    idx = pd.MultiIndex.from_frame(data[["chain", "coin"]])
    return data[idx.isin(keep) | (data["group"] == "native")]


def build_series(data, report=True):
    # {unit: {group: weekly mean of daily totals}}, stable = compliant + non.
    # A stablecoin's missing day (no row) means no transfers that day, so it counts
    # as zero (also before launch); a value the day checks set missing is left out
    # of that week's mean. Natives always have activity, so a missing native day is
    # a data gap: their weekly mean is over the days they report (>= 4 per week).
    # No day is dropped. The All-chains market control only sums natives with data
    # through the window.
    d = pd.concat([data, data[data["group"] != "native"].assign(group="stable")], ignore_index=True)
    cols = COLS_READ + ([NATIVE_CONST] if NATIVE_CONST in d.columns else [])
    nweeks = data["time"].dt.to_period("W").nunique()
    cover = (data[data["group"] == "native"].groupby(["chain", "coin"])["time"]
             .agg(lambda t: t.dt.to_period("W").nunique() / nweeks))
    partial = list(cover.index[cover < BALANCE_MIN_SHARE])
    if report and partial:
        print("\nAll-chains market control leaves out natives without data through the window: "
              + ", ".join(f"{c}/{k} ({cover[(c, k)]:.0%} of weeks)" for c, k in partial)
              + "\n  (their own chain's market-adjusted fits only use the weeks they cover)")
    lo, hi = data["time"].min(), data["time"].max()
    days = pd.date_range(lo, hi, freq="D")
    keys = ["group", "chain", "coin"]
    if report:
        last = data[data["group"] != "native"].groupby(["chain", "coin"])["time"].max()
        early = last[last < hi - pd.Timedelta(days=7)]
        if len(early):
            print("\nCHECK: stablecoin files ending > 7 days before the window (later days count as zero): "
                  + ", ".join(f"{c}/{k} (last {t:%Y-%m-%d})" for (c, k), t in early.items()))
    out = {unit: {} for unit in [ALL] + sorted(data["chain"].unique())}
    in_all = lambda key: not (key[0] == "native" and (key[1], key[2]) in partial)
    for col in cols:
        grp = d.groupby(["time"] + keys)[col]
        wide = grp.sum(min_count=1).unstack(keys).reindex(days)
        present = grp.size().unstack(keys).reindex(index=days, columns=wide.columns).notna()
        st = [k for k in wide.columns if k[0] != "native"]
        # no row = no transfers -> 0; a row whose value the day checks set missing stays missing
        wide[st] = wide[st].where(present[st], 0.0)
        r = wide.resample(WEEK, label="left", closed="left")
        wk, n = r.mean(), r.count()
        wk = wk.where(n >= 4)                              # partial edge weeks; natives' gap weeks
        for unit in out:
            for g in d["group"].unique():
                sel = [k for k in wk.columns if k[0] == g and (k[1] == unit if unit != ALL else in_all(k))]
                if not sel:
                    continue
                v = wk[sel].sum(axis=1, min_count=len(sel))
                out[unit].setdefault(g, {})[col] = v
    for unit in out:
        for g in list(out[unit]):
            out[unit][g] = pd.DataFrame(out[unit][g]).dropna(how="all")
    return out


def logw(s, col):
    return np.log1p(s[col].astype(float).clip(lower=0))


def collinear_with(s, kind):
    # Regulatory break a confounder step can't be separated from, or None.
    if not REGULATORY_LEVEL_SHIFT or kind not in ("step", "coin"):
        return None
    return next((l for d, l in REGULATORY_BREAKS if abs((s - d).days) < 7 * COLLINEAR_WEEKS), None)


def confounders_for(unit):
    return [(s, e, l, kind) for s, e, l, chains, kind in CONFOUNDERS
            if (chains is None or unit in chains) and collinear_with(s, kind) is None]


# --------------------------------------------------------------- stats ------
def ols_hac(y, X):
    # statsmodels OLS twice: with Newey-West SEs and plain. The lag rule
    # floor(4 (T/100)^(2/9)) is Newey & West (1994), also statsmodels' cov_hac default.
    model = sm.OLS(y, X)
    lags = int(4 * (len(y) / 100) ** (2 / 9))
    return model.fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}), model.fit()


def test(res, hyp):
    # Estimate, SE and two-sided p of a linear hypothesis on named coefficients,
    # e.g. "trend + kink0 = 0" (statsmodels t_test; normal p for HAC).
    # With HAC_FLOOR_AT_OLS the SE is never below the plain OLS SE.
    hac, ols = (r.t_test(hyp) for r in res)
    est, se, p = (float(np.squeeze(v)) for v in (hac.effect, hac.sd, hac.pvalue))
    se_ols = float(np.squeeze(ols.sd))
    if HAC_FLOOR_AT_OLS and se_ols > se:
        se, p = se_ols, float(2 * stats.norm.sf(abs(est / se_ols)))
    return est, se, p


def bh_q(p):
    # Benjamini-Hochberg q-values (scipy); NaNs stay NaN
    p = pd.Series(p, dtype=float)
    q = pd.Series(np.nan, index=p.index)
    if p.notna().any():
        q[p.notna()] = stats.false_discovery_control(p.dropna(), method="bh")
    return q


def around_ok(t, b):
    # at least MIN_WEEKS_AROUND_BREAK weeks before the break week b and from b on
    return t[0] + MIN_WEEKS_AROUND_BREAK <= b <= t[-1] - MIN_WEEKS_AROUND_BREAK + 1


def pm(b):
    # log slope per week -> % growth per month
    return math.expm1(b * PER_MONTH)


def fit(y, ctrl, unit, beta=None, kinds=None, curved=False):
    # Segmented regression on weekly log activity with named columns:
    # const, trend, kink<k> and level<k> per break, curve, native, conf<j>.
    # beta: 0 = no market control, "estimated" = fitted elasticity, number = fixed.
    if ctrl is None or beta in (None, 0, 0.0):
        ctrl = None
    elif beta != "estimated":
        both = pd.concat([y, ctrl], axis=1, sort=True).dropna()
        y = both.iloc[:, 0] - float(beta) * (both.iloc[:, 1] - both.iloc[:, 1].mean())
        ctrl = None
    df = pd.concat([y.rename("y")] + ([ctrl.rename("ctrl")] if ctrl is not None else []), axis=1, sort=True).dropna()
    if len(df) < 30:
        return None
    idx = df.index
    t = ((idx - idx[0]).days / 7).to_numpy(float)
    week = lambda d: (week_of(d) - idx[0]).days / 7
    breaks = [(d, l) for d, l in REGULATORY_BREAKS if around_ok(t, week(d))]
    X = pd.DataFrame({"const": 1.0, "trend": t}, index=idx)
    for k, (d, l) in enumerate(breaks):
        X[f"kink{k}"] = np.clip(t - week(d), 0, None)
    for k, (d, l) in enumerate(breaks if REGULATORY_LEVEL_SHIFT else []):
        X[f"level{k}"] = (idx >= week_of(d)).astype(float)
    if curved:
        X["curve"] = ((t - t.mean()) / max(t.std(), 1)) ** 2
    trend_cols = list(X.columns)
    if ctrl is not None:
        X["native"] = df["ctrl"] - df["ctrl"].mean()
    conf = [(s, e, l, k) for s, e, l, k in confounders_for(unit) if kinds is None or k in kinds]
    label = {}
    for j, (s, e, l, kind) in enumerate(conf):
        D = (idx >= week_of(s)) & ((idx < week_of(e + pd.Timedelta(days=1))) if kind == "window" else True)
        if 4 <= D.sum() <= len(D) - 4:                 # >= 4 weeks on each side
            X[f"conf{j}"] = np.asarray(D, float)
            label[f"conf{j}"] = (l, kind)
    res = ols_hac(df["y"], X)
    coef = res[0].params
    removed = [c for c in X if c not in trend_cols]
    return dict(
        periods=[test(res, " + ".join(["trend"] + [f"kink{i}" for i in range(j)]) + " = 0")
                 for j in range(len(breaks) + 1)],
        changes=[(d, l, *test(res, f"kink{k} = 0")) for k, (d, l) in enumerate(breaks)],
        levels=[test(res, f"level{k} = 0") if REGULATORY_LEVEL_SHIFT else (np.nan,) * 3
                for k in range(len(breaks))],
        breaks=breaks,
        coefs={("native" if c == "native" else "conf:" + label[c][0]): test(res, f"{c} = 0") for c in removed},
        parts={label[c][0]: (label[c][1], X[c] * coef[c]) for c in label},
        adjusted=df["y"] - X[removed] @ coef[removed],
        trend_fit=X[trend_cols] @ coef[trend_cols],
        raw=df["y"], X=X, y=df["y"], t=t, idx=idx,
        marks=[d for d, _ in breaks] + [d for d, _ in REGULATORY_MARKERS] + [s for s, *_ in conf])


def placebo_t(r, shape="kink", gap_weeks=None):
    # t-statistics of ONE extra bend (or step) at every ordinary week, added to
    # the full model. Weeks closer than gap_weeks (default PLACEBO_GAP_WEEKS) to
    # a break, marker, confounder or the data's ends are skipped.
    X, y, t, idx = r["X"], r["y"], r["t"], r["idx"]
    gap = pd.Timedelta(weeks=gap_weeks or PLACEBO_GAP_WEEKS)
    out = []
    for k, d in enumerate(idx):
        if d - idx[0] < gap or idx[-1] - d < gap or any(abs(d - m) < gap for m in r["marks"]):
            continue
        extra = np.clip(t - t[k], 0, None) if shape == "kink" else (t >= t[k]).astype(float)
        est, se, _ = test(ols_hac(y, X.assign(placebo=extra)), "placebo = 0")
        out.append(est / se if se > 0 else np.nan)
    return np.array([v for v in out if np.isfinite(v)])


def placebo_p(actual, plac):
    # Share of placebos at least as extreme, (1 + k) / (1 + N).
    if not len(plac) or not np.isfinite(actual):
        return np.nan
    return (1 + np.sum(np.abs(plac) >= abs(actual))) / (1 + len(plac))


def placebo_ok(p, n):
    # True / False, or NaN when N is too small for p to ever reach ALPHA.
    return np.where(n >= MIN_PLACEBOS, p < ALPHA, np.nan)


# ------------------------------------------------------------- analysis -----
def group_series(groups, g, col):
    if g == "rel":
        if "compliant" not in groups or "noncompliant" not in groups:
            return None
        return (logw(groups["compliant"], col) - logw(groups["noncompliant"], col)).dropna()
    return logw(groups[g], col) if g in groups else None


def cleaned_total(series, g, col, parts_store, adj_name, kinds=None):
    # log of the sum over chains of each chain's activity, with that chain's
    # own confounders removed.
    total = []
    for c, groups in series.items():
        if c == ALL or g not in groups:
            continue
        y = logw(groups[g], col)
        rem = pd.Series(0.0, index=y.index)
        for l, (kind, part) in parts_store.get((c, g, col, adj_name), {}).items():
            if l in CHAIN_SPECIFIC and (kinds is None or kind in kinds):
                rem = rem.add(part, fill_value=0).reindex(y.index).fillna(0)
        total.append(np.expm1(y - rem))
    if not total:
        return None
    return np.log1p(pd.concat(total, axis=1, sort=True).sum(axis=1, min_count=len(total)).clip(lower=0))


def unit_series(series, unit, g, col, parts_store, adj_name):
    # (series to fit, raw series for the charts)
    raw = group_series(series[unit], g, col)
    if unit != ALL or not CLEAN_ALL_BY_CHAIN or raw is None:
        return raw, raw
    if g == "rel":
        no_ctrl = next(a for a, b in ADJUSTMENTS if b in (0, 0.0))
        comp = cleaned_total(series, "compliant", col, parts_store, no_ctrl, REL_CONFOUNDER_KINDS)
        non = cleaned_total(series, "noncompliant", col, parts_store, no_ctrl, REL_CONFOUNDER_KINDS)
        return ((comp - non).dropna() if comp is not None and non is not None else None), raw
    return cleaned_total(series, g, col, parts_store, adj_name), raw


def main_rows(df):
    # rows of the main market adjustment (rel: none needed)
    rel = df["group"] == REL_LABEL
    return df[(~rel & (df["market_adjustment"] == MAIN_ADJUSTMENT)) |
              (rel & (df["market_adjustment"] == REL_MAIN))]


def analyse(series, groups_to_fit=None):
    period_names = (["before " + REGULATORY_BREAKS[0][1]] +
                    [f"{a[1]} -> {b[1]}" for a, b in zip(REGULATORY_BREAKS, REGULATORY_BREAKS[1:])] +
                    ["after " + REGULATORY_BREAKS[-1][1]])
    growth, changes, coefs, fits, parts_store = [], [], [], {}, {}
    for unit in [u for u in series if u != ALL] + ([ALL] if ALL in series else []):
        groups = series[unit]
        native = groups.get("native")
        ctrl_all = {}
        for col in COLS:
            c = ctrl_col(col)
            ok = c and native is not None and c in native and native[c].notna().any()
            ctrl_all[col] = logw(native, c).dropna() if ok else None
            if c and not ok and groups_to_fit is None:
                print(f"  WARNING {unit}: no native '{c}' -> {MLABEL[col]} fits here have NO market control")
        for g in (groups_to_fit or GROUPS):
            kinds = REL_CONFOUNDER_KINDS if g == "rel" else None
            for col in COLS:
                for adj_name, beta in (REL_ADJUSTMENTS if g == "rel" else ADJUSTMENTS):
                    y, raw = unit_series(series, unit, g, col, parts_store, adj_name)
                    if y is None:
                        continue
                    r = fit(y, ctrl_all[col], unit, beta, kinds=kinds)
                    if r is None or len(r["breaks"]) != len(REGULATORY_BREAKS):
                        if groups_to_fit is None:
                            why = ("fewer than 30 weeks with data" if r is None else
                                   f"weeks {r['idx'][0]:%Y-%m-%d} to {r['idx'][-1]:%Y-%m-%d} leave less than "
                                   f"6 weeks around a break")
                            print(f"  skipped: {unit} / {GROUP_LABEL[g]} / {MLABEL[col]} / {adj_name}: {why}")
                        continue
                    parts_store[(unit, g, col, adj_name)] = r["parts"]
                    r["raw"] = raw.reindex(r["raw"].index)
                    if adj_name == (REL_MAIN if g == "rel" else MAIN_ADJUSTMENT):
                        fits[(unit, g, col)] = r
                    key = dict(unit=unit, group=GROUP_LABEL[g], metric=MLABEL[col],
                               market_adjustment=adj_name)
                    row = dict(key)
                    for nm, (b, se, _) in zip(period_names, r["periods"]):
                        row.update({f"{nm} %/mo": pm(b), f"{nm} lo": pm(b - Z * se),
                                    f"{nm} hi": pm(b + Z * se)})
                    growth.append(row)
                    plac = placebo_t(r, "kink")
                    plac_lv = placebo_t(r, "step") if REGULATORY_LEVEL_SHIFT else np.array([])
                    rc = fit(y, ctrl_all[col], unit, beta, curved=True, kinds=kinds) if CURVATURE_CHECK else None
                    for k, (d, l, b, se, p) in enumerate(r["changes"]):
                        lb, lse, lp = r["levels"][k]
                        lt = lb / lse if np.isfinite(lb) and lse > 0 else np.nan
                        row = dict(key, **{"break": l}, date=d.date(),
                                   change_pct_month=pm(b), change_log_week=b, se=se,
                                   p_hac=p,
                                   p_placebo=placebo_p(b / se, plac), n_placebo=len(plac),
                                   level_change_pct=math.expm1(lb) if np.isfinite(lb) else np.nan,
                                   level_log=lb, level_se=lse, p_level=lp,
                                   p_level_placebo=placebo_p(lt, plac_lv), n_level_placebo=len(plac_lv))
                        if rc is not None and len(rc["changes"]) == len(r["changes"]):
                            cb, _, cp = rc["changes"][k][2:]
                            row.update(curved_change_pct_month=pm(cb), p_curved=cp)
                        changes.append(row)
                    for nm, (b, se, p) in r["coefs"].items():
                        coefs.append(dict(key, term=nm.replace("conf:", ""), coef=b, se=se,
                                          effect=(f"elasticity {b:.2f}" if nm == "native"
                                                  else f"{math.expm1(b):+.1%} level"),
                                          p=p))
    growth, changes, coefs = (pd.DataFrame(x) for x in (growth, changes, coefs))
    summary = pd.DataFrame()
    if len(changes):
        changes["q_hac"] = bh_q(changes["p_hac"])
        changes["significant"] = changes["q_hac"] < ALPHA
        changes["placebo_ok"] = placebo_ok(changes["p_placebo"], changes["n_placebo"])
        changes["q_level"] = bh_q(changes["p_level"])
        changes["level_placebo_ok"] = placebo_ok(changes["p_level_placebo"], changes["n_level_placebo"])
        if "p_curved" in changes:
            changes["curve_ok"] = ((changes["p_curved"] < ALPHA) &
                                   (np.sign(changes["curved_change_pct_month"]) ==
                                    np.sign(changes["change_pct_month"])))
        few = changes["n_placebo"] < MIN_PLACEBOS
        if few.any() and groups_to_fit is None:
            print(f"\nWARNING: {few.sum()} of {len(changes)} break tests have fewer than {MIN_PLACEBOS} "
                  f"placebo weeks (min {changes['n_placebo'].min()}), so their placebo p can never "
                  f"reach {ALPHA} -> reported as 'placebo underpowered'. Lower PLACEBO_GAP_WEEKS "
                  f"(now {PLACEBO_GAP_WEEKS}) for more placebos.")
        summary = robustness_summary(changes)
    return growth, changes, coefs, fits, period_names, summary


def placebo_word(ok):
    # '' if every placebo check passes, else a short note.
    ok = pd.Series(ok, dtype=object)
    if ok.isna().any():
        return " (placebo underpowered)"
    return "" if ok.astype(bool).all() else " (placebo not confirming)"


def robustness_summary(ch):
    # One row per unit x group x metric x break: does the conclusion hold
    # under every market adjustment?
    rows = []
    keys = ["unit", "group", "metric", "break"]
    for k, d in ch.groupby(keys, sort=False):
        # rel: significance/placebo from the main fit (market cancels); the
        # market-controlled refit only has to point the same way
        m = d[d["market_adjustment"] == REL_MAIN] if k[1] == REL_LABEL else d
        m = m if len(m) else d
        all_sig = bool(m["significant"].all())
        same = bool((np.sign(d["change_log_week"]) == np.sign(m["change_log_week"].iloc[0])).all())
        rng = d["change_pct_month"]
        row = dict(zip(keys, k), adjustments=len(d),
                   change_range_pct_month=f"{rng.min():+.1%} .. {rng.max():+.1%}" if len(d) > 1
                   else f"{rng.iloc[0]:+.1%}")
        if all_sig and same:
            note = placebo_word(m["placebo_ok"])
            word = "faster" if m["change_log_week"].iloc[0] > 0 else "slower"
            row["verdict"] = ("ROBUST: " if not note else "") + f"grew {word} after {k[3]}" + note
        elif same and d["significant"].any():
            row["verdict"] = "same direction, not significant under every adjustment"
        else:
            row["verdict"] = "depends on market adjustment -> no conclusion" if not same else "no clear change"
        if "curve_ok" in d:
            row["smooth_curve_check"] = ("" if not (all_sig and same) else "survives"
                                         if bool(m["curve_ok"].all()) else
                                         "not distinguishable from a smooth curve")
        if REGULATORY_LEVEL_SHIFT:
            lv = d["level_change_pct"]
            row["level_jump"] = f"{lv.min():+.0%} .. {lv.max():+.0%}" if len(d) > 1 else f"{lv.iloc[0]:+.0%}"
            lsame = bool((np.sign(d["level_log"]) == np.sign(m["level_log"].iloc[0])).all())
            if bool((m["q_level"] < ALPHA).all()) and lsame:
                note = placebo_word(m["level_placebo_ok"])
                word = "jump up" if m["level_log"].iloc[0] > 0 else "drop"
                row["level_verdict"] = ("ROBUST: " if not note else "") + word + note
            else:
                row["level_verdict"] = "depends on adjustment" if not lsame else "no clear jump"
        rows.append(row)
    return pd.DataFrame(rows)


# -------------------------------------------------------------- figures -----
def units_of(series):
    return [ALL] + [u for u in series if u != ALL]


def decorate(ax, unit, label):
    for marks, ls, lw, fs in ((REGULATORY_BREAKS, "--", 1.1, 6.5), (REGULATORY_MARKERS, ":", 0.8, 6)):
        for d, l in marks:
            ax.axvline(d, color=EVENT_COLOR, ls=ls, lw=lw, zorder=3)
            if label:
                ax.text(d, 0.97, l + " ", rotation=90, va="top", ha="right",
                        transform=ax.get_xaxis_transform(), fontsize=fs,
                        bbox=dict(fc="white", ec="none", alpha=0.6, pad=0.3))
    for s, e, l, kind in confounders_for(unit):
        if kind == "window":
            ax.axvspan(s, e, color=CONF_COLOR, alpha=0.12, zorder=0)
        else:
            ax.axvline(s, color=CONF_COLOR, ls="-.", lw=1, zorder=2)
        ax.text(s, 0.03, " " + l, rotation=90, va="bottom", ha="left",
                transform=ax.get_xaxis_transform(), fontsize=5.8, color=CONF_COLOR)


def month_axis(axes, interval=2):
    loc = mdates.MonthLocator(interval=interval)
    for ax in axes:
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def finish(fig, text, handles):
    fig.suptitle(text, fontsize=11, fontweight="bold", y=1 - 0.12 / fig.get_figheight())
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.55 / fig.get_figheight()])
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 1 - 0.38 / fig.get_figheight()))


def row_labels(df):
    return [(u, g) for u in [ALL] + sorted(set(df["unit"]) - {ALL})
            for g in [GROUP_LABEL[x] for x in GROUPS]
            if ((df["unit"] == u) & (df["group"] == g)).any()]


def chain_separators(ax, rows):
    for b in range(1, len(rows)):
        if rows[b][0] != rows[b - 1][0]:
            ax.axhline(len(rows) - b - 0.5, color="#dddddd", lw=0.8)


def fig_adjusted(series, fits):
    # Index (INDEX_BASE = 100): adjusted (solid) vs raw (faint) per group.
    units = units_of(series)
    fig, axes = plt.subplots(len(units), len(COLS), sharex=True, squeeze=False,
                             figsize=(5.4 * len(COLS), 0.9 + 1.9 * len(units)))
    b0, b1 = pd.Timestamp(INDEX_BASE[0]), pd.Timestamp(INDEX_BASE[1])
    for i, u in enumerate(units):
        for j, col in enumerate(COLS):
            ax = axes[i][j]
            for g in [x for x in GROUPS if x != "rel"]:
                r = fits.get((u, g, col))
                if r is None:
                    continue
                for s, alpha, lw in ((r["raw"], 0.3, 0.9), (r["adjusted"], 1, 1.4)):
                    base = s[(s.index >= b0) & (s.index <= b1)].mean()
                    base = base if np.isfinite(base) else s.iloc[:4].mean()
                    ax.plot(s.index, 100 * np.exp(s - base), color=GROUP_COLORS[g],
                            alpha=alpha, lw=lw, ls=":" if g == "stable" else "-")
            ax.axhline(100, color="#999999", lw=0.8)
            decorate(ax, u, label=(i == 0))
            ax.tick_params(labelsize=7.5)
            if i == 0:
                ax.set_title(MLABEL[col], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{u}\nindex", fontsize=9)
    month_axis(axes[-1])
    h = [Line2D([], [], color=GROUP_COLORS[g], lw=1.6, ls=":" if g == "stable" else "-",
                label=GROUP_LABEL[g]) for g in GROUPS if g != "rel"]
    h += [Line2D([], [], color="#888888", lw=1.4, label="adjusted"),
          Line2D([], [], color="#888888", lw=0.9, alpha=0.35, label="raw"),
          Patch(color=CONF_COLOR, alpha=0.25, label="confounder (removed)")]
    finish(fig, f"Stablecoin activity with confounders removed ({b0:%b %Y} = 100, weekly; "
                f"market adjustment: {MAIN_ADJUSTMENT})", h)
    return fig


def fig_share(series, fits):
    # Compliant share of stablecoin activity, adjusted.
    units = [u for u in units_of(series) if (u, "rel", COLS[0]) in fits]
    fig, axes = plt.subplots(len(COLS), 1, sharex=True, squeeze=False, figsize=(10, 0.9 + 2.3 * len(COLS)))
    slots = ["#222222", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    for i, col in enumerate(COLS):
        ax = axes[i][0]
        for k, u in enumerate(units):
            r = fits.get((u, "rel", col))
            if r is not None:
                ax.plot(100 / (1 + np.exp(-r["adjusted"])), color=slots[k % len(slots)],
                        lw=1.5 if u == ALL else 1, label=u)         # share from log(comp/non)
        decorate(ax, ALL, label=(i == 0))
        ax.set_ylim(0, 100)
        ax.set_ylabel(f"{MLABEL[col]}\ncompliant share (%)", fontsize=9)
        ax.tick_params(labelsize=8)
    month_axis([axes[-1][0]], 1)
    fig.suptitle("Compliant share of stablecoin activity (confounders removed, weekly)",
                 fontsize=11, fontweight="bold", y=1 - 0.12 / fig.get_figheight())
    fig.tight_layout(rect=[0, 0, 0.84, 1 - 0.3 / fig.get_figheight()])
    axes[0][0].legend(loc="center left", bbox_to_anchor=(1.01, 0), fontsize=8.5, frameon=False)
    return fig


def fig_periods(growth, period_names):
    # Growth per month in each regulatory period, with CI (main adjustment).
    growth = main_rows(growth)
    rows = row_labels(growth)
    fig, axes = plt.subplots(1, len(COLS), sharey=True, squeeze=False,
                             figsize=(4.6 * len(COLS) + 3, 1.4 + 0.34 * len(rows)))
    ypos = {r: len(rows) - 1 - k for k, r in enumerate(rows)}
    pcol = (["#bbbbbb", "#888888", "#2a78d6", "#e34948"][-len(period_names):]
            if len(period_names) <= 4 else plt.cm.viridis(np.linspace(0, 1, len(period_names))))
    for j, col in enumerate(COLS):
        ax = axes[0][j]
        ax.axvline(0, color="#999999", lw=0.8)
        for _, r in growth[growth["metric"] == MLABEL[col]].iterrows():
            for k, n in enumerate(period_names):
                y = ypos[(r["unit"], r["group"])] + (k - (len(period_names) - 1) / 2) * 0.2
                ax.plot([r[f"{n} lo"], r[f"{n} hi"]], [y, y], color=pcol[k], lw=1)
                ax.plot(r[f"{n} %/mo"], y, "o", ms=4, color=pcol[k])
        chain_separators(ax, rows)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0%}"))
        ax.set_title(MLABEL[col], fontsize=10)
        ax.set_xlabel("adjusted growth per month", fontsize=8.5)
        ax.tick_params(labelsize=8)
    axes[0][0].set_yticks([ypos[r] for r in rows])
    axes[0][0].set_yticklabels([f"{u} · {g}" for u, g in rows], fontsize=8)
    h = [Line2D([], [], color=pcol[k], marker="o", lw=1, label=n) for k, n in enumerate(period_names)]
    finish(fig, f"Adjusted growth per month in each regulatory period ({1 - ALPHA:.0%} CI; "
                f"market adjustment: {MAIN_ADJUSTMENT}; relative series: none needed)", h)
    return fig


def fig_breaks(changes):
    # Change in growth at each break, under every market adjustment.
    rows = row_labels(changes)
    brks = [l for _, l in REGULATORY_BREAKS]
    adjs = [a for a, _ in ADJUSTMENTS] + [REL_MAIN]
    acol = dict(zip(adjs, ADJ_COLORS + ["#222222"]))
    fig, axes = plt.subplots(len(COLS), len(brks), sharey=True, squeeze=False,
                             figsize=(3.9 * len(brks) + 3.4, 1.0 + 0.3 * len(rows) * len(COLS)))
    ypos = {r: len(rows) - 1 - k for k, r in enumerate(rows)}
    for i, col in enumerate(COLS):
        for j, br in enumerate(brks):
            ax = axes[i][j]
            ax.axvline(0, color="#999999", lw=0.8)
            d = changes[(changes["metric"] == MLABEL[col]) & (changes["break"] == br)]
            for _, r in d.iterrows():
                y = ypos[(r["unit"], r["group"])] + (adjs.index(r["market_adjustment"]) - 1.5) * 0.18
                c = acol[r["market_adjustment"]]
                ax.plot([pm(r["change_log_week"] - Z * r["se"]), pm(r["change_log_week"] + Z * r["se"])],
                        [y, y], color=c, lw=0.9)
                ax.plot(r["change_pct_month"], y, "o", ms=4.5, mec=c, mew=1.1,
                        mfc=c if r["significant"] else "white", zorder=3)
            chain_separators(ax, rows)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0%}"))
            ax.tick_params(labelsize=7.5)
            if i == 0:
                ax.set_title(br, fontsize=10)
            if i == len(COLS) - 1:
                ax.set_xlabel("change in growth per month (after vs before)", fontsize=8.5)
        axes[i][0].set_yticks([ypos[r] for r in rows])
        axes[i][0].set_yticklabels([f"{u} · {g}" for u, g in rows], fontsize=7.5)
        axes[i][0].set_ylabel(MLABEL[col], fontsize=10)
    h = [Line2D([], [], color=acol[a], marker="o", lw=0.9, label=a) for a in adjs]
    h.append(Line2D([], [], color="#555555", marker="o", mfc="white", lw=0, label=f"filled = FDR q < {ALPHA}"))
    finish(fig, f"Did growth change at each regulatory break? Under every market adjustment "
                f"({1 - ALPHA:.0%} CI)", h)
    return fig


# ----------------------------------------------------------------- main -----
def main():
    plt.style.use(STYLE if STYLE in plt.style.available else "default")
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Reading {ROOT} ...")
    data = load(ROOT)
    if DAY_CHECKS:
        pd.DataFrame(DAY_CHECKS).to_csv(OUT / "day_checks.csv", index=False)
        print(f"  all {len(DAY_CHECKS)} flagged days in {OUT}/day_checks.csv")
    series = build_series(data)
    print(f"\nWindow: {data['time'].min():%Y-%m-%d} to {data['time'].max():%Y-%m-%d}"
          f" | market control: native {NATIVE_CONTROL or 'none'}")
    for s, e, l, chains, kind in CONFOUNDERS:
        b = collinear_with(s, kind)
        if b:
            print(f"Note: '{l}' ({s:%Y-%m-%d}) is within {COLLINEAR_WEEKS} weeks of '{b}' and can't be "
                  f"separated from it -> left out; the level change at '{b}' on "
                  f"{', '.join(chains or ['all chains'])} includes it.")
    growth, changes, coefs, fits, period_names, summary = analyse(series)
    for name, df in (("growth_by_period", growth), ("break_tests", changes),
                     ("confounder_coefficients", coefs), ("summary", summary)):
        df.to_csv(OUT / f"results_{name}.csv", index=False)
    if fits:
        pd.concat(pd.DataFrame({"unit": u, "group": GROUP_LABEL[g], "metric": MLABEL[col],
                                "week": r["adjusted"].index, "raw_log": r["raw"].to_numpy(),
                                "adjusted_log": r["adjusted"].to_numpy(),
                                "trend_fit_log": r["trend_fit"].to_numpy()})
                  for (u, g, col), r in fits.items()).to_csv(OUT / "results_series.csv", index=False)

    pd.set_option("display.width", 230)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_colwidth", 110)
    if len(growth):
        print(f"\nADJUSTED GROWTH PER MONTH IN EACH REGULATORY PERIOD "
              f"(market adjustment: {MAIN_ADJUSTMENT}; relative series: none needed):")
        show = main_rows(growth)[["unit", "group", "metric"] + [f"{n} %/mo" for n in period_names]]
        print(show.to_string(index=False, formatters={f"{n} %/mo": "{:+.1%}".format for n in period_names}))
    if len(summary):
        print("\nSUMMARY - DID GROWTH CHANGE AT EACH REGULATORY BREAK? "
              "(robust = same answer under every market adjustment)")
        print(summary.to_string(index=False))
    if len(coefs):
        print("\nWHAT WAS REMOVED (main adjustment; All chains = total of the cleaned chains):")
        c = main_rows(coefs)[["unit", "group", "metric", "term", "effect", "p"]].copy()
        print(c.round({"p": 3}).to_string(index=False))

    figs = [("adjusted_activity", fig_adjusted(series, fits)),
            ("adjusted_compliant_share", fig_share(series, fits))]
    if len(growth):
        figs.append(("growth_by_period", fig_periods(growth, period_names)))
    if len(changes):
        figs.append(("break_tests_by_adjustment", fig_breaks(changes)))
    with PdfPages(OUT / "all_graphs.pdf") as pdf:
        for name, fig in figs:
            fig.savefig(OUT / f"{name}.pdf")
            pdf.savefig(fig)
    print(f"\nWrote {len(figs)} figures + CSVs to {OUT}/")
    robustness_runs(data, summary, changes)
    plt.show()


def robustness_runs(data, summary, changes):
    # Rerun compliant relative to non-compliant leaving out a chain or coin.
    if not ROBUSTNESS_RUNS or not len(summary):
        return
    cols = ["unit", "metric", "break", "change_range_pct_month", "verdict", "level_jump", "level_verdict"]
    cols = [c for c in cols if c in summary]
    rows = [summary[summary["group"] == REL_LABEL][cols].assign(run="all data")]
    num = [changes[changes["group"] == REL_LABEL].assign(run="all data")]
    for name, ex in ROBUSTNESS_RUNS:
        drop_chains = set(ex.get("chains", []))
        drop_coins = {c.upper() for c in ex.get("coins", [])}
        d = data[~data["chain"].isin(drop_chains) & ~data["coin"].str.upper().isin(drop_coins)]
        if d.empty:
            continue
        print(f"Robustness run: {name} ...")
        _, ch, _, _, _, summ = analyse(build_series(d, report=False),
                                       groups_to_fit=["compliant", "noncompliant", "rel"])
        if len(summ):
            # only units the exclusion changes: the total + chains that had the coin
            hit = ({ALL} | set(data.loc[data["coin"].str.upper().isin(drop_coins), "chain"])) - drop_chains
            rows.append(summ[(summ["group"] == REL_LABEL) & summ["unit"].isin(hit)][cols].assign(run=name))
            num.append(ch[(ch["group"] == REL_LABEL) & ch["unit"].isin(hit)].assign(run=name))
    out = pd.concat(rows, ignore_index=True)
    out["unit"] = pd.Categorical(out["unit"], [ALL] + sorted(set(out["unit"]) - {ALL}))
    out = out.sort_values(["unit", "metric", "break"], kind="stable")
    out.to_csv(OUT / "results_robustness.csv", index=False)
    pd.concat(num, ignore_index=True).to_csv(OUT / "results_robustness_tests.csv", index=False)
    print("\nROBUSTNESS - COMPLIANT RELATIVE TO NON-COMPLIANT, LEAVING THINGS OUT:")
    print(out[["unit", "metric", "break", "run"] + cols[3:]].to_string(index=False))
    print(f"(also in {OUT}/results_robustness.csv; FDR is applied within each run)")


if __name__ == "__main__":
    main()