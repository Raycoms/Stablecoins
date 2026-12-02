#!/usr/bin/env python3
"""
Before/after heatmap around the GENIUS signing: % change per stablecoin and metric.

Mean daily value in the WINDOW_DAYS before the event vs the WINDOW_DAYS after it;
by default the longest equal windows the data allow. Long windows include other events
(MiCA and the GENIUS introduction before, the Oct 2025 crash after).
Raw changes - no trend, market or confounder adjustment (that is what trends.py does).

A coin is summed over the chains where it has data on >= MIN_COVER of the days in both
windows, so a chain launching in between can't create growth. Ratio metrics (average
transfer size, per-address) use only chains with both numerator and denominator.
Transfers without dust (trends.py settings); addresses from address_dustless.csv.

Colour = log change, so +100% and -50% get the same intensity; labels are % changes.

Output: graphs_before_after/ heatmap_genius.pdf, before_after_genius.csv
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

import trends as T

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
OUT = Path("graphs_before_after")
EVENT = next(d for d, l in T.REGULATORY_BREAKS if "signed" in l.lower())   # 2025-07-18
EVENT_LABEL = "GENIUS signed into law"
WINDOW_DAYS = None          # days each side; None = longest equal windows the data allow
                            # (limited by the data start before the event or its end after)
MIN_COVER = 0.8             # share of window days a chain-coin needs data on (both windows)
ADDRESS_FILE = "address_dustless.csv"
NON_USD = {"EURC", "A7A5", "BRZ", "JPYC", "REUR", "EURCV", "EURS"}
COLOR_LIMIT = 4.0           # colour saturates at x4 (+300%) and x1/4 (-75%)
METRICS = [  # label, numerator, denominator (None = plain level)
    ("Volume", "volume", None),
    ("Transfers", "transfer_count", None),
    ("Active addresses", "active_addresses", None),
    ("New addresses", "first_time_participants", None),
    ("Avg transfer size", "volume", "transfer_count"),
    ("Volume per\nactive address", "volume", "active_addresses"),
    ("Transfers per\nactive address", "transfer_count", "active_addresses"),
]
# ----------------------------------------------------------------------------


def load_addresses():
    frames = []
    for chain_dir in sorted(p for p in T.ROOT.iterdir() if p.is_dir()):
        for coin_dir in sorted(p for p in chain_dir.iterdir() if p.is_dir()):
            f = coin_dir / ADDRESS_FILE
            if not f.exists():
                continue
            d = pd.read_csv(f, usecols=lambda c: c in
                            {"time", "active_addresses", "first_time_participants"})
            d["time"] = pd.to_datetime(d["time"]).dt.normalize()
            for c in ("active_addresses", "first_time_participants"):
                if c in d:
                    d[c] = pd.to_numeric(d[c], errors="coerce")
            d = d.groupby("time").sum(min_count=1).reset_index()
            d["chain"], d["coin"] = chain_dir.name, coin_dir.name
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def window_means(d, col):
    """{(chain, coin): (mean before, mean after)} for chain-coins covered in both windows."""
    b0, b1 = EVENT - pd.Timedelta(days=WINDOW_DAYS), EVENT - pd.Timedelta(days=1)
    a0, a1 = EVENT, EVENT + pd.Timedelta(days=WINDOW_DAYS - 1)
    out = {}
    if col not in d:
        return out
    for key, x in d[["chain", "coin", "time", col]].dropna().groupby(["chain", "coin"]):
        x = x[x[col] > 0]
        bef = x[(x["time"] >= b0) & (x["time"] <= b1)][col]
        aft = x[(x["time"] >= a0) & (x["time"] <= a1)][col]
        if len(bef) >= MIN_COVER * WINDOW_DAYS and len(aft) >= MIN_COVER * WINDOW_DAYS:
            out[key] = (bef.mean(), aft.mean())
    return out


def change(means, keys, num, den):
    """% change of sum(num)/sum(den) over the given chain-coins; NaN if none."""
    ks = [k for k in keys if k in means[num] and (den is None or k in means[den])]
    if not ks:
        return np.nan, []
    nb = sum(means[num][k][0] for k in ks)
    na = sum(means[num][k][1] for k in ks)
    if den is None:
        return na / nb - 1, ks
    db = sum(means[den][k][0] for k in ks)
    da = sum(means[den][k][1] for k in ks)
    return (na / da) / (nb / db) - 1, ks


def main():
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    OUT.mkdir(parents=True, exist_ok=True)
    T.BALANCED = False
    act = T.load(T.ROOT)
    act = act[act["group"] != "native"]
    adr = load_addresses()
    d = act.merge(adr, on=["chain", "coin", "time"], how="outer") if len(adr) else act
    d = d[~d["coin"].str.upper().isin(T.NATIVE)]
    global WINDOW_DAYS
    if WINDOW_DAYS is None:
        start, end = act["time"].min(), act["time"].max()
        WINDOW_DAYS = int(min((EVENT - start).days, (end - EVENT).days + 1))
        print(f"Longest equal windows: {WINDOW_DAYS} days each side "
              f"(data {start:%Y-%m-%d} .. {end:%Y-%m-%d})")
    cols = {c for _, n, dn in METRICS for c in (n, dn) if c}
    means = {c: window_means(d, c) for c in cols}

    up = lambda c: c.upper()
    coins = sorted(d["coin"].unique(), key=up)
    groups = [("Compliant", [c for c in coins if up(c) in T.COMPLIANT]),
              ("Non-compliant USD", [c for c in coins if up(c) not in T.COMPLIANT
                                     and up(c) not in NON_USD]),
              ("Non-USD, non-compliant", [c for c in coins if up(c) not in T.COMPLIANT
                                          and up(c) in NON_USD])]
    all_keys = {k for m in means.values() for k in m}
    rows, labels, styles, csv = [], [], [], []
    for gname, gcoins in groups:          # totals first
        if gname == "Non-USD, non-compliant" or not gcoins:
            continue
        keys = [k for k in all_keys if k[1] in gcoins]
        vals = [change(means, keys, n, dn)[0] for _, n, dn in METRICS]
        if not np.all(np.isnan(vals)):
            rows.append(vals)
            labels.append(f"All {gname[0].lower()}{gname[1:]}")
            styles.append("total")
    for gname, gcoins in groups:
        first = True
        for c in gcoins:
            keys = [k for k in all_keys if k[1] == c]
            res = [change(means, keys, n, dn) for _, n, dn in METRICS]
            vals = [r[0] for r in res]
            if np.all(np.isnan(vals)):
                continue
            rows.append(vals)
            labels.append(c)
            styles.append(("first " if first else "") + gname)
            first = False
            chains = sorted({k[0] for r in res for k in r[1]})
            csv.append(dict(coin=c, group=gname, chains=", ".join(chains),
                            **{l.replace("\n", " "): v for (l, _, _), v in zip(METRICS, vals)}))
    for i, lab in enumerate(labels):
        if styles[i] == "total":
            csv.insert(i, dict(coin=lab, group="total",
                               **{l.replace("\n", " "): v for (l, _, _), v in zip(METRICS, rows[i])}))
    pd.DataFrame(csv).to_csv(OUT / "before_after_genius.csv", index=False)

    # ---- heatmap
    M = np.array(rows, dtype=float)
    L = math.log(COLOR_LIMIT)
    C = np.log1p(M)
    fig, ax = plt.subplots(figsize=(11, 1.4 + 0.42 * len(rows)))
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#eeeeee")
    im = ax.imshow(np.ma.masked_invalid(C), cmap=cmap, norm=Normalize(-L, L), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            txt = "–" if np.isnan(v) else f"{v * 100:+.0f}%"
            dark = not np.isnan(v) and abs(C[i, j]) > 0.55 * L
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if dark else "#222222")
    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels([l for l, _, _ in METRICS], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    for t, st in zip(ax.get_yticklabels(), styles):
        if st == "total":
            t.set_fontweight("bold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # separators + group names
    n_tot = styles.count("total")
    if n_tot:
        ax.axhline(n_tot - 0.5, color="white", lw=4)
    for i, st in enumerate(styles):
        if st.startswith("first "):
            if i > n_tot:
                ax.axhline(i - 0.5, color="white", lw=4)
            ax.annotate(st[len("first "):], xy=(1.01, i - 0.45), xycoords=("axes fraction", "data"),
                        fontsize=7.5, fontstyle="italic", color="#555555", va="top")
    fig.tight_layout()
    fig.savefig(OUT / "heatmap_genius.pdf")
    print(f"Windows: {EVENT - pd.Timedelta(days=WINDOW_DAYS):%Y-%m-%d} .. "
          f"{EVENT - pd.Timedelta(days=1):%Y-%m-%d} vs {EVENT:%Y-%m-%d} .. "
          f"{EVENT + pd.Timedelta(days=WINDOW_DAYS - 1):%Y-%m-%d}")
    print(pd.DataFrame(csv).to_string(index=False, float_format=lambda v: f"{v * 100:+.0f}%"))
    print(f"\nWrote heatmap_genius.pdf, before_after_genius.csv to {OUT}/")
    plt.show()


if __name__ == "__main__":
    main()