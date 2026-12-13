"""Linear regression on the blockbusters dataset.

Question: among top-10 movies of each year, what is associated with gross?
Response: log10(gross).  Needs only numpy, scipy and matplotlib.

Put blockbusters.csv next to this script, or pass its path:
      python blockbusters_regression.py [path to blockbusters.csv]
Plots are saved next to this script.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "blockbusters.csv"
if not PATH.is_file():
    sys.exit(f"Data file not found: {PATH}\nPut blockbusters.csv next to this script, or pass its path.")
FIRST, LAST = 1989, 2014      # years whose gross figures look comparable
GENRES = ["Action", "Adventure", "Animation", "Comedy", "Drama",
          "Fantasy", "Romance", "Sci-Fi", "Thriller"]
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#222222", "#8a8a85"


# ---------- data ----------
def load(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "title": r["title"].strip(),
                "year": int(r["year"]),
                "imdb": float(r["imdb_rating"]),
                "length": float(r["length"]),
                "rating": r["rating"].strip(),
                # genre order is inconsistent in the file, so use all 3 columns
                "genres": {r[c].strip() for c in ("Main_Genre", "Genre_2", "Genre_3")},
                "gross": float(r["worldwide_gross"].replace("$", "").replace(",", "")),
            })
    return rows


def design(rows, terms):
    """Build X (with intercept) and y = log10(gross)."""
    def column(t):
        if t == "year":
            return [r["year"] - 2000 for r in rows]      # years since 2000
        if t == "length_10min":
            return [r["length"] / 10 for r in rows]
        if t == "imdb":
            return [r["imdb"] for r in rows]
        kind, value = t.split(":")
        if kind == "rating":                             # baseline: PG-13
            return [r["rating"] == value for r in rows]
        return [value in r["genres"] for r in rows]
    X = np.column_stack([np.ones(len(rows))] + [np.array(column(t), float) for t in terms])
    return X, np.log10([r["gross"] for r in rows])


# ---------- regression ----------
def ols(X, y):
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    fit = X @ b
    e = y - fit
    sse, sst = e @ e, ((y - y.mean()) ** 2).sum()
    df = n - k
    mse = sse / df
    lev = np.einsum("ij,jk,ik->i", X, XtXi, X)
    se = np.sqrt(np.diag(XtXi) * mse)
    meat = X * (e / (1 - lev))[:, None]
    hc3 = np.sqrt(np.diag(XtXi @ (meat.T @ meat) @ XtXi))   # robust to unequal variance
    r2 = 1 - sse / sst
    F = ((sst - sse) / (k - 1)) / mse
    press = ((e / (1 - lev)) ** 2).sum()
    return dict(b=b, se=se, hc3=hc3, p=2 * stats.t.sf(abs(b / se), df),
                p_hc3=2 * stats.t.sf(abs(b / hc3), df), tcrit=stats.t.ppf(.975, df),
                fit=fit, e=e, n=n, k=k, df=df, sse=sse, r2=r2,
                adj=1 - (1 - r2) * (n - 1) / df, s=np.sqrt(mse), F=F,
                pF=stats.f.sf(F, k - 1, df), lev=lev,
                cook=e**2 * lev / (k * mse * (1 - lev) ** 2),
                student=e / np.sqrt(mse * (1 - lev)), loo_r2=1 - press / sst)


def report(name, m, terms):
    print(f"\n=== {name} ===")
    print(f"n={m['n']}  R2={m['r2']:.3f}  adj R2={m['adj']:.3f}  leave-one-out R2={m['loo_r2']:.3f}"
          f"  resid SE={m['s']:.3f}  F({m['k']-1},{m['df']})={m['F']:.2f}  p={m['pF']:.2g}")
    print(f"{'term':<18}{'coef':>9}{'SE':>8}{'p':>10}{'p robust':>10}{'% change in gross [95% CI]':>32}")
    for i, t in enumerate(["intercept"] + terms):
        b, h = m["b"][i], m["tcrit"] * m["se"][i]
        pct = [100 * (10 ** v - 1) for v in (b, b - h, b + h)]
        effect = "" if i == 0 else f"{pct[0]:+.1f}% [{pct[1]:+.1f}, {pct[2]:+.1f}]"
        print(f"{t:<18}{b:>9.4f}{m['se'][i]:>8.4f}{m['p'][i]:>10.3g}{m['p_hc3'][i]:>10.3g}{effect:>32}")


def partial_f(small, big):
    q = big["k"] - small["k"]
    F = ((small["sse"] - big["sse"]) / q) / (big["sse"] / big["df"])
    return F, q, stats.f.sf(F, q, big["df"])


def vif(X):
    out = []
    for j in range(1, X.shape[1]):
        out.append(1 / (1 - ols(np.delete(X, j, 1), X[:, j])["r2"]))
    return out


# ---------- analysis ----------
rows = load(PATH)
main = [r for r in rows if FIRST <= r["year"] <= LAST]

print("Rows:", len(rows), "| used in main model:", len(main))
print("\nLevel shifts in log10(gross): mean of 4 years before vs 4 years from the break")
for brk in (1989, 2015):
    a = np.log10([r["gross"] for r in rows if brk - 4 <= r["year"] < brk])
    b = np.log10([r["gross"] for r in rows if brk <= r["year"] < brk + 4])
    t = stats.ttest_ind(a, b, equal_var=False)
    print(f"  {brk}: geometric mean ${10**a.mean()/1e6:.0f}M -> ${10**b.mean()/1e6:.0f}M, p={t.pvalue:.2g}")

T1 = ["length_10min"]
T2 = ["year", "length_10min", "imdb"]
T3 = T2 + ["rating:G", "rating:PG", "rating:R"]
T4 = T3 + ["genre:" + g for g in GENRES]
M = {}
for name, T in (("Model 1: length only", T1), ("Model 2: + year, IMDb", T2),
                ("Model 3: + MPAA rating", T3), ("Model 4: + genres", T4)):
    X, y = design(main, T)
    M[name[:7]] = ols(X, y)
    report(name, M[name[:7]], T)

print("\nDoes each added block help? (partial F tests)")
for a, b in (("Model 1", "Model 2"), ("Model 2", "Model 3"), ("Model 3", "Model 4")):
    F, q, p = partial_f(M[a], M[b])
    print(f"  {a} -> {b}: F({q},{M[b]['df']})={F:.2f}, p={p:.3g}")

X, y = design(main, T4)
m = M["Model 4"]
print("\n--- Assumption checks, Model 4 ---")
aux = ols(X, m["e"] ** 2)
print(f"Equal variance (Breusch-Pagan): LM={m['n']*aux['r2']:.1f}, "
      f"p={stats.chi2.sf(m['n']*aux['r2'], m['k']-1):.3g}")
print(f"Normal residuals (Shapiro-Wilk): p={stats.shapiro(m['e']).pvalue:.3g}, skew={stats.skew(m['e']):.2f}")
raw = ols(X, 10 ** y)
print(f"  same model on raw dollars:     p={stats.shapiro(raw['e']).pvalue:.3g}, skew={stats.skew(raw['e']):.2f}")
years = np.array([r["year"] for r in main])
ym = np.array([m["e"][years == v].mean() for v in range(FIRST, LAST + 1)])
print(f"Yearly mean residuals, lag-1 correlation: {np.corrcoef(ym[:-1], ym[1:])[0, 1]:.2f}")
print("VIF:", ", ".join(f"{t}={v:.1f}" for t, v in zip(T4, vif(X))))
print("Most influential (Cook's D):")
for i in np.argsort(-m["cook"])[:5]:
    print(f"  {main[i]['title']} ({main[i]['year']}): D={m['cook'][i]:.3f}, studentized resid={m['student'][i]:.2f}")

print("\n--- Robustness of Model 4 ---")
keep = m["cook"] < 4 / m["n"]
checks = {"main": ols(X, y), f"drop {(~keep).sum()} influential": ols(X[keep], y[keep])}
Xa, ya = design(rows, T4)
checks["all years, uncorrected"] = ols(Xa, ya)
yr = np.array([r["year"] for r in rows])
checks["all years + era shifts"] = ols(np.column_stack([Xa, yr < 1989, yr > 2014]).astype(float), ya)
print(f"{'':<26}{'n':>5}{'R2':>7}" + "".join(f"{t:>22}" for t in T2))
for name, c in checks.items():
    print(f"{name:<26}{c['n']:>5}{c['r2']:>7.3f}" + "".join(
        f"{100*(10**c['b'][i]-1):>+12.1f}% p={c['p'][i]:<6.2g}" for i in (1, 2, 3)))

# ---------- plots ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})
dot = dict(s=34, alpha=.75, edgecolor="white", linewidth=.7)

fig, ax = plt.subplots(figsize=(9, 4.8))
inside = (yr >= FIRST) & (yr <= LAST)
g = np.array([r["gross"] for r in rows]) / 1e6
ax.scatter(yr[inside], g[inside], color=BLUE, label=f"Used in model ({FIRST}-{LAST})", **dot)
ax.scatter(yr[~inside], g[~inside], color=ORANGE, marker="^", label="Excluded: likely US-only gross", **dot)
ax.set_yscale("log")
ax.set_yticks([50, 100, 250, 500, 1000, 2500], ["$50M", "$100M", "$250M", "$500M", "$1B", "$2.5B"])
ax.minorticks_off()
ax.set(title="Recorded gross jumps in 1989 and drops in 2015", xlabel="Release year", ylabel="Gross (log scale)")
ax.grid(axis="y", color="#e6e6e2"); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(HERE / "1_data_breaks.png", dpi=160)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
axes[0].scatter(m["fit"], m["e"], color=BLUE, **dot); axes[0].axhline(0, color=INK, lw=1)
axes[0].set(title="Residuals vs fitted", xlabel="Fitted log10(gross)", ylabel="Residual")
(q, r_), (slope, icpt, _) = stats.probplot(m["student"])
axes[1].scatter(q, r_, color=BLUE, **dot); axes[1].plot(q, slope * q + icpt, color=INK, lw=1)
axes[1].set(title="Normal Q-Q", xlabel="Theoretical quantile", ylabel="Studentized residual")
axes[2].scatter(years, m["e"], color=BLUE, **dot); axes[2].axhline(0, color=INK, lw=1)
axes[2].set(title="Residuals by year", xlabel="Release year", ylabel="Residual")
fig.tight_layout(); fig.savefig(HERE / "2_diagnostics.png", dpi=160)

fig, ax = plt.subplots(figsize=(8.5, 6))
pos = np.arange(len(T4))[::-1]
lo, mid, hi = (100 * (10 ** (m["b"][1:] + s * m["tcrit"] * m["se"][1:]) - 1) for s in (-1, 0, 1))
ax.hlines(pos, lo, hi, color=BLUE, lw=2); ax.scatter(mid, pos, color=BLUE, s=48, zorder=3)
ax.axvline(0, color=INK, lw=1)
names = {"year": "Year (+1)", "length_10min": "Length (+10 min)", "imdb": "IMDb rating (+1 point)"}
ax.set_yticks(pos, [names.get(t, t.replace("rating:", "Rated ").replace("genre:", "Genre: ")
                              + (" (vs PG-13)" if t.startswith("rating") else "")) for t in T4])
ax.set(title="Estimated effect on gross, with 95% confidence intervals",
       xlabel="% change in gross, holding the other variables fixed")
ax.grid(axis="x", color="#e6e6e2"); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(HERE / "3_coefficients.png", dpi=160)
print("\nSaved 1_data_breaks.png, 2_diagnostics.png, 3_coefficients.png")
