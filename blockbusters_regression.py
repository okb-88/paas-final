"""Linear regression on the blockbusters dataset.

Question: among top-10 movies of each year, what is associated with gross?
Response: log10(gross).  Needs only numpy and matplotlib.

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
    """Build X (with a column of 1s for the intercept) and y = log10(gross)."""
    def column(t):
        if t == "year":
            return [r["year"] - 2000 for r in rows]      # years since 2000
        if t == "length_10min":
            return [r["length"] / 10 for r in rows]
        if t == "imdb":
            return [r["imdb"] for r in rows]
        kind, value = t.split(":")
        if kind == "rating":                             # compared with PG-13
            return [r["rating"] == value for r in rows]
        return [value in r["genres"] for r in rows]
    X = np.column_stack([np.ones(len(rows))] + [np.array(column(t), float) for t in terms])
    return X, np.log10([r["gross"] for r in rows])


# ---------- regression ----------
def least_squares(X, y):
    n, k = X.shape
    b = np.linalg.lstsq(X, y, rcond=None)[0]      # slopes that minimize squared error
    fitted = X @ b
    resid = y - fitted
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return dict(b=b, fitted=fitted, resid=resid, n=n, r2=r2,
                adj=1 - (1 - r2) * (n - 1) / (n - k))


def percent(slope):
    """Turn a slope on the log10 scale into a % change in gross."""
    return 100 * (10 ** slope - 1)


def report(name, m, terms):
    print(f"\n=== {name} ===")
    print(f"n={m['n']}  R2={m['r2']:.3f}  adjusted R2={m['adj']:.3f}")
    print(f"{'term':<18}{'slope':>9}{'% change in gross':>20}")
    print(f"{'intercept':<18}{m['b'][0]:>9.4f}")
    for t, b in zip(terms, m["b"][1:]):
        print(f"{t:<18}{b:>9.4f}{percent(b):>+19.1f}%")


# ---------- analysis ----------
rows = load(PATH)
main = [r for r in rows if FIRST <= r["year"] <= LAST]

print("Rows:", len(rows), "| used in main model:", len(main))
print("\nMedian gross on each side of the two breaks (4 years each)")
for brk in (1989, 2015):
    before = np.median([r["gross"] for r in rows if brk - 4 <= r["year"] < brk])
    after = np.median([r["gross"] for r in rows if brk <= r["year"] < brk + 4])
    print(f"  {brk}: ${before/1e6:.0f}M -> ${after/1e6:.0f}M")

T1 = ["length_10min"]
T2 = ["year", "length_10min", "imdb"]
T3 = T2 + ["rating:G", "rating:PG", "rating:R"]
T4 = T3 + ["genre:" + g for g in GENRES]

X2, y = design(main, T2)
print("\nCorrelation (r) with log10(gross)")
for i, t in enumerate(T2, start=1):
    print(f"  {t:<14}{np.corrcoef(X2[:, i], y)[0, 1]:+.2f}")

for name, T in (("Model 1: length only", T1), ("Model 2: + year, IMDb", T2),
                ("Model 3: + MPAA rating", T3), ("Model 4: + genres", T4)):
    X, y = design(main, T)
    m = least_squares(X, y)
    report(name, m, T)
# X, y and m now hold Model 4

print("\nBiggest residuals in Model 4 (actual vs predicted)")
for i in np.argsort(-abs(m["resid"]))[:5]:
    print(f"  {main[i]['title']} ({main[i]['year']}): "
          f"${10**y[i]/1e6:.0f}M vs ${10**m['fitted'][i]/1e6:.0f}M")

print("\nDo the slopes depend on the two biggest outliers?")
keep = np.array([r["title"] not in ("Titanic", "Avatar") for r in main])
for name, c in (("all movies", m), ("no Titanic or Avatar", least_squares(X[keep], y[keep]))):
    print(f"  {name:<22}n={c['n']}  R2={c['r2']:.3f}  " +
          "  ".join(f"{t} {percent(c['b'][i]):+.1f}%" for i, t in enumerate(T2, start=1)))

# ---------- plots ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})
dot = dict(s=34, alpha=.75, edgecolor="white", linewidth=.7)

yr = np.array([r["year"] for r in rows])
g = np.array([r["gross"] for r in rows]) / 1e6
inside = (yr >= FIRST) & (yr <= LAST)
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.scatter(yr[inside], g[inside], color=BLUE, label=f"Used in model ({FIRST}-{LAST})", **dot)
ax.scatter(yr[~inside], g[~inside], color=ORANGE, marker="^", label="Excluded: likely US-only gross", **dot)
ax.set_yscale("log")
ax.set_yticks([50, 100, 250, 500, 1000, 2500], ["$50M", "$100M", "$250M", "$500M", "$1B", "$2.5B"])
ax.minorticks_off()
ax.set(title="Recorded gross jumps in 1989 and drops in 2015", xlabel="Release year", ylabel="Gross (log scale)")
ax.grid(axis="y", color="#e6e6e2"); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(HERE / "1_data_breaks.png", dpi=160)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
axes[0].scatter(m["fitted"], m["resid"], color=BLUE, **dot); axes[0].axhline(0, color=INK, lw=1)
axes[0].set(title="Residuals vs predicted", xlabel="Predicted log10(gross)", ylabel="Residual")
axes[1].hist(m["resid"], bins=20, color=BLUE, edgecolor="white", linewidth=1.5)
axes[1].set(title="Histogram of residuals", xlabel="Residual", ylabel="Number of movies")
fig.tight_layout(); fig.savefig(HERE / "2_diagnostics.png", dpi=160)

names = {"year": "Year (+1)", "length_10min": "Length (+10 min)", "imdb": "IMDb rating (+1 point)"}
labels = [names.get(t, t.replace("rating:", "Rated ").replace("genre:", "Genre: ")
                    + (" (vs PG-13)" if t.startswith("rating") else "")) for t in T4]
effects = percent(m["b"][1:])
fig, ax = plt.subplots(figsize=(8.5, 6))
pos = np.arange(len(T4))[::-1]
ax.barh(pos, effects, color=BLUE, height=.6)
for p, v in zip(pos, effects):
    ax.annotate(f"{v:+.1f}%", (v, p), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                va="center", ha="left" if v >= 0 else "right")
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(pos, labels)
ax.margins(x=.12)
ax.set(title="Estimated change in gross for each variable",
       xlabel="% change in gross, holding the other variables fixed")
fig.tight_layout(); fig.savefig(HERE / "3_coefficients.png", dpi=160)
print("\nSaved 1_data_breaks.png, 2_diagnostics.png, 3_coefficients.png")
