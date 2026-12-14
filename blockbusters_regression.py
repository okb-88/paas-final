
import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import seaborn as sns
#if it prompts you to download the Rainbow CSV extension, do it.

HERE = Path(__file__).resolve().parent
PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "blockbusters.csv"
if not PATH.is_file():
    sys.exit(f"Data file not found: {PATH}\nPut blockbusters.csv next to this script, or pass its path.")

def load(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "title": r["title"].strip(),
                "main_genre": r["Main_Genre"].strip(),
                "year": int(r["year"]),
                "imdb": float(r["imdb_rating"]),
                "length": float(r["length"]),
                "rating": r["rating"].strip(),
                "genres": {r[c].strip() for c in ("Main_Genre", "Genre_2", "Genre_3")},
                "gross": float(r["worldwide_gross"].replace("$", "").replace(",", "")),
            })
    return rows

rows = load(PATH)
print(f"Successfully loaded {len(rows)} rows from {PATH.name}\n")

#extract arrays for our statistical analysis
imdb = np.array([r["imdb"] for r in rows])
length = np.array([r["length"] for r in rows])
gross_raw = np.array([r["gross"] for r in rows])
years = np.array([r["year"] for r in rows])
main_genre = np.array([r["main_genre"] for r in rows])

gross_log = np.log10(gross_raw)

#descriptive statistics
print("Descriptive Statistics")
print(f"Mean Gross: ${np.mean(gross_raw):,.0f}")
print(f"Median Gross: ${np.median(gross_raw):,.0f}")
print(f"Variance of Length: {np.var(length):.2f}")
print(f"Std Dev of IMDB Rating: {np.std(imdb):.2f}\n")

#covariance & correlation
print("Correlation & Covariance")
#log of gross here because it's highly skewed

#calculate covariance and correlation directly between the two 1D arrays
cov_imdb_gross = np.cov(imdb, gross_log)[0, 1]
corr_imdb_gross = np.corrcoef(imdb, gross_log)[0, 1]

print(f"Covariance (IMDB, log Gross): {cov_imdb_gross:.4f}")
print(f"Correlation (IMDB, log Gross): {corr_imdb_gross:.4f}")
print(f"Correlation (Length, log Gross): {np.corrcoef(length, gross_log)[0, 1]:.4f}\n")

#probability distributions
print("Probability")

#normal distribution: probability of a movie grossing over $1 Billion
mu, std = stats.norm.fit(gross_raw)
prob_1b = 1 - stats.norm.cdf(1_000_000_000, loc=mu, scale=std)
print(f"Probability of Gross > $1 Billion (Normal Fit): {prob_1b*100:.2f}%")

#binomial distribution: probability of exactly 3 out of 5 top movies being Action
p_action = sum(1 for r in rows if "Action" in r["genres"]) / len(rows)
prob_3_action = stats.binom.pmf(k=3, n=5, p=p_action)
print(f"Probability that exactly 3 out of 5 random top movies are Action: {prob_3_action*100:.2f}%\n")

#Central Limit Theorem
print("Central Limit Theorem Demonstration")

# Take 1000 samples of size 30 from the heavily skewed raw gross data
np.random.seed(42) #for reproducibility
sample_means = [np.random.choice(gross_raw, size=30, replace=True).mean() for _ in range(1000)]
print(f"Mean of Sample Means: ${np.mean(sample_means):,.0f} (Should be close to original Mean: ${np.mean(gross_raw):,.0f})")

#PLOTS

#correlation heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(np.corrcoef([imdb, length, gross_log, years]), annot=True,
            xticklabels=['IMDB', 'Length', 'logGross', 'Year'],
            yticklabels=['IMDB', 'Length', 'logGross', 'Year'], cmap='coolwarm')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig('heatmap.png')
plt.show()

#IMDb rating vs worldwide gross regression plot 
plt.figure(figsize=(8, 5))
sns.regplot(x=imdb, y=gross_log, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
plt.title('IMDB Rating vs log10(Worldwide Gross)')
plt.xlabel('IMDB Rating')
plt.ylabel('log10(Gross)')
plt.tight_layout()
plt.savefig('regression.png')
plt.show()

# Movie length vs worldwide gross regression plot
plt.figure(figsize=(8, 5))
sns.regplot(x=length, y=gross_log, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
plt.title('Movie Length vs log10(Worldwide Gross)')
plt.xlabel('Movie Length (minutes)')
plt.ylabel('log10(Gross)')
plt.tight_layout()
plt.savefig('length_regression.png')
plt.show()

# Release year vs worldwide gross regression plot
plt.figure(figsize=(8, 5))
sns.regplot(x=years, y=gross_log, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
plt.title('Release Year vs log10(Worldwide Gross)')
plt.xlabel('Release Year')
plt.ylabel('log10(Gross)')
plt.tight_layout()
plt.savefig('year_regression.png')
plt.show()

#CLT demonstration
plt.figure(figsize=(8, 5))
sns.histplot(sample_means, kde=True, color='purple')
plt.title('Central Limit Theorem: Distribution of Sample Means (n=30)')
plt.xlabel('Sample Mean of Gross Revenue')
plt.tight_layout()
plt.savefig('clt.png')
plt.show()

print("\ncheck if the plots saved as png files in your project folder")
