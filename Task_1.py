import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

SEED = 42

pd.set_option("display.width", 150); pd.set_option("display.max_columns", 40)

def check(label, got, expected):
    """✅ if your number matches the class key, ⚠️ if not."""
    print(f"{'✅' if got == expected else '⚠️'} {label}: {got}" + ("" if got == expected else f"   (class key: {expected})"))


netflix = pd.read_csv("netflix_titles.csv")  
TV = netflix[netflix["type"] == "TV Show"].copy()
TV = TV.reset_index(drop=True)                      # reset the index after filtering

check("rows in the file", len(netflix), 7787)
check("TV shows", len(TV), 2410)

print("titles added up to:", pd.to_datetime(netflix["date_added"].str.strip(), errors="coerce").max().date())
#print(TV[["title", "release_year", "rating", "duration", "listed_in"]].head(6))

TV["seasons"] = (TV["duration"].str.split().str[0].astype(float))       # converting duration to number of seasons

level = {
    "TV-Y": 0, "TV-Y7": 0, "TV-Y7-FV": 0, "G": 0, "TV-G": 0,    # 0 = kids
    "PG": 1, "TV-PG": 1,                                        # 1 = parental guidance
    "PG-13": 2, "TV-14": 2,                                     # 2 = teens
    "R": 3, "TV-MA": 3, "NC-17": 3, "UR": 3, "NR": 3            # 3 = adults (not rated counts as adult)
    } 
TV["maturity"] = TV["rating"].map(level)

TV["n_genres"] = (TV["listed_in"].fillna("").str.count(",") + 1)

TV["n_countries"] = (TV["country"].fillna("").str.count(",") + 1)

TV = TV.dropna(subset=["maturity"])

TV = TV.reset_index(drop=True)

print("TV Shows before dropping missing ratings:", 2410)
print("TV Shows after dropping missing ratings:", len(TV))


FEATURES = ["seasons", "release_year", "maturity", "n_genres", "n_countries"]
features = TV[FEATURES]

print(features.head())
print("\nShape:", features.shape)
print("\nMissing values:")
print(features.isnull().sum())


# K-Means without scaling

kmeans_unscaled = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=SEED
)

unscaled_labels = kmeans_unscaled.fit_predict(features)

unscaled_centres = pd.DataFrame(
    kmeans_unscaled.cluster_centers_,
    columns=FEATURES
)

print("\nUnscaled Cluster Centres:")
print(unscaled_centres.round(2))

unscaled_group_sizes = (
    pd.Series(unscaled_labels)
    .value_counts()
    .sort_values(ascending=False)
    .tolist()
)

print("\nUnscaled Group Sizes:", unscaled_group_sizes)


# applying standard scaler

scaler = StandardScaler()

X = scaler.fit_transform(features)

print("\nScaled dataset shape:", X.shape)
print("\nFirst five rows:")
print(X[:5].round(2))

scaled_means = X.mean(axis=0)
scaled_spreads = X.std(axis=0)

print("\nScaled Means:")
print(scaled_means)

print("Scaled Standard Deviations:")
print(scaled_spreads.round(2))

scaled_means_all_zero = np.allclose(scaled_means, 0)
scaled_spreads_all_one = np.allclose(scaled_spreads, 1)

print("\nMeans approximately zero:", scaled_means_all_zero)
print("Standard deviations approximately one:", scaled_spreads_all_one)

# results
results_1 = {
    "tv_shows": int((netflix["type"] == "TV Show").sum()),
    "shows_kept": len(TV),
    "seasons_median": float(TV["seasons"].median()),
    "seasons_max": float(TV["seasons"].max()),
    "unscaled_group_sizes": unscaled_group_sizes,
    "scaled_means_all_zero": bool(scaled_means_all_zero),
    "scaled_spreads_all_one": bool(scaled_spreads_all_one)
}
print()
print(results_1)



# ==========================================
# Answer 1.7
# ==========================================

# The release_year column has a much larger numerical range than the other features. 
# Since K-Means uses distance calculations, release_year dominates the distance, giving it disproportionate influence over the resulting clusters.


# ==========================================
# Answer 1.8
# ==========================================

# StandardScaler transforms each feature to have a mean of approximately zero and a standard deviation of one.
# This brings all features to a comparable scale and prevents release_year from dominating distance calculations.