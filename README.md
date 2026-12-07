# Netflix TV Show Clustering

## Project Overview

This project explores unsupervised machine learning techniques to identify groups of similar TV shows using numerical characteristics from a Netflix catalogue dataset.

The objective is to investigate whether TV shows can be grouped based on attributes such as the number of seasons, release year, maturity level, number of genres, and number of countries.

Two clustering algorithms, K-Means and Hierarchical Clustering, are implemented and compared.

## Objectives

- Prepare and clean the TV show dataset.
- Perform feature engineering and feature scaling.
- Determine a suitable number of clusters using the Elbow Method.
- Apply K-Means clustering.
- Apply Hierarchical Clustering using Ward linkage.
- Compare the results of both clustering methods.
- Evaluate the impact of removing the `n_countries` feature.
- Interpret the clusters and identify potential catalogue applications.

## Dataset

The project uses `Netflix_titles.csv`.

The original dataset contains 7,787 records, including 2,410 TV shows. After preprocessing and removing records without maturity ratings, 2,408 TV shows were retained.

### Features Used

| Feature | Description |
|---|---|
| seasons | Number of seasons |
| release_year | Original release year |
| maturity | Encoded maturity level |
| n_genres | Number of genres associated with a show |
| n_countries | Number of countries associated with a show |

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- SciPy
- Jupyter Notebook

## Methodology

### 1. Data Preparation
- Filtered the dataset to retain TV shows.
- Extracted the number of seasons.
- Converted maturity ratings into numerical levels.
- Created genre-count and country-count features.
- Removed records with missing maturity ratings.

### 2. Feature Scaling
Applied StandardScaler to standardize the five numerical features before clustering.

### 3. K-Means Clustering
- Used the Elbow Method to evaluate cluster counts from 1 to 8.
- Selected four clusters.
- Profiled the resulting groups using their average feature values.

### 4. Hierarchical Clustering
- Selected a reproducible sample of 40 shows.
- Generated a dendrogram using Ward linkage.
- Applied Agglomerative Clustering to the complete dataset.
- Compared its assignments against K-Means using a cross-tabulation.

### 5. Feature Impact Analysis
Repeated K-Means using four features, excluding `n_countries`, to investigate its impact on cluster sizes.

## Key Findings

- The dataset was reduced to 2,408 usable TV shows.
- K-Means with four clusters produced group sizes of 1,586, 596, 160, and 66.
- Hierarchical clustering produced group sizes of 1,167, 1,009, 167, and 65.
- The two clustering methods showed strong agreement for some groups and disagreement for others.
- Removing `n_countries` resulted in relatively small changes in overall cluster sizes.

## Limitations

- The clusters are based on descriptive metadata, not viewer behaviour.
- The analysis cannot determine show popularity, viewership, or audience preferences.
- Similar cluster sizes do not necessarily mean that individual shows retain the same assignments.
- The resulting clusters should be treated as exploratory groups rather than definitive categories.

## How to Run

1. Clone or download this repository.
2. Ensure Python is installed.
3. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib scikit-learn scipy 
   ```

4. Place `Netflix_titles.csv` in the project directory.
5. Open the Jupyter Notebook.
6. Run all cells from top to bottom.

## Project Structure

```text
Netflix-TV-Show-Clustering/
│
├── README.md
├── netflix_titles.csv
└── Netflix_TV_Show_Clustering.ipynb
```

## Conclusion

This project demonstrates how unsupervised machine learning can be used to explore patterns in catalogue data. By implementing and comparing K-Means and Hierarchical Clustering, the project highlights both the potential uses and limitations of clustering techniques.