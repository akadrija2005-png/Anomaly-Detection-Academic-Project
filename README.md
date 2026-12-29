# 🔍 Identifying Outlier Reviewers on TripAdvisor Using Anomaly Detection

**By: Adrija Kundu**, 5th Semester, Computer Science and Engineering (CSE)

## 📌 Problem Statement
TripAdvisor ratings influence traveller trust and venue visibility. This project finds users whose rating behaviour differs sharply from the majority, without any labelled data, using **Isolation Forest** and **DBSCAN** on four average ratings (museum, park, restaurant, nightlife).

## 🔄 Exact Workflow
```
CSV → Inspect → EDA → Scale → Isolation Forest + DBSCAN → Visualise → Profile → Compare → Recommend
```

Steps 1–8 are in `01_Isolation_Forest.ipynb`. Steps 9–14 are in `02_DBSCAN.ipynb`, which loads and scales the data again so it runs on its own.

1. **Import libraries** and set the lavender, yellow, purple and violet theme.
2. **Load data:** `tripadvisor_reviews.csv` (980 rows, 5 columns).
3. **Inspect:** data types, statistics, missing values and duplicates.
4. **Explore:** histograms, box plots, correlation heatmap, pair plot, violin plot, percentile heatmap, favourite category, and mean and range per user.
5. **Scale:** apply `StandardScaler` to the four rating columns (`user_id` is left out).
6. **Isolation Forest:** `n_estimators=300, contamination=0.01, random_state=42`.
7. **Test it:** contamination from 0.01 to 0.10, and stability across 10 seeds.
8. **Visualise and profile:** PCA, t-SNE, group statistics and z-scores per flagged user.
9. **Tune DBSCAN:** k-distance graph and grid search over `eps` and `min_samples`.
10. **DBSCAN:** `eps=1.2, min_samples=8`; label -1 means noise.
11. **Visualise and profile:** PCA, t-SNE, noise statistics and user archetypes.
12. **Compare:** agreement table and Jaccard score.
13. **Export:** users flagged by both go to `high_priority_users.csv`.
14. **Conclude:** findings, action plan and limitations.

## 📊 Summary of Findings
- 980 users with no missing values. Correlations between categories are weak.
- Nightlife ratings are highly skewed (skew 5.26), so high nightlife scores are rare.
- Isolation Forest flags **10 users**, all with high nightlife ratings.
- DBSCAN marks **38 users (3.9%)** as noise, with one mainstream cluster.
- **All 10** Isolation Forest anomalies are also DBSCAN noise (Jaccard 0.26).
- Noise archetypes: 16 nightlife, 9 multi-category, 7 museum and 5 park enthusiasts, and 1 unusual combination.

## 💡 Business Recommendations
- Manually review the 10 users flagged by both models first.
- Monitor the other 28 noise users.
- Never ban on ratings alone. Add review text, timing and volume data first.

## ⚠️ Limitations
No ground-truth labels, so accuracy cannot be measured. An anomaly is not proof of fraud. Results depend on the chosen parameters.

## 📁 Repository Structure
| File | Contents |
|---|---|
| `01_Isolation_Forest.ipynb` | EDA and Isolation Forest |
| `02_DBSCAN.ipynb` | DBSCAN, profiling and comparison |
| `Presentation.pptx` | Summary presentation |
| `tripadvisor_reviews.csv` | Original dataset |
| `README.md` | Project summary and workflow |

## ▶️ How to Run
```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
jupyter notebook
```
Open each notebook and choose **Run All**. In Google Colab, upload the CSV first.
