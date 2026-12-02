# Zomato Hyderabad: Review Sentiment Analysis & Restaurant Clustering

**Author:** Rahul (B.Tech IT) | **Type:** EDA + NLP classification + unsupervised clustering | **Repo:** https://github.com/Mr-rxa/zomato-restaurant-analysis
## Question
Can the sentiment of a Zomato review be detected from its text, and which segments exist among Hyderabad restaurants?

## Data
`Zomato Restaurant reviews.csv` (10,000 rows) and `Zomato Restaurant names and Metadata.csv` (105 restaurants), both included. After removing 36 duplicates and 3 rows without a numeric rating, 9,961 reviews of 100 restaurants remain. Each restaurant contributes at most its latest ~100 reviews, so 94% of reviews are from the last 12 months: **time trends are a sampling effect, not growth**.
Label: 4+ stars = Positive (63.0%), below 3 = Negative (24.6%), 3 to 3.5 = Neutral (12.4%, excluded from the binary model; 8,692 reviews modelled).

## Headline results
| | Result |
|---|---|
| Selected model | Linear SVM, TF-IDF unigrams + bigrams, C = 0.3 (chosen by 5-fold CV, 0.948) |
| Test macro-F1 | 0.947 (95% bootstrap CI 0.935 to 0.958); ROC-AUC 0.987; n = 1739 |
| Baselines | majority class macro-F1 0.418; VADER lexicon 0.848 |
| Generalisation | restaurant-grouped CV 0.946 vs stratified 0.950; macro-F1 on texts never seen in training 0.945 (9.8% of test texts repeat training texts) |
| Hypothesis 1 (photos -> higher rating) | supported, p = 0.0013, small effect (Cliff's delta 0.04) |
| Hypothesis 2 (cost -> higher mean rating) | supported, Spearman rho = 0.38, p = 0.0001 |
| Hypothesis 3 (negative reviews longer) | **not supported** after Bonferroni, p = 0.026 |
| Clustering | KMeans k = 3 (premium favourites 17, mid-price venues 42, budget outlets 41); silhouette 0.26, stability ARI 0.73 (weak-to-moderate structure) |

The three tuned classifiers are statistically tied (test macro-F1 0.939 to 0.947); Logistic Regression is an equally good choice.

## Method notes
- Leakage control: train/test split is made before TF-IDF; the vectorizer sits inside a scikit-learn `Pipeline`, so it is re-fit on each CV fold; model selection uses CV only, the test set is reported once.
- Negations and intensifiers are kept when removing stop words.
- `class_weight="balanced"` handles the 72/28 imbalance (negative recall 0.85 to 0.94 in CV).
- Hypothesis tests report effect sizes; three tests use a Bonferroni threshold of 0.0167.

## Files
| File | Purpose |
|---|---|
| `Zomato_Sentiment_and_Clustering.ipynb` | Full executed notebook (follows the course template, 0 errors) |
| `Zomato project.pptx` | 8-slide presentation |
| `Zomato Restaurant reviews.csv`, `Zomato Restaurant names and Metadata.csv` | Input data |
| `models/sentiment_pipeline.joblib` | Saved TF-IDF + Linear SVM pipeline |
| `restaurant_clusters.csv` | Restaurant-level features and cluster id |
| `results_summary.json` | All headline numbers produced by the notebook |
| `figures/` | Every chart used in the notebook and deck |
| `requirements.txt` | Package versions used |

## Reproduce
```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute Zomato_Sentiment_and_Clustering.ipynb
```
Run from this folder (the CSVs are found next to the notebook; no machine-specific paths). NLTK data is downloaded on first run (needs internet once). Runtime is about 2 minutes. Seed = 42.

## Limitations
Star ratings are a noisy label (e.g. 1-star praise); mixed and sarcastic reviews remain hard; one city and a capped sample per restaurant; only 100 restaurants for clustering. Next steps: a 3-class model, a transformer baseline on the same split, aspect-level sentiment, a time-balanced sample.
