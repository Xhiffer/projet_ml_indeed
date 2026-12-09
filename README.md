# projet_ml_indeed: salaries in French tech jobs, scraped from Indeed

A training project from autumn 2019. A (fictional) client asks for a study of the job market for **developer and data jobs** in **Paris/Île-de-France, Lyon, Toulouse, Nantes and Bordeaux**, focusing on **salary differences between jobs and cities**, delivered as a **dashboard**.

The project has three parts:

1. **Scraping**: collect job ads from indeed.fr into MongoDB.
2. **Preprocessing and NLP**: turn the raw ads into features (city, contract, seniority, degree, salary, job-title topics).
3. **Machine learning**: predict a salary band for ads that don't show a salary.

> **Status: unfinished.** The scraping, preprocessing and model notebooks work on the 2019 data. The Flask dashboard is a template: its charts still show placeholder data and are **not** connected to the results. See [Known limitations](#known-limitations).

---

## Repository layout

| Path | What it is |
|---|---|
| `scrapping_indeed_V1.ipynb` | Selenium + Firefox scraper. Loops over 17 job queries × 5 locations × 9 contract types and writes each ad to MongoDB (`indeed2.indeed6`). |
| `Preprocessing_Machine_Learning.ipynb` | Main notebook. Part 1: cleaning and feature extraction with regex. Part 2: k-means salary bands and classifiers (Random Forest, SVM, AdaBoost, XGBoost). |
| `PreprocessingNLP.ipynb` | Topic extraction from job titles and descriptions (spaCy, TF-IDF, LDA / NMF / LSI). Produces the 20 topic columns. |
| `indeed6.7z` | Raw scraped data: `indeed6.json` (≈61 MB unzipped, one ad per line). |
| `data_preprocessing_v12.7z` | Output of Part 1: `data_preprocessing_v12.csv` (≈57 MB unzipped). |
| `topic_20bis.csv` | Output of the NLP notebook: 20 NMF topic weights per ad (19,418 rows). |
| `flask_api/` | Flask dashboard built on the [SB Admin 2](https://startbootstrap.com/theme/sb-admin-2) Bootstrap theme. |
| `flask_api/static/` | Theme assets (CSS/JS, vendored libraries) and its gulp build. |
| `requirements.txt` | Python dependencies for the notebooks, scraper and dashboard. |

## The data

- **Source**: indeed.fr search results, scraped in October 2019.
- **Size**: 19,418 unique ads (deduplicated on Indeed's job id. An ad found by several searches keeps all its query values).
- **Fields per ad**: `titre`, `nom_de_la_boite` (company), `adresse`, `texte` (full description), `contrat`, `salaire`, `date` (estimated from "il y a N jours"), `lien_plus_info`, plus the `query_poste` / `query_ville` / `query_contrat` that found it.
- **Salaries are rare**: only **3,215 ads (16.6%)** have a usable salary, either from Indeed's salary field or extracted from the description.

## Pipeline

```
indeed.fr ──Selenium──▶ MongoDB ──export──▶ indeed6.json
                                              │
              ┌───────────────────────────────┴───────────────────────────────┐
              ▼                                                               ▼
 Preprocessing_Machine_Learning.ipynb (Part 1)                      PreprocessingNLP.ipynb
 regex features: city, contract, junior/senior,                     spaCy + TF-IDF on job titles
 degree (bac+3/5/8), salary min/max (annualised)                    → NMF, 20 topics
              │                                                               │
              ▼                                                               ▼
   data_preprocessing_v12.csv  ─────────────── joined by row ─────────  topic_20bis.csv
                                              │
                                              ▼
                     Preprocessing_Machine_Learning.ipynb (Part 2)
                     k-means on (min, max) salary → 3 or 4 salary bands
                     classifiers predict the band from the features
```

### Features used by the models

- **City**: one-hot Nantes / Bordeaux / Île-de-France / Lyon / Toulouse
- **Contract**: CDI, CDD, freelance/temp, internship/apprenticeship, unknown
- **Job family**: `dev` / `data`, taken from the search query
- **Seniority**: `junior` and `senior` keyword flags
- **Degree**: `bac_3`, `bac_5`, `bac_8` keyword flags
- **Title topics**: 20 NMF topic weights

Salaries are converted to yearly amounts (×12 monthly, ×52 weekly, ×253 per working day). Hourly salaries and anything ≥ 150 k€ are dropped.

## Results (from the notebook outputs)

**Average advertised salary by city** (ads with a salary only, all contract types mixed):

| City | Avg. min | Avg. max |
|---|---|---|
| Île-de-France | 41.6 k€ | 47.7 k€ |
| Bordeaux | 39.2 k€ | 47.5 k€ |
| Nantes | 37.2 k€ | 45.4 k€ |
| Lyon | 35.6 k€ | 43.5 k€ |
| Toulouse | 32.5 k€ | 39.9 k€ |

**Salary bands** (k-means, k = 3, all cities): about 23.5 k€ (1,026 ads), 45 k€ (2,043 ads) and 86 k€ (146 ads).

**Classifying the band** (k = 3, all cities, tuned models): best test accuracy is about **0.80** (Random Forest, linear SVM). For comparison, always predicting the most common band already scores about **0.64**. With k = 4, the best test accuracy drops to about 0.69.

Read these numbers with care. See below.

## Known limitations

- **The dashboard is not wired up.** `flask_api.py` renders pie charts with hard-coded browser market-share numbers, and the poste / ville / contrat filters are ignored. None of the results above appear in it.
- **Salary averages mix internships, CDD and CDI**, and an ad listed in several cities only counts for the first one. The city table is a rough indication, not a market study.
- **Model results are optimistic.** Hyper-parameters were chosen by cross-validation on the full dataset (test set included), and the band labels come from clustering the very salaries being predicted.
- **The NLP join is positional.** `topic_20bis.csv` is concatenated to the preprocessed data by row order, so both files must come from the same `indeed6.json` in the same order.
- **The scraper no longer works.** Indeed's HTML has changed since 2019. It also uses `find_element_by_*`, removed in Selenium 4.3, which is why `requirements.txt` pins an older Selenium.
- **Notebooks don't run top-to-bottom.** Some cells reference variables from commented-out cells (`*_cluster_3`), so re-running them needs some manual fixing.

## Running it

The project was built in 2019 with Python 3.7 and Anaconda. Use **Python 3.10** today: `requirements.txt` caps scikit-learn, Selenium and pandas below the versions that removed APIs this code uses.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Notebooks**

```bash
python -m spacy download fr_core_news_sm
7z x indeed6.7z                  # → indeed6.json
7z x data_preprocessing_v12.7z   # → data_preprocessing_v12.csv (skips Part 1)
jupyter notebook
```

**Dashboard**

```bash
# needs a local MongoDB on localhost:27017 with the scraped data in database "indeed2"
cd flask_api
python flask_api.py              # http://localhost:8080
```

Routes: `/` (dashboard), `/mongodb` (table of all scraped ads), `/test` (theme demo page).

**Rebuilding the theme assets** (only needed if you change the SCSS or front-end libraries):

```bash
cd flask_api/static
npm install
npx gulp build
```

## Team

Built in October 2019 by Matthew, Alexandra, msaddiki and davidrutembya as a data-science training project. The dashboard theme is [SB Admin 2](https://github.com/StartBootstrap/startbootstrap-sb-admin-2) by Start Bootstrap (MIT, see `flask_api/LICENSE`).

> Scraping indeed.fr is against Indeed's terms of service. This repository is kept for educational purposes only.
