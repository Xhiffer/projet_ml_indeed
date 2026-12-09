# projet_ml_indeed: salaries in French tech jobs, scraped from Indeed

A training project from autumn 2019. A (fictional) client asks for a study of the job market for **developer and data jobs** in **Paris/Île-de-France, Lyon, Toulouse, Nantes and Bordeaux**, focusing on **salary differences between jobs and cities**, delivered as a **dashboard**.

The project has four parts:

1. **Scraping**: collect job ads from indeed.fr into MongoDB.
2. **Preprocessing and NLP**: turn the raw ads into features (city, contract, seniority, degree, salary, job-title topics).
3. **Machine learning**: predict a salary band from those features.
4. **Dashboard**: a Flask web app showing salaries by city, job and contract, plus the model results.

## Quick start (Docker)

```bash
docker compose up --build        # MongoDB + data + dashboard → http://localhost:8080
```

That starts MongoDB, loads the 19,418 scraped ads into it, and serves the dashboard. The dashboard reads the results already committed in `flask_api/data/`.

To re-run the whole analysis (NLP notebook, then ML notebook, about 30 minutes):

```bash
docker compose run --rm pipeline                                   # everything
docker compose run --rm pipeline python docker/run_pipeline.py --ml-only   # ML notebook only (~13 min)
```

The executed notebooks are saved in place with their outputs, and the dashboard picks up the new results on its next page load.

---

## Repository layout

| Path | What it is |
|---|---|
| `scrapping_indeed_V1.ipynb` | Selenium + Firefox scraper. Loops over 17 job queries × 5 locations × 9 contract types and writes each ad to MongoDB (`indeed2.indeed6`). |
| `PreprocessingNLP.ipynb` | Topic extraction from job titles and descriptions (spaCy, TF-IDF, LDA / NMF / LSI). Writes `topic_20.csv`. |
| `Preprocessing_Machine_Learning.ipynb` | Part 1: cleaning and feature extraction with regex. Part 2: k-means salary bands and classifiers (Random Forest, SVM, AdaBoost, XGBoost). Exports the dashboard data. |
| `indeed6.7z` | Raw scraped data: `indeed6.json` (≈61 MB unzipped, one ad per line). |
| `data_preprocessing_v12.7z` | Output of Part 1: `data_preprocessing_v12.csv` (≈57 MB unzipped). |
| `topic_20.csv` | Output of the NLP notebook: `_id` + 20 NMF topic weights per ad. |
| `flask_api/` | Flask dashboard built on the [SB Admin 2](https://startbootstrap.com/theme/sb-admin-2) Bootstrap theme. |
| `flask_api/data/` | Results exported by the ML notebook and read by the dashboard (`annonces.csv`, `resultats.json`). |
| `flask_api/static/` | Theme assets (CSS/JS, vendored libraries) and its gulp build. |
| `Dockerfile`, `docker-compose.yml`, `docker/` | Docker setup: image, data loader and pipeline runner. |
| `requirements.txt` | Python dependencies for the notebooks, scraper and dashboard. |

## The data

- **Source**: indeed.fr search results, scraped in October 2019.
- **Size**: 19,418 unique ads (deduplicated on Indeed's job id. An ad found by several searches keeps all its query values).
- **Fields per ad**: `titre`, `nom_de_la_boite` (company), `adresse`, `texte` (full description), `contrat`, `salaire`, `date` (estimated from "il y a N jours"), `lien_plus_info`, plus the `query_poste` / `query_ville` / `query_contrat` that found it.
- **Salaries are rare**: only **3,405 ads (17.5%)** have a usable salary (0–150 k€/year), either from Indeed's salary field or extracted from the description.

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
   data_preprocessing_v12.csv  ──────────── joined on _id ────────────  topic_20.csv
                                              │
                                              ▼
                     Preprocessing_Machine_Learning.ipynb (Part 2)
                     k-means on (min, max) salary → 3 or 4 salary bands
                     classifiers predict the band from the features
                                              │
                                              ▼
                     flask_api/data/  ──▶  dashboard (Flask, Chart.js)
```

### Features used by the models

- **City**: Nantes / Bordeaux / Île-de-France / Lyon / Toulouse (an ad can be in several)
- **Contract**: CDI, CDD, freelance/temp, internship/apprenticeship, unknown (an ad can have several)
- **Job family**: `dev` / `data`, taken from the search query
- **Seniority**: `junior` and `senior` keyword flags
- **Degree**: `bac_3`, `bac_5`, `bac_8` keyword flags
- **Title topics**: 20 NMF topic weights

Salaries are converted to yearly amounts (×12 monthly, ×52 weekly, ×253 per working day). Hourly salaries are dropped, and so is anything outside 0–150 k€.

## Results

All figures come from the executed notebooks. They can also be explored, with filters, in the dashboard.

**Average advertised salary by city, CDI only** (an ad listed in several cities counts in each):

| City | Avg. min | Avg. max | Ads |
|---|---|---|---|
| Île-de-France | 45.4 k€ | 53.2 k€ | 1,228 |
| Bordeaux | 37.3 k€ | 45.6 k€ | 137 |
| Nantes | 36.1 k€ | 44.4 k€ | 181 |
| Lyon | 35.7 k€ | 43.6 k€ | 307 |
| Toulouse | 34.2 k€ | 42.4 k€ | 157 |

**Salary bands** (k-means, k = 3, all cities): about 21–23 k€ (847 ads, mainly temp/freelance and internship offers), 42–50 k€ (2,215 ads) and 72–85 k€ (343 ads).

**Predicting the band** (test set never used during tuning, compared with always predicting the most common band):

| Data | k | Baseline | Best model | Test accuracy | F1 macro |
|---|---|---|---|---|---|
| All cities | 3 | 0.65 | Random Forest | **0.82** | 0.66 |
| All cities | 4 | 0.46 | Random Forest | **0.73** | 0.69 |
| Île-de-France | 3 | 0.68 | Random Forest | 0.86 | 0.56 |
| Île-de-France | 4 | 0.45 | Random Forest | 0.72 | 0.61 |
| Other cities | 3 | 0.74 | Linear SVM | 0.83 | 0.67 |
| Other cities | 4 | 0.63 | Random Forest | 0.73 | 0.66 |

The models clearly beat the baseline, but the gap is smaller than raw accuracy suggests. The low F1 macro scores show that the rare high-salary band is often missed.

## Known limitations

- **Bands, not salaries.** The models predict a k-means band, built from the very salaries being predicted, rather than a salary in euros. A regression (predicting min/max salary, scored in k€ of error) would answer the client's question more directly.
- **Salary parsing is regex-based.** It catches the common formats ("35 000 € - 45 000 € par an", "45k€"). Unusual formats are missed, and absurd values are filtered out by the 150 k€ cap. A handful of ads (14) give a monthly amount labelled "par an", which leaves a few implausibly low salaries in.
- **The scraper no longer works.** Indeed's HTML has changed since 2019. It also uses `find_element_by_*`, removed in Selenium 4.3, which is why `requirements.txt` pins an older Selenium.
- **French lemmatiser vs English tech words.** spaCy's French model turns "data" into "dater" and "java" into "javer". The topics are still consistent, but their keywords look odd.
- **The data is from 2019** and only covers ads that showed up in the 17 searches.

## Running it without Docker

The project was built in 2019 with Python 3.7 and Anaconda. Use **Python 3.10** today: `requirements.txt` caps scikit-learn, Selenium and pandas below the versions that removed APIs this code uses.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m spacy download fr_core_news_sm
```

**Notebooks**: unzip the raw data, then run `PreprocessingNLP.ipynb` and then `Preprocessing_Machine_Learning.ipynb`, top to bottom.

```bash
7z x indeed6.7z                  # → indeed6.json
jupyter notebook
```

**Dashboard**

```bash
cd flask_api
python flask_api.py              # http://localhost:8080
```

The `/mongodb` page needs a MongoDB on `localhost:27017` with the ads in `indeed2.indeed6` (`python docker/load_mongo.py` loads them). Environment variables: `MONGO_URI`, `FLASK_HOST` (default `127.0.0.1`), `FLASK_PORT` (default `8080`), `FLASK_DEBUG=1` for debug mode.

Routes: `/` (dashboard, filters `?poste=&ville=&contrat=`), `/mongodb` (all scraped ads, 100 per page), `/test` (theme demo page).

**Rebuilding the theme assets** (only needed if you change the SCSS or front-end libraries):

```bash
cd flask_api/static
npm install
npx gulp build
```

## Team

Built in October 2019 by Matthew, Alexandra, msaddiki and davidrutembya as a data-science training project. The dashboard theme is [SB Admin 2](https://github.com/StartBootstrap/startbootstrap-sb-admin-2) by Start Bootstrap (MIT, see `flask_api/LICENSE`).

> Scraping indeed.fr is against Indeed's terms of service. This repository is kept for educational purposes only.
