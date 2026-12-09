# Signature Confidence Explorer (final version)
A Streamlit app and set of notebooks for evaluating how much to trust a disease gene signature from OCTAD 2.0, and for finding which diseases look alike.

Live app: https://cmse830-signature-confidence-final.streamlit.app/

## Who it is for
Researchers who pick a disease signature (for example for drug repurposing) and want to know, before using it, how many datasets support it, whether those datasets agree, and which other diseases have a similar signature.

## What is new beyond the midterm
| Midterm | Final |
|---|---|
| Confidence tiers by dataset count, per gene evidence, quality checks | Disease areas, PCA map, similar diseases, model of dataset disagreement (I²) |
| Descriptive only | Dimension reduction, clustering, retrieval test, regression with grouped cross validation |

App tabs: Start here, Explore a disease, Compare diseases, Disease areas, Similar diseases, Why datasets disagree, Data and preparation, Limitations.

## Data
OCTAD 2.0 per gene random effects meta analysis: 350 diseases, 7,273,417 rows (one gene in one disease). The raw file (`all_meta_combined.csv`) is too large for GitHub and is not included. Everything the app needs is in `data/processed/` (about 62 MB). To rebuild it, put the raw file one level above this repo's parent as set in notebook 03 (`RAW` path) and run the notebooks in order.

## Notebooks (run in order)
1. `01_prepare_data.ipynb`, `02_eda_and_quality.ipynb`: midterm cleaning and EDA
2. `03_prepare_final_data.ipynb`: disease areas, disease by gene matrix (350 x 11,220), modeling table
3. `04_areas_pca_similarity.ipynb`: area vs dataset support test, PCA, clustering, similar disease retrieval, gene split stability
4. `05_model_disagreement.ipynb`: I² regression (RBF, linear, baseline), grouped cross validation, feature ablation, leakage check

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```
Notebooks also need `pip install -r requirements-notebooks.txt`.

## Structure
```
app.py
requirements.txt, requirements-notebooks.txt
data/processed/     tables, matrix, fitted model used by the app
notebooks/          01 to 05
docs/               midterm files (final report and slides go here)
AI_DISCLOSURE.md
```

## Key results (from the notebooks)
- Disease area is related to dataset support (chi square p = 0.012, Cramér's V = 0.25).
- PC1 and PC2 explain 20.8% of variance together; clusters match areas only weakly.
- Nearest neighbors share an area far above chance (high tier: 53% vs 22% expected), less so for low tier diseases.
- I² is only partly predictable: RBF regression R² about 0.32, AUC 0.80 for I² of 50 or more; dataset count is the main driver, area adds little.

## Limitations
- Disease areas are my own rule based labels, not an official ontology.
- 213 of 350 diseases are supported by a single dataset, so their signatures cannot be checked for agreement.
- Similarity uses 11,220 genes measured in at least 95% of diseases; missing values are filled with 0.
- The I² model describes this data only and is not a causal explanation.
