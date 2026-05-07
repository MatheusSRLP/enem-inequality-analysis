# Brazilian Education Inequality Analysis

> Quantifying the socioeconomic drivers of ENEM performance disparities across Brazilian municipalities and states using public microdata.

![Status](https://img.shields.io/badge/status-complete-brightgreen)
![Python](https://img.shields.io/badge/Python-3.14-blue)
![pandas](https://img.shields.io/badge/pandas-3.0-blue)
![statsmodels](https://img.shields.io/badge/statsmodels-0.14-blue)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## Motivation

The ENEM (Exame Nacional do Ensino Médio) is Brazil's main university entrance exam, taken by roughly 3.5 million students every year. Scores vary dramatically across regions, school types, income levels, and racial groups — but **by how much, and why?**

This project applies rigorous statistical methods to ENEM 2022 microdata to produce evidence-based answers: effect sizes, confidence intervals, multivariate regression, and geographic outlier analysis. The goal is not just to show that gaps exist, but to quantify them precisely and understand their structure.

---

## Research Question

> **Which socioeconomic factors explain inequalities in ENEM student performance, and how do those factors distribute geographically across Brazil?**

---

## Data

| Source | Description | Year | Size |
|---|---|---|---|
| [INEP — ENEM Microdata](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/enem) | Individual-level exam scores, school type, income bracket, race/color, municipality | 2022 | ~3.5 M candidates |

**Key variables used:**
- `NU_NOTA_MT/LC/CN/CH/REDACAO` — scores in 5 exam areas (0–1000 scale)
- `TP_ESCOLA` — school type: 2 = public, 3 = private
- `Q006` — family income bracket (A–Q, "no income" to "> 12 minimum wages")
- `TP_COR_RACA` — self-declared race/color
- `CO_MUNICIPIO_ESC` / `SG_UF_ESC` — school municipality and state

> **Note:** Raw microdata files are not committed to this repository (they exceed 1 GB). Download the 2022 ZIP from the INEP link above and place it in `data/raw/enem/`.

---

## Methodology

```
Raw microdata (ZIP)
        │
        ▼
01_data_exploration      EDA: distributions, missing values, candidate profile
        │
        ▼
02_statistical_analysis  Hypothesis tests: Welch t-test, one-way ANOVA,
                         Tukey HSD, Cohen's d, η², Spearman ρ
        │
        ▼
03_regression_modeling   Municipal aggregation → OLS regression,
                         VIF check, AIC/BIC model comparison,
                         residual diagnostics (Breusch-Pagan, Cook's D)
        │
        ▼
04_geographic_analysis   State/region ranking, heatmaps, regional ANOVA,
                         geographic outlier analysis
```

All notebooks are fully reproducible and pre-executed with outputs committed.

---

## Key Results

### 1. Public vs Private School Gap — **Large effect (Cohen's d = 0.91)**

Private school students score **98.6 points higher** in Mathematics than public school students (621.8 vs 523.2, 95% CI confirmed, p < 0.001). This is a large effect by Cohen's (1988) benchmarks (d > 0.8). A student at the 50th percentile of the public school distribution would rank approximately in the **30th percentile** of the private school distribution.

### 2. Family Income — **Dominant predictor (η² = 0.217)**

Income alone explains **21.7% of total variance** in Mathematics scores across students. The relationship is strongly monotonic (Spearman ρ = 0.45): every income bracket step up corresponds to a measurable score increase. The gap between the lowest and highest income brackets exceeds the public/private school gap in absolute points.

### 3. Racial Disparities — **Significant but partially mediated (η² = 0.070)**

Race explains 7.0% of score variance. White students score 69.5 points above Black students on average (579.2 vs 509.7). Tukey HSD post-hoc tests confirm all pairwise comparisons between White/Asian and Black/Brown/Indigenous are statistically significant. A large portion of this gap is mediated by income and school type — racial inequality in ENEM is partly a proxy for deeper socioeconomic stratification.

### 4. Municipal Regression — **R² = 0.70 (413 municipalities)**

A multivariate OLS model with four municipal-level socioeconomic proxies (% private school, mean income rank, % White/Asian, log candidate count) explains **70% of variance** in mean municipal Mathematics scores. Income rank is the dominant predictor; private school percentage retains independent significance after income is controlled, confirming that school quality matters beyond family wealth.

### 5. North/Northeast vs South/Southeast — **50.8-point gap (Cohen's d = 0.45)**

The South+Southeast region outperforms the North+Northeast by 50.8 points in Mathematics (571.0 vs 520.2, p < 0.001, Cohen's d = 0.45 — medium effect). Across 27 states, the range spans 94.6 points (MG: 582.8 → AM: 488.2). This geographic gradient closely tracks the regional distribution of income rank and private school access.

---

## Selected Visualizations

**Score distributions by school type (violin plot)**

![Public vs Private](https://raw.githubusercontent.com/MatheusSRLP/enem-inequality-analysis/main/outputs/figures/02_violin_public_private.png)

**Mean Math score by family income bracket**

![Income vs Score](https://raw.githubusercontent.com/MatheusSRLP/enem-inequality-analysis/main/outputs/figures/02_income_math_scores.png)

**State-level score × mean income rank (bubble chart)**

![State Income vs Score](https://raw.githubusercontent.com/MatheusSRLP/enem-inequality-analysis/main/outputs/figures/04_state_income_vs_score.png)

---

## How to Reproduce

```bash
# 1. Clone the repository
git clone https://github.com/MatheusSRLP/enem-inequality-analysis.git
cd enem-inequality-analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download ENEM 2022 microdata from INEP and place it here:
#    data/raw/enem/microdados_enem_2022.zip

# 4. Run tests
pytest tests/

# 5. Execute notebooks (or open in Jupyter)
python -m nbconvert --to notebook --execute --output-dir notebooks/ \
    notebooks/01_data_exploration.ipynb \
    notebooks/02_statistical_analysis.ipynb \
    notebooks/03_regression_modeling.ipynb \
    notebooks/04_geographic_analysis.ipynb
```

> All notebooks were developed and tested on Python 3.14.4 / Windows 11.  
> Execution time: ~5–10 min per notebook on a standard laptop (notebooks use 5–50% samples for speed).

---

## Repository Structure

```
enem-inequality-analysis/
├── data/
│   ├── raw/enem/          # microdata ZIP (not committed — download from INEP)
│   ├── processed/         # cleaned intermediate files
│   └── external/          # shapefiles (reserved for future use)
├── notebooks/
│   ├── 01_data_exploration.ipynb       # EDA — distributions, missing values, profile
│   ├── 02_statistical_analysis.ipynb   # hypothesis tests + effect sizes
│   ├── 03_regression_modeling.ipynb    # municipal OLS regression
│   └── 04_geographic_analysis.ipynb    # state/region geographic analysis
├── src/
│   ├── data/
│   │   ├── loader.py      # reads ZIP directly without extracting
│   │   └── cleaner.py     # cleaning pipeline with logging
│   ├── analysis/
│   │   ├── descriptive.py # summary statistics
│   │   ├── hypothesis.py  # Welch t-test, ANOVA, Tukey HSD, Cohen's d, η²
│   │   └── regression.py  # OLS, VIF, model comparison, coefficient tables
│   └── visualization/
│       ├── plots.py       # reusable chart functions
│       └── maps.py        # state/region aggregation and geographic helpers
├── outputs/
│   ├── figures/           # 24 publication-quality charts (PNG, 300 DPI)
│   └── reports/           # exported tables (CSV)
├── tests/
│   └── test_cleaner.py    # 4 unit tests for the cleaning pipeline
├── requirements.txt
└── CLAUDE.md              # project context and coding standards
```

---

## Technologies

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.0-150458?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-2.4-013243?logo=numpy)
![SciPy](https://img.shields.io/badge/SciPy-1.17-8CAAE6?logo=scipy)
![statsmodels](https://img.shields.io/badge/statsmodels-0.14-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikit-learn)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.10-11557c)
![seaborn](https://img.shields.io/badge/seaborn-0.13-4c72b0)
![Jupyter](https://img.shields.io/badge/Jupyter-1.0-F37626?logo=jupyter)

---

## Author

**Matheus** — Statistics student (5th semester), with experience in AI automation, Python, SQL, and real-world data projects.

- GitHub: [@MatheusSRLP](https://github.com/MatheusSRLP)
- Email: matheus.roratos@gmail.com
