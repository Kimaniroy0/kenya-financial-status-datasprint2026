# 🇰🇪 Predicting Financial Outcomes in Kenya
### DataSprint 2026 — Strathmore Data Community × iLab Africa

> *One Week. Real Data. Real Impact.*

**Author:** Roy Kimani (@Kimaniroy0)  
**Competition:** SDC DataSprint 2026  
**Dataset:** 2024 FinAccess Household Survey — 20,871 Kenyan adults across all 47 counties  
**Task:** Multiclass classification — predict whether a person's financial situation has *Improved*, *Stayed the same*, or *Worsened*

---

## 📌 Table of Contents

1. [Background & Problem Statement](#background--problem-statement)
2. [Repository Structure](#repository-structure)
3. [Dataset](#dataset)
4. [Tools & Libraries](#tools--libraries)
5. [Methodology](#methodology)
6. [Key EDA Findings](#key-eda-findings)
7. [Modelling](#modelling)
8. [Results](#results)
9. [Key Drivers of Financial Status](#key-drivers-of-financial-status)
10. [Recommendations](#recommendations)
11. [Challenges & How I Addressed Them](#challenges--how-i-addressed-them)
12. [How to Run](#how-to-run)

---

## Background & Problem Statement

Kenya has made significant progress in financial inclusion over the past decade — mobile money has transformed how millions save, borrow, and transact. But the 2024 FinAccess Household Survey tells a harder story: **9.9% of Kenyan adults remain fully excluded from financial services**, and more strikingly, **52.6% of those surveyed said their financial situation had worsened** compared to the previous year.

This project uses machine learning to answer a simple but urgent question:

> **Which factors most strongly predict financial deterioration among Kenyan adults — and what should policymakers, banks, and NGOs do about it?**

The model predicts one of three outcomes for each individual:

| Class | Meaning | Share of Dataset |
|-------|---------|-----------------|
| **Worsened** | Financial situation deteriorated vs. last year | 52.6% |
| **Stayed the same** | No significant change | 26.9% |
| **Improved** | Financial situation improved vs. last year | 20.5% |

---

## Repository Structure

```
kenya-financial-status-datasprint2026/
│
├── notebooks/
│   └── DataSprint2026_Notebook.ipynb      # Full pipeline: EDA → Modelling → Interpretation
│
├── visualisations/
│   ├── chart1_target_distribution.png     # Class imbalance overview
│   ├── chart2_shock_vs_status.png         # Financial shocks vs financial status
│   ├── chart3_education_vs_status.png     # Education level breakdown
│   ├── chart4_income_distribution.png     # Income distributions by class
│   ├── chart5_location_gender.png         # Urban/Rural and Gender breakdown
│   ├── chart6_literacy_vs_status.png      # Financial literacy vs outcome
│   ├── chart7_confusion_matrix.png        # Model confusion matrix
│   └── chart8_feature_importance.png      # Top 15 feature importances
│
├── presentation/
│   └── DataSprint2026_Presentation.pptx   # 7-slide deck
│
├── data/
│   └── finaccess2024_datasprint.xlsx      # Raw dataset (or link to Kaggle below)
│
└── README.md
```

> **Dataset on Kaggle:** https://www.kaggle.com/datasets/davidpbriggs/kenya-finaccess-household-survey-2024

---

## Dataset

The dataset was curated by iLab Africa (Kevin Obote) from the **2024 FinAccess Household Survey** — the most comprehensive financial inclusion survey in Kenya, published in December 2024 by the Central Bank of Kenya, KNBS, and FSD Kenya.

- **20,871 respondents** across all **47 counties**
- **28 columns** covering demographics, livelihood, mobile/digital access, financial behaviour, and financial health
- **1 target variable:** `financial_status`

| Category | Columns |
|----------|---------|
| Demographics | county, location_type, Sex, Age, household_size, education_level, marital_status, has_disability |
| Livelihood | monthly_income, experienced_shock |
| Mobile & Digital | mobile_ownership_1, mobile_money_access, barriers_mobile_money |
| Financial Behaviour | Savings_formal, Savings_informal, Loan_formal, Loan_informal, defaulted, formal_service_use, barriers_bank, prodsum1 |
| Financial Health | fl_score, nfhi_11, nfhi_12, nfhi_13, accessto_13k_1month, not_difficult |

### Missing Values

| Column | Missing % | Treatment |
|--------|-----------|-----------|
| `barriers_bank` | 27.5% | These are respondents who **have** a bank account — no barrier applies. Filled with `'No barrier'` before encoding. |
| `monthly_income` | ~0% | Pre-imputed with median in the curated dataset. No action needed. |

---

## Tools & Libraries

| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| pandas | Data loading, cleaning, manipulation |
| NumPy | Numerical operations |
| matplotlib / seaborn | Data visualisation |
| scikit-learn | Preprocessing, modelling, evaluation |
| Jupyter Notebook | Development environment |
| Kaggle Notebooks | Cloud execution environment |

---

## Methodology

I followed the **CRISP-DM framework** as introduced in the iLab Africa orientation session.

### Step 1 — Data Cleaning

Before touching the model, I spent time understanding every column.

- **`barriers_bank`**: 5,734 missing values (27.5%). These are not random — they represent people who already have a bank account and therefore have no barrier. I filled them with `'No barrier'` rather than dropping rows or imputing with mode, which would have been misleading.
- **`education_level`**: Several entries had stray quote characters (`"Primary completed"` instead of `Primary completed`). Stripped with `.str.replace('"', '').str.strip()`.
- **`marital_status`**: A small number of rows had `Don't know` and `Refused to Answer` entries — ambiguous and uncodeable. Removed 9 rows total, bringing the dataset to **20,862 clean records**.
- **`monthly_income`**: Already pre-imputed with median. No action needed.

### Step 2 — Exploratory Data Analysis (EDA)

I visualised distributions and relationships before building any model. Key questions I asked:

- Is the target variable balanced? *(No — 52.6% Worsened)*
- Which features correlate most strongly with the target? *(county, income, education, shocks)*
- Are there unexpected patterns? *(yes — see EDA findings below)*

Eight charts are included in the notebook and the `visualisations/` folder.

### Step 3 — Feature Engineering

I created four new features to expose patterns not visible in raw columns:

```python
# Income band (Low/Mid/High) — more interpretable than raw KES values
df['income_band'] = pd.cut(df['monthly_income'],
                            bins=[0, 2500, 10000, 200001],
                            labels=['Low', 'Mid', 'High'])

# Composite financial health score (0–4)
# Combines food security, non-food spending adequacy, no debt stress, emergency fund access
df['financial_health_score'] = (
    (df['nfhi_11'] == 'Yes').astype(int) +
    (df['nfhi_12'] == 'Yes').astype(int) +
    (df['nfhi_13'] == 'Yes').astype(int) +
    (df['accessto_13k_1month'] == 'Yes').astype(int)
)

# Binary savings and loan flags
df['has_savings'] = ((df['Savings_formal'] == 'Usage') | (df['Savings_informal'] == 'Usage')).astype(int)
df['has_loan'] = ((df['Loan_formal'] == 'Usage') | (df['Loan_informal'] == 'Usage')).astype(int)
```

### Step 4 — Preprocessing

- Applied **Label Encoding** to all 25 categorical columns using `sklearn.preprocessing.LabelEncoder`
- Mapped target variable: `Worsened=0`, `Stayed the same=1`, `Improved=2`
- Split into train/test with `test_size=0.2`, `random_state=42`, `stratify=y` to preserve class distribution in both sets

### Step 5 — Modelling

Started with a simple baseline, then moved to a stronger model.

**Baseline — Logistic Regression:**
```python
lr = LogisticRegression(max_iter=500, random_state=42, class_weight='balanced')
```

**Primary Model — Random Forest Classifier:**
```python
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    class_weight='balanced',  # Critical for imbalanced data
    n_jobs=-1
)
```

The key decision was using `class_weight='balanced'` on both models. Without it, the model would simply predict *Worsened* every time and appear 52.6% accurate — which is completely useless. Balanced weights force the model to learn all three classes equally.

### Step 6 — Evaluation

Primary metric: **Weighted F1-Score** (accounts for class imbalance).

Also reported: per-class precision, recall, F1, and confusion matrix.

---

## Key EDA Findings

### 1. The target is heavily imbalanced
Over half the dataset is *Worsened*. A naive model predicting Worsened for everyone would be 52.6% "accurate" — but would fail completely on the other two classes. This is why we use Weighted F1, not accuracy.

### 2. Financial shocks are a near-certain path to worsening
Among respondents who experienced a financial shock (illness, drought, job loss, death in family), **78% reported their situation worsened** — compared to only 42% among those with no shock. This is the clearest signal in the data.

### 3. Income is a strong buffer
Respondents earning below KES 2,500/month are **3.4× more likely to report worsening** than those earning above KES 10,000/month. The income distribution of the *Improved* class is skewed significantly higher than the *Worsened* class.

### 4. Geography matters enormously
County of residence is the single strongest predictor in the model. Counties like Uasin Gishu and Elgeyo-Marakwet show relatively higher improvement rates — consistent with active agricultural development programmes in those areas. Northern counties tend to show higher worsening rates.

### 5. Financial literacy is linked to better outcomes
Respondents who answered all financial literacy questions correctly were approximately **18% less likely** to report worsening than those who answered none correctly. This held even after controlling for income level.

### 6. Education is a financial buffer — but not a guarantee
Those with tertiary education had the lowest worsening rates. However, even university graduates showed worsening at rates above 40% — suggesting macroeconomic factors (shocks, geography, income) override education alone.

---

## Modelling

### Model Comparison

| Model | Weighted F1-Score |
|-------|:-----------------:|
| Logistic Regression (baseline) | 0.489 |
| **Random Forest (primary)** | **0.524** |

### Per-Class Performance (Random Forest)

| Class | Precision | Recall | F1-Score | Support |
|-------|:---------:|:------:|:--------:|:-------:|
| Worsened | 62% | 73% | 0.67 | 2,195 |
| Stayed the same | 44% | 29% | 0.35 | 1,122 |
| Improved | 37% | 37% | 0.37 | 856 |
| **Weighted Avg** | **52%** | **54%** | **0.524** | **4,173** |

### Confusion Matrix Highlights

- ✅ 1,608 / 2,195 *Worsened* cases correctly identified (**73% recall**)
- ⚠️ 327 / 1,122 *Stayed the same* correctly identified (**29% recall**) — hardest class to predict
- 📈 313 / 856 *Improved* correctly identified (**37% recall**)

*Stayed the same* is the hardest class — it represents people in a genuinely ambiguous middle ground, and the features that distinguish them from *Worsened* are subtle.

---

## Key Drivers of Financial Status

Feature importances from the Random Forest model:

| Rank | Feature | Importance | Interpretation |
|------|---------|:----------:|----------------|
| 1 | `county` | 11.4% | Geography is destiny — outcomes vary enormously by location |
| 2 | `monthly_income` | 10.0% | Higher income = strong buffer against worsening |
| 3 | `household_size` | 7.6% | Larger households face more financial pressure |
| 4 | `prodsum1` | 6.6% | Breadth of financial product use signals resilience |
| 5 | `education_level` | 6.3% | Higher education reduces worsening risk |
| 6 | `Age` | 6.1% | Younger adults (18–25) more vulnerable; peak-earner ages more stable |
| 7 | `financial_health_score` | 4.9% | Composite of food security, debt stress, emergency access |
| 8 | `barriers_bank` | 4.5% | Bank access barriers signal structural exclusion |
| 9 | `fl_score` | 3.9% | Financial literacy predicts better decision-making |
| 10 | `marital_status` | 3.4% | Married respondents show slightly lower worsening rates |

**County + Income alone account for over 21% of the model's predictive power.**

---

## Recommendations

Based on the model's findings, here is what I would recommend to policymakers, banks, and NGOs:

### 1. 🗺️ Target interventions geographically (Government)
County is the #1 predictor. A national one-size-fits-all financial inclusion strategy will miss the people who need it most. County-level poverty mapping using FinAccess data should directly inform where resources go — credit access expansion, infrastructure, agricultural extension services.

### 2. 🛡️ Build shock-resilience into financial products (Banks & MFIs)
78% of shock-affected respondents worsened. Most low-income Kenyans have no product designed for emergencies. Banks and MFIs should develop: emergency micro-credit with no collateral requirements, crop and livestock insurance scaled to small farmers, and flexible repayment terms that automatically pause during registered shocks (drought declarations, medical emergencies).

### 3. 📈 Income graduation programmes for low earners (NGOs & Government)
The threshold is stark: below KES 2,500/month is a danger zone. NGOs running cash transfer programmes, vocational training, and market-linkage initiatives should focus on this bracket — especially women-headed large households in rural counties. The goal is not just income, but *stable* income that crosses the vulnerability threshold.

### 4. 📚 Embed financial literacy into education (Schools, CBK, NGOs)
The correlation between financial literacy and better outcomes is real and actionable. Financial literacy should be a compulsory part of secondary school curricula — not a one-day workshop, but embedded, practical content on budgeting, savings, loans, and insurance. Adult financial literacy campaigns in high-worsening counties should follow.

### 5. 🏦 Remove barriers to formal banking (Banks & CBK)
Affordability and eligibility dominate the barriers. Kenya already has M-Pesa. The next step is making formal savings and credit products accessible at that same grassroots level: tiered KYC that allows basic accounts without a national ID for everyone, zero-minimum-balance accounts, and agent banking expansion into areas without physical branches.

---

## Challenges & How I Addressed Them

This is a real-world survey dataset and it came with real-world messiness. Here's what I ran into and how I handled it:

**Challenge 1: Class imbalance**
Over half the data was *Worsened*. If I had just trained a model without addressing this, it would have learned to predict Worsened for everyone and scored 52.6% accuracy while being useless.

*Solution:* Used `class_weight='balanced'` on both models. This automatically adjusts the loss function to penalise errors on minority classes more heavily. Combined with `stratify=y` in the train/test split to ensure the class ratios were preserved in both sets.

**Challenge 2: Meaningful missing values in `barriers_bank`**
27.5% of `barriers_bank` was NaN — a large proportion. Dropping rows would have lost over 5,000 records. Imputing with mode would have introduced a false "Affordability" label for people who actually have no barrier.

*Solution:* After reading the problem brief carefully, I understood that NaN here means "this person has a bank account, so no barrier applies." I filled with the new category `'No barrier'`, which is factually accurate and actually informative for the model.

**Challenge 3: Inconsistent string formatting in `education_level`**
Values like `"Primary completed"` (with literal quote characters) and `"None "` (with trailing spaces) were showing as separate categories from `Primary completed` and `None`.

*Solution:* Applied `.str.replace('"', '').str.strip()` to clean the column before encoding.

**Challenge 4: Ambiguous marital status responses**
A small number of rows had values like `Don't know (DO NOT READ OUT)` — instructions to survey enumerators that ended up in the data.

*Solution:* Filtered these out (9 rows total). Too few to matter, but they would cause encoding issues if kept.

**Challenge 5: 'Stayed the same' is genuinely hard to predict**
The model's lowest recall is on the *Stayed the same* class (29%). This isn't a modelling failure — it's a genuine data challenge. The features that separate someone who stayed stable from someone who worsened are subtle. A person on the edge could plausibly go either way.

*Solution:* Accepted this as an honest limitation. Reported it transparently in the classification report rather than hiding it. A future improvement would be SMOTE oversampling specifically for this class, or collecting richer features about financial stability indicators over time.

---

## How to Run

**Option 1 — Kaggle (recommended, no setup needed):**
1. Go to the dataset: https://www.kaggle.com/datasets/davidpbriggs/kenya-finaccess-household-survey-2024
2. Click `New Notebook`
3. Upload `DataSprint2026_Notebook.ipynb`
4. Run all cells

**Option 2 — Local:**

```bash
# Clone the repo
git clone https://github.com/Kimaniroy0/kenya-financial-status-datasprint2026.git
cd kenya-financial-status-datasprint2026

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl jupyter

# Launch notebook
jupyter notebook notebooks/DataSprint2026_Notebook.ipynb
```

Make sure the dataset file `finaccess2024_datasprint.xlsx` is in the same directory as the notebook, or update the path in the first code cell.

---

## Acknowledgements

- **iLab Africa** (Kevin Obote) — for curating the dataset and running the orientation session
- **Strathmore Data Community** (Philip Tait) — for organising DataSprint 2026
- **Central Bank of Kenya, KNBS, FSD Kenya** — for conducting and publishing the 2024 FinAccess Household Survey
- Full FinAccess report and data manual: https://finaccess.knbs.or.ke/reports-and-datasets

---

*Learn. Build. Launch. — Strathmore Data Community, 2026*
