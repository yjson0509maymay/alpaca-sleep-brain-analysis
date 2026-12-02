# 🦙 Alpa-Ca — Sleep Disorders and Neurodegenerative Disease Risk Analysis

[한국어 README](README.ko.md)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-006400?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

A project that analyzes **National Health Insurance Service (NHIS) treatment history data** to establish the association between **sleep disorders (G47) and neurodegenerative diseases (Parkinson's and Alzheimer's disease)**, and uses the resulting machine learning model to predict a user's brain-health risk from their sleep symptoms.

Deployed demo: https://alpaca-sleep-brain-analysis.streamlit.app/ (Korean UI; may need a moment to wake up if idle)

> This is primarily a **data-analysis project**. The core is the analysis pipeline from EDA → statistical testing → machine learning modeling; the Streamlit web app demonstrates the analysis results as a service.

---

## 📌 Project Overview

The project starts from the hypothesis that sleep disorders may be more than a lifestyle inconvenience — they could be an **early signal of neurodegenerative disease**.
Using large-scale public health insurance data, it statistically verifies the relationship between a sleep-disorder diagnosis history and a Parkinson's/Alzheimer's diagnosis, then turns that into a predictive model implemented as a self-screening service anyone can use.

- **Data used**: National Health Insurance Service treatment history data (2023)
- **Diseases analyzed**: 7 sleep-disorder subtypes (G470-G479), Parkinson's disease (G20), Alzheimer's disease (G30)
- **Goal**: screen for neurodegenerative-disease risk groups from sleep-symptom patterns

---

## 🗂️ File Structure

| File/folder | Description |
|------|------|
| `data_analysis.py` | **Main data-analysis code** — the full EDA, statistical testing, and ML modeling pipeline |
| `train_model.py` | Trains and saves the final XGBoost model (`xgboost_sleep_model.pkl`) used by the web app |
| `app.py` | Streamlit web app — predicts and visualizes risk in real time using the trained model |
| `make_data.py` | Builds the `risk_table.csv`/`overall_table.csv` precomputed lookup tables from the analysis results |
| [docs/project_proposal.pdf](docs/project_proposal.pdf) | Project proposal and execution plan |
| [docs/세미프로젝트1_발표문서_1팀_알파카.pdf](<docs/세미프로젝트1_발표문서_1팀_알파카.pdf>), [.pptx](<docs/세미프로젝트1_발표문서_1팀_알파카.pptx>) | Final analysis/prediction-model report and presentation slides (filenames are in Korean; content is the final report and slide deck) |

> ⚠️ The raw source data (`국민건강보험공단_진료내역정보_2023.CSV`, NHIS treatment history) is **not** included in the repository for privacy and size reasons (see "How to Run" below). The trained model file (`xgboost_sleep_model.pkl`), the precomputed aggregate tables (`risk_table.csv`, `overall_table.csv`), and the logo images **are** included — they contain only aggregated statistics or a trained artifact, not identifiable patient-level records.

---

## 🔬 1. Data Analysis (`data_analysis.py`) — main component

### Preprocessing
- **Code → label mapping**: converts sex/age-group/region/form/department codes into human-readable values
- Missing-value handling (identifies the NHIS data manual's missing codes, `ZZ`, `-`)
- Derives diagnosis-flag variables for sleep disorders (G47 subcodes) and the target diseases (Parkinson's, Alzheimer's)

### Exploratory Data Analysis (EDA)
- Distribution analysis of categorical variables (sex, age group, region, department)
- Descriptive statistics for numeric variables — including coefficient of variation (CV), skewness, kurtosis
- Group-wise descriptive summary tables via `TableOne`
- `matplotlib`/`seaborn`-based visualization (bar charts, pie charts, heatmaps, etc.)

### Statistical Testing
- **Chi-square test** (`chi2_contingency`) — independence testing between categorical variables
- **Mann-Whitney U / Kruskal-Wallis** — nonparametric between-group difference testing
- Normality testing (`shapiro`, `normaltest`)

### Machine Learning Modeling
- **Models**: Random Forest, XGBoost, LightGBM, EasyEnsemble
- **Class-imbalance handling** (the patient group is only ~0.7% of the total — severe imbalance):
  - `SMOTE` oversampling
  - `class_weight` / `scale_pos_weight` weighting
  - `EasyEnsemble` (splits the majority class and ensembles across several models)
- **Validation**: 5-fold stratified cross-validation
- **Threshold optimization**: derives the optimal classification threshold via Youden's index
- **Metrics**: Accuracy, Precision, **Recall**, F1-score, **AUC** (given the nature of medical data, interpretation centers on Recall/AUC)
- Visualizes the confusion matrix, ROC curve, and feature importance

---

## 🖥️ 2. Streamlit Web App (`app.py`)

Implements the trained model as a self-screening service anyone can use.

- **3-page routing**: Home / Predict / Statistics (session-state based)
- **Prediction flow (4 steps)**: enter user info → check sleep symptoms → analysis loading → result report
- Loads the trained model (`.pkl`) with `joblib` for real-time risk prediction
- **Risk grading**: Normal / Caution / Warning / Danger (reflecting the model's optimal threshold)
- Risk visualized with `Plotly` gauge charts and bar charts
- Tailored **action guides** per sleep-disorder type (immediate action / long-term management)
  - Based on recognized clinical guidelines (AASM, ICSD-3, Korean Sleep Research Society)
- Statistics page: compares neurological-disease-associated risk across sleep-disorder types

---

## 🛠️ Tech Stack

| Category | Libraries |
|------|-----------|
| Data processing | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn`, `plotly` |
| Statistical analysis | `scipy`, `statsmodels`, `tableone` |
| Machine learning | `scikit-learn`, `xgboost`, `lightgbm`, `imbalanced-learn` |
| Web service | `streamlit`, `joblib` |

---

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels tableone \
            scikit-learn xgboost lightgbm imbalanced-learn streamlit plotly joblib
```

### 2. Run the data analysis
1. Download the NHIS treatment history CSV and place it under `data/` in the project folder.
2. Run `data_analysis.py`:
```bash
python data_analysis.py
```
> The data can be obtained from the [Public Data Portal](https://www.data.go.kr) or the National Health Insurance Service.

### 3. Run the web app
The following files must exist in the same folder to run the Streamlit app — all of them are already included in this repository, so a plain clone is enough:
- Trained model file: `xgboost_sleep_model.pkl`
- Aggregate tables: `risk_table.csv`, `overall_table.csv`
- Web app logo images: `alpacalogo.png`, `ggamlogo.png`

```bash
streamlit run app.py
```

---

## ⚠️ Notes

- This project is an analysis for learning purposes and **does not substitute for medical diagnosis**.
- Some sleep-disorder subtypes have few patients, so their risk figures can fluctuate widely — interpret them alongside the patient count.
- The results reflect statistical tendencies from public data; if symptoms persist, consult a specialist.
