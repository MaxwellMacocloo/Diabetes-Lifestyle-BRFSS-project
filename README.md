# Lifestyle and Diabetes in U.S. Adults: Epidemiology and Classification on the 2015 BRFSS

**Author:** Maxwell Kwesi Mac-Ocloo

This project looks at how lifestyle relates to **diabetes and prediabetes** in U.S. adults, using **229,474 respondents** to the CDC's 2015
Behavioral Risk Factor Surveillance System (BRFSS). It combines:

1. **Exploratory data analysis** of 21 survey indicators covering lifestyle, clinical history, health status and demographics.
2. **Risk-factor epidemiology:** adjusted odds ratios, a healthy-behaviour score, a test of whether exercise works differently for obese people, and population attributable fractions.
3. **Classification modelling:** nine classifiers, evaluated in ways suited to imbalanced data (ROC-AUC and PR-AUC from probabilities, tuned decision thresholds, calibration).

📄 **Paper (7 pages, two-column):** [`report/Diabetes_Lifestyle_Paper.pdf`](report/Diabetes_Lifestyle_Paper.pdf)
📄 **Project report (13 pages):** [`report/Diabetes_Lifestyle_Report.pdf`](report/Diabetes_Lifestyle_Report.pdf)

---

## Key findings

| | Finding |
|---|---|
| ⚖️ **Obesity** | Diabetes prevalence rises from **6.6%** at a normal BMI to **33.6%** at BMI ≥ 40. After adjusting for age, sex, income and education, the odds are **7.6×** higher at BMI ≥ 40. About **37.5%** of cases are attributable to obesity. |
| 🏃 **Physical activity** | Associated with **20% lower odds** (adjusted OR 0.80), with the same effect for obese and non-obese people. Prevalence is 21.2% among active obese adults vs 30.0% among inactive obese adults. About **8.6%** of cases are attributable to inactivity. |
| 🥦 **Diet and smoking** | Weak after adjustment: fruit 0.97, vegetables 0.96, ever smoked 1.09. |
| ✅ **Healthy behaviours add up** | Four healthy behaviours vs none: **31% lower odds**. Risk ranges from **4%** (all four behaviours, normal BMI) to **42%** (none, BMI ≥ 40). |
| 🍷 **Alcohol paradox** | Heavy drinkers appear to have lower risk (OR 0.44). This is most likely reverse causation: people diagnosed with diabetes tend to cut down. |
| 🤖 **Prediction** | Tuned, class-weighted XGBoost reaches **ROC-AUC 0.815** and **PR-AUC 0.433**. Logistic regression is close behind at **0.807**. |
| ⚠️ **Default threshold** | With the standard 0.5 threshold, models are 85% accurate (the same as always predicting "no diabetes") but catch only **15–17%** of cases. A tuned threshold or class weighting raises this to **78%**. |
| 🔎 **Lifestyle alone** | Lifestyle features on their own give AUC **0.69**. The strongest predictors are general health, BMI, age, blood pressure and cholesterol. |

<p align="center"><img src="assets/forest_plot.png" width="55%" alt="Adjusted odds ratios"></p>

![Healthy-behaviour score and BMI](assets/lifestyle_score.png)

### Model performance (test set, n = 57,369, prevalence 15.4%)

| Model | Accuracy | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| **XGBoost (tuned, class-weighted)** | 0.713 | **0.777** | **0.454** | **0.815** | **0.433** |
| Gradient Boosting | 0.852 | 0.160 | 0.249 | 0.814 | 0.430 |
| XGBoost (default) | 0.851 | 0.168 | 0.257 | 0.810 | 0.418 |
| Logistic Regression | 0.849 | 0.147 | 0.231 | 0.807 | 0.404 |
| Logistic Regression (class-weighted) | 0.718 | 0.750 | 0.450 | 0.807 | 0.403 |
| Random Forest | 0.842 | 0.167 | 0.246 | 0.774 | 0.352 |
| SVM (RBF, trained on 30k rows) | 0.846 | 0.000 | 0.001 | 0.725 | 0.370 |
| KNN (k = 5) | 0.831 | 0.202 | 0.269 | 0.703 | 0.280 |
| Decision Tree | 0.772 | 0.320 | 0.302 | 0.587 | 0.196 |

![ROC and PR curves](assets/roc_pr.png)
![Feature groups and importance](assets/feature_importance.png)

## Dataset

The data are the 2015 BRFSS diabetes health-indicator extract (`diabetes_binary_health_indicators_BRFSS2015.csv`): 253,680 rows, 21 features and no missing values.
It is available on Kaggle as the *Diabetes Health Indicators Dataset* (A. Teboul), derived from the CDC's [BRFSS 2015](https://www.cdc.gov/brfss/annual_data/annual_2015.html) survey.

- **Target:** `Diabetes_binary`, where 1 means diabetes **or** prediabetes and 0 means neither.
- **Lifestyle:** BMI, Smoker, PhysActivity, Fruits, Veggies, HvyAlcoholConsump
- **Clinical:** HighBP, HighChol, CholCheck, Stroke, HeartDiseaseorAttack, DiffWalk
- **Health status and access:** GenHlth, MentHlth, PhysHlth, AnyHealthcare, NoDocbcCost
- **Demographics:** Sex, Age (13 groups), Education (6 levels), Income (8 bands)

The notebook removes 24,206 exact duplicate rows, leaving 229,474. Note that these rows are mostly healthy respondents (only 1.0% have diabetes) who happen to give identical answers.
The analysis is repeated with the duplicates kept, and the conclusions don't change.

## Repository structure

```
.
├── ED_FE.ipynb                                    # EDA, feature preparation and baseline classifiers
├── diabetes_binary_health_indicators_BRFSS2015.csv
├── assets/                                        # PNG figures for this README
├── report/
│   ├── common.py            # data loading, feature groups, plot style
│   ├── epidemiology.py      # prevalence, nested logistic regressions, behaviour score, interaction, PAF
│   ├── modeling.py          # 9 classifiers, thresholds, calibration, feature sets, importance, CV, sensitivity
│   ├── results_epi.json     # all epidemiological estimates
│   ├── results_ml.json      # all model metrics
│   ├── figures/             # figures (PDF)
│   ├── Diabetes_Lifestyle_Paper.tex / .pdf
│   └── Diabetes_Lifestyle_Report.tex / .pdf
├── requirements.txt
└── README.md
```

## How to reproduce

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook ED_FE.ipynb         # original notebook

cd report
python epidemiology.py               # about 1 minute  -> results_epi.json, figures/e*.pdf
python modeling.py                   # about 10 minutes -> results_ml.json, figures/m*.pdf

# Compile the PDFs (any LaTeX distribution, or https://tectonic-typesetting.github.io)
tectonic Diabetes_Lifestyle_Paper.tex
tectonic Diabetes_Lifestyle_Report.tex
```

Random seeds: train/test split `42` (75/25, the same as the notebook), models `42`, bootstrap `0`.

## Notes on the notebook

The analysis scripts fix several issues in `ED_FE.ipynb`:

- ROC-AUC was computed from 0/1 predictions (`roc_auc_score(y, y_pred)`), giving about 0.56. Computed from `predict_proba`, it is 0.81.
- A standard SVM (`SVC`) on 172k rows does not finish in reasonable time, so the scripts train it on a 30k-row subsample. KNN results are now reported too.
- Logistic regression stopped before converging (`ConvergenceWarning`). Fixed with `max_iter=2000`.
- Cell 34 raises `TypeError: 'DataFrame' object is not callable`.
- Decision Tree and Random Forest had no random seed (results changed between runs) and fully grown trees over-fit (training AUC 1.000).

## Limitations

- The survey is cross-sectional, so the associations can't be read as causes, and reverse causation is likely for alcohol.
- All data are self-reported, and people with undiagnosed diabetes are counted as non-cases.
- The extract has no survey weights, so the percentages describe the sample, not the U.S. population.
- Diabetes and prediabetes are combined into one outcome. The three-class file (`diabetes_012_...`) could separate them.

## References

- Centers for Disease Control and Prevention. *Behavioral Risk Factor Surveillance System Survey Data, 2015.*
- Knowler W.C. et al. (2002). Reduction in the incidence of type 2 diabetes with lifestyle intervention or metformin. *NEJM*, 346(6), 393–403.
- Xie Z. et al. (2019). Building risk prediction models for type 2 diabetes using machine learning techniques. *Prev. Chronic Dis.*, 16, 190109.
- Saito T. & Rehmsmeier M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432.
- Chen T. & Guestrin C. (2016). XGBoost: a scalable tree boosting system. *KDD '16*, 785–794.
