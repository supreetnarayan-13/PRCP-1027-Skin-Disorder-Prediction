# Data Science Project: Skin Disorder Prediction (PRCP-1027)

**Domain:** Healthcare | **Tools:** Python, pandas, scikit-learn, Jupyter

## Problem
Predict which of 6 erythemato-squamous skin diseases a patient has (psoriasis, seborrheic dermatitis, lichen planus, pityriasis rosea, chronic dermatitis, pityriasis rubra pilaris) from clinical and histopathological findings, compare models, and suggest how doctors can identify the disease earlier.

## Dataset
366 patients, 34 findings: 11 clinical and 22 histopathological findings graded 0–3, plus Age. No duplicate rows; only Age has missing values (8 patients). The diseases range from 112 patients (psoriasis) to 20 (pityriasis rubra pilaris), so macro-F1 is the main metric.

## Approach
1. **Data analysis:** class balance, grade distribution of each finding, average profile of each disease, Age by disease, correlated findings, mutual information, PCA
2. **Preprocessing:** median imputation of Age and standardisation inside the pipeline (no leakage); dropping the patients with missing Age changed random-forest macro-F1 only from 0.9665 to 0.9684
3. **Evaluation design:** a stratified 25% test set (92 patients) kept aside and used once; all models compared with nested repeated cross-validation (inner 3-fold tuning, outer 5-fold × 3 repeats) on the 274 training patients
4. **Final test:** the selected model evaluated once, with 95% bootstrap confidence intervals

## Models compared
Dummy baseline, Logistic Regression, KNN, SVM (RBF), Decision Tree, Random Forest, Gradient Boosting, Neural Network (MLP), each with a small tuning grid.

## Results
| Model (nested CV, training data) | Macro-F1 | Accuracy |
|---|---|---|
| **Logistic Regression** | **0.975 ± 0.020** | 0.978 |
| SVM (RBF) | 0.974 ± 0.023 | 0.977 |
| Random Forest | 0.969 ± 0.030 | 0.976 |
| Neural Net (MLP) | 0.966 ± 0.026 | 0.970 |
| KNN | 0.962 ± 0.024 | 0.965 |
| Gradient Boosting | 0.953 ± 0.036 | 0.961 |
| Decision Tree | 0.925 ± 0.035 | 0.939 |
| Dummy baseline | 0.078 ± 0.001 | 0.307 |

**Test set (92 patients, used once):** accuracy 0.967 (95% CI 0.924–1.000), macro-F1 0.966 (95% CI 0.921–1.000). Three patients were misclassified (two seborrheic dermatitis and one lichen planus, all predicted as pityriasis rosea).

## Early identification
- Clinical findings + age only: macro-F1 0.864. With histopathological findings added: 0.970.
- Performance rose steadily with the number of findings (0.43 with 5, 0.74 with 10, 0.83 with 15) and reached the full level at about 25, so no very short checklist was enough.
- Predictions with at least 80% confidence were 98.9% accurate (88 patients); the 4 lower-confidence cases are natural candidates for biopsy or specialist review.

## Conclusion
Logistic Regression is recommended for production: it scored highest, is simple to interpret and is very fast. SVM (RBF) is an equally good alternative (practically tied). The model is a decision-support aid and does not replace biopsy or clinical judgement.

## Limitations
Small single-source dataset, wide test intervals, no external validation, and findings are expert gradings that may vary between doctors.

## Files
- `PRCP-1027-SkinDisorder.ipynb`: full analysis, model comparison, challenges report, suggestions and conclusion
- `skin_disease_model.joblib`: saved final model

## How to run
```bash
pip install pandas numpy scikit-learn seaborn matplotlib joblib jupyter
jupyter notebook
```
Put the dermatology CSV in the same folder as the notebook, then run all cells.

## Author
Supreet Narayan V
