# Who is employed? Classifying recorded employment status in Egypt

Course project D.8 (*Predictive Model for a Local Problem*) - Artificial Intelligence (EED470 & CSA 311), Dr. Nermin Salem
Team: Moaz Mohamed (20222591), Abdullah Monzer (20221995), Mohamed Hossam (20222317)

Roles: Moaz Mohamed - team leader, project lead & integrator · Abdullah Monzer - modelling & algorithms lead · Mohamed Hossam - data, testing & evaluation lead

We classify whether a respondent of the **2015 Afrobarometer survey of Egypt** (n = 1,189) was in paid work. We build 32 meaningful features, implement **logistic regression (gradient descent)** and a **CART decision tree** from scratch, compare 4 models with a baseline, and audit errors and fairness. **Educational project - not a tool for decisions about people.**

## Results (test set, n = 179, selected model: random forest)
| Accuracy | Macro-F1 | ROC-AUC | Baseline accuracy |
|---|---|---|---|
| 0.788 (0.73-0.85) | 0.785 | 0.881 | 0.536 |

Recall is 0.99 for men but 0.40 for women. Two mitigation strategies close most of this gap, at a cost of about 9 points of accuracy.

## Run it
Run everything in **Google Colab**:
1. Open colab.research.google.com, choose File -> Upload notebook, and pick `Employment_Egypt_Colab.ipynb`.
2. Choose Runtime -> Run all.
3. When the first cell shows **Choose Files**, select the two files in `data/`.

The notebook runs the tests, trains and compares the models, saves the figures and tables, and opens the live demo.

## Layout
```
empml/        config.py, data.py (cleaning + features), scratch.py (OUR algorithms), evaluation.py, experiment.py, plots.py
tests/        unit tests (gradient check, our models = scikit-learn, data, metrics)
data/         Afrobarometer R6 Egypt 2015 data file + codebook labels
outputs/      figures, tables, results.json (generated)
scripts/      demo_app.py (Gradio demo), record_demo.js (screen recording helper)
docs/         report, slides, demo video, contribution statements
Employment_Egypt_Colab.ipynb   the full project as one notebook
```

## Implemented by us vs. libraries
* **Ours (NumPy):** `LogisticRegressionGD`, `DecisionTreeCART`, feature engineering, metrics, bootstrap intervals, group metrics, equal-opportunity thresholds.
* **Libraries:** scikit-learn (Pipeline, imputer, scaler, GridSearchCV, k-NN, random forest, ROC-AUC), pandas, matplotlib.

## Data
Afrobarometer Round 6, Egypt 2015, ICPSR 36682, doi:10.3886/ICPSR36682.v1. Check the terms of use before publishing the data in a public repository.

## AI assistance
Claude (Anthropic) was used as a coding and writing assistant. See the AI disclosure in the final report.
