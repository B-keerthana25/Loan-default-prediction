# Loan Default Prediction

A weekend project where I tried to predict loan defaults — and ended up learning more about target leakage than about modeling. The story of finding (and fixing) two layers of leakage in a public dataset is the real heart of this project.

---

## What this project is about

I wanted to build a credit risk model on a real-world dataset to practice the full data science workflow: cleaning, EDA, modeling, evaluation. I picked a Kaggle lending dataset with about 148,000 loans and 34 features.

What I expected: a typical "build a model, get an AUC, write it up" project.

What actually happened: my first XGBoost hit 0.88 AUC, which felt suspiciously high. Investigating it turned into the most valuable part of the whole project.

---

## The story (TL;DR)

I found that **one credit bureau code (`credit_type=EQUI`) was assigned to 15,297 of 15,298 defaulted loans** and almost no non-defaulted ones. The model wasn't predicting default; it was reading a label hiding in the data.

After dropping that, my model was *still* surprisingly strong. Looking deeper, **the missingness patterns themselves were carrying ~74% of the model's signal** — defaulted loans had information stripped out during dataset assembly, so "is this row missing values?" became a near-perfect proxy for "did this loan default?"

I removed both layers of leakage and rebuilt the model. The honest version uses 39 legitimate features and reaches **0.87 AUC** — driven by intuitive predictors like debt-to-income ratio, loan purpose, and credit worthiness.

The headline AUC barely changed (0.88 → 0.87), but the model went from "riding on data artifacts" to "actually learning credit risk."

---

## Results

| | First model (had leakage) | Final model (honest) |
|---|---|---|
| AUC | 0.8806 | **0.8671** |
| F1 | 0.7141 | **0.6880** |
| Recall | 0.6969 | **0.7106** |
| Precision | 0.7321 | **0.6668** |

The final model catches about 71% of defaults — meaningful for a real lending application where missed defaults are the costlier mistake.

### What the model actually relies on

| Rank | Feature | Importance |
|---|---|---|
| 1 | Debt-to-Income Ratio (`dtir1`) | 12.9% |
| 2 | Lump-sum payment indicator | 12.8% |
| 3 | Loan purpose category | 8.2% |
| 4 | Negative amortization indicator | 7.9% |
| 5 | Application submission channel | 6.9% |

Importance is spread across many features rather than concentrated in one — which is what a healthy model looks like.

---

## Tools used

Python · pandas · numpy · matplotlib · seaborn · scikit-learn · XGBoost · Google Colab · Kaggle API

---

## What's in this repo
The notebook walks through everything: data loading via Kaggle API, EDA, cleaning decisions (with reasoning), model comparison across logistic regression, random forest, and XGBoost, the leakage investigation, and final evaluation.

---

## Running it yourself

1. Open the notebook in Google Colab (or Jupyter)
2. You'll need a Kaggle API token (`kaggle.json` from kaggle.com → Settings → API)
3. Run cells top to bottom — the notebook handles the rest

Dataset: [Loan Default Dataset on Kaggle](https://www.kaggle.com/datasets/yasserh/loan-default-dataset)

---

## Things I'd flag if I were reviewing this myself

A few honest caveats worth mentioning:

- The `Credit_Score` column has a uniform distribution from 500–900, which doesn't match how real FICO scores look (bell-shaped around 670). It's likely synthetic. Combined with near-zero predictive power, I treated it as a red flag rather than a signal.
- The dataset's 24.6% default rate is much higher than real-world mortgage defaults (1–5%), suggesting this is either a subprime sample or rebalanced for ML purposes. The model's performance numbers don't directly translate to production lending.
- I used median imputation with missingness flags rather than fancier methods like KNN or MICE imputation. For this project, the simpler approach was defensible and the bottleneck was data quality, not imputation sophistication.

---

## What I took away from this

A few things stuck with me:

1. A high AUC isn't proof of a good model. Always check feature importance distribution.
2. "Public dataset" doesn't mean "clean dataset." Investigation pays off.
3. Knowing *why* a model works is as valuable as the metrics themselves.
4. An honest 0.87 AUC tells a much more compelling story than an inflated 0.88.
