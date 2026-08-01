# Customer Churn Prediction with a Tuned Neural Network

**AI/ML Internship — Week 3 Graded Assignment 03**

An end-to-end deep learning project that predicts customer churn for a telecom
provider using a Keras neural network, improved through model tuning.

## Dataset

**Telco Customer Churn** — [Kaggle: blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

- 7,043 customers, 21 columns
- Features: demographics, account info (tenure, contract type), subscribed
  services, monthly/total charges
- Target: `Churn` (Yes/No)

## Project Structure

```
├── Assignment3_Adeel_Jameel.ipynb       # Full notebook, fully executed with outputs
├── best_churn_model.keras     # Saved best-performing model
└── README.md
```

## Workflow

1. **Load, Explore & Clean**
   - Fixed `TotalCharges` (stored as text with 11 blank entries, all
     corresponding to customers with 0 tenure) by coercing to numeric and
     filling with `MonthlyCharges × tenure`
   - Confirmed churn is imbalanced: ~73.5% No / ~26.5% Yes
   - Visualized churn against contract type and tenure

2. **Preprocessing**
   - Label-encoded binary columns, one-hot encoded nominal multi-category
     columns
   - Scaled numeric features with `StandardScaler` (fit on train only)
   - Stratified 80/20 train/test split

3. **Baseline Model**
   - Keras Sequential network, 2 hidden Dense layers (32 → 16)
   - Test accuracy: **78.2%**

4. **Tuned Model**
   - Added Dropout, Batch Normalization, L2 regularization, and Early Stopping
   - Test accuracy: **79.5%**

5. **Evaluation**
   - Precision, recall, F1-score, and confusion matrix on the best model
   - Discussion of why accuracy alone is misleading given class imbalance

6. **Save & Predict**
   - Model saved via `model.save()` as `best_churn_model.keras`
   - `predict_churn()` function loads the model and scores new, hypothetical
     customer records

7. **Short Answer**
   - CNN vs. RNN use cases discussed in the closing markdown cell

## Results Summary

| Model    | Test Accuracy | Test Loss |
|----------|:-------------:|:---------:|
| Baseline | 0.782         | 0.443     |
| Tuned    | 0.795         | 0.457     |

**Best model (Tuned) — churn class metrics:**

| Metric    | Score |
|-----------|:-----:|
| Precision | 0.65  |
| Recall    | 0.51  |
| F1-score  | 0.57  |

## How to Run

1. Clone the repo and open `Assignment3_Adeel_Jameel.ipynb` in Jupyter or Google Colab
2. Upload `WA_Fn_UseC_Telco_Customer_Churn.csv` when prompted (or place it in
   the same directory as the notebook)
3. Run all cells top to bottom

**Requirements:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`,
`tensorflow`, `joblib`

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow joblib
```

## Author

Adeel Jameel — AI/ML Internship Program
