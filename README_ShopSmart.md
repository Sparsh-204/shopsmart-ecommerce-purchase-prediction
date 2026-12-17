# ShopSmart — E-commerce Purchase Prediction

A machine-learning classification project that predicts whether an e-commerce website session will result in a purchase, using visitor behaviour and session-level attributes.

> **Project type:** Imbalanced binary classification  
> **Notebook:** `Project (4).ipynb`  
> **Target column:** `Revenue`  
> **Dataset size:** 12,330 sessions

## Problem

An e-commerce business wants to identify website sessions that are more likely to convert into purchases. ShopSmart uses session behaviour—such as page visits, time spent, bounce and exit rates, traffic source, and visitor type—to predict whether a purchase occurs.

The task is an imbalanced classification problem, so the project evaluates the model using the F1-score rather than relying on accuracy alone.

## Dataset

The dataset contains 12,330 individual website sessions collected over a one-year period. Each row represents a session.

| Feature | Description |
|---|---|
| `Administrative` | Number of account-management pages visited |
| `Administrative_Duration` | Time spent on administrative pages |
| `Informational` | Number of informational pages visited |
| `Informational_Duration` | Time spent on informational pages |
| `ProductRelated` | Number of product-related pages visited |
| `ProductRelated_Duration` | Time spent on product-related pages |
| `BounceRates` | Bounce rate for the session |
| `ExitRates` | Exit rate for the session |
| `PageValues` | Value associated with pages visited before a transaction |
| `SpecialDay` | Proximity to a special day |
| `Month` | Month of the session |
| `OperatingSystems` | Encoded operating system |
| `Browser` | Encoded browser |
| `Region` | Encoded geographic region |
| `TrafficType` | Traffic source/type |
| `VisitorType` | Returning, new, or other visitor |
| `Weekend` | Whether the session occurred on a weekend |
| `Revenue` | Target: whether a purchase was made |

**Target interpretation:** `Revenue = 1` indicates a purchase/conversion; `Revenue = 0` indicates no purchase.

**Dataset setup:** The notebook reads `shop_smart_ecommerce.csv` from a local Windows path. Place the dataset in the project directory (or update the path in the notebook) before running it. Do not upload the dataset unless its licence and source terms permit redistribution.

## Workflow

1. **Initial inspection:** Review the first rows, columns, data types, dataset dimensions, and missing-value counts.
2. **Target preparation:** Label-encode `Weekend` and `Revenue`.
3. **Feature/target split:** Use all other columns as features and `Revenue` as the target.
4. **Identify feature types:** Separate numerical and categorical columns.
5. **Train/test split:** Use a 70/30 split, `random_state=42`, and stratification to preserve class proportions.
6. **Preprocessing:**
   - Standardize numerical features with `StandardScaler`.
   - One-hot encode categorical features with `OneHotEncoder(handle_unknown="ignore")`.
   - Combine preprocessing and model training in a Scikit-learn `Pipeline`.
7. **Decision Tree:** Train a `DecisionTreeClassifier` with `max_depth=6`, `min_samples_leaf=30`, `class_weight="balanced"`, and `random_state=42`.
8. **Evaluation:** Calculate F1-score, classification report, and confusion matrix.

## Model and result

The notebook's recorded test-set result:

| Metric | Result |
|---|---:|
| F1-score (positive class / purchase) | **0.6119** |
| Precision (purchase class) | 0.48 |
| Recall (purchase class) | 0.84 |
| Accuracy | 0.84 |

The assignment benchmark is **F1-score = 0.55**. The recorded F1-score of **0.6119** is above that benchmark on this notebook's test split.

Confusion matrix (rows = actual class, columns = predicted class):

```text
[[2610, 517],
 [  92, 480]]
```

The model identifies a substantial share of purchase sessions (positive-class recall 0.84), while its positive-class precision is 0.48. This means some sessions predicted as purchases did not convert; the precision/recall trade-off should be considered in any marketing use.

## Pruning note

The current notebook constrains tree growth using:

- `max_depth=6`
- `min_samples_leaf=30`

These are **pre-pruning / growth constraints**. The current notebook does not show explicit cost-complexity post-pruning with `ccp_alpha` or a search over pruning parameters. That would be a useful next improvement if the assignment requires a dedicated pruning experiment.

## Tech stack

- Python
- Jupyter Notebook
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn

## Run locally

1. Clone this repository.
2. Create and activate a Python environment.
3. Install the dependencies.
4. Put `shop_smart_ecommerce.csv` in the project folder, if redistribution is permitted.
5. Update the CSV path in `Project (4).ipynb` if necessary.
6. Open and run the notebook.

```bash
git clone https://github.com/<your-username>/shopsmart-ecommerce-purchase-prediction.git
cd shopsmart-ecommerce-purchase-prediction

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

## Limitations and possible improvements

- Add exploratory visualizations and document key findings more comprehensively.
- Compare the current tree with an unpruned baseline and cost-complexity-pruned trees using `cost_complexity_pruning_path` and `ccp_alpha`.
- Tune hyperparameters using stratified cross-validation and F1-score.
- Consider precision-recall curves, PR-AUC, and threshold selection based on business costs.
- Check feature importance and use explainability techniques to understand predictions.
- Evaluate stability across time periods and avoid using the model as the sole basis for customer targeting.
- The reported score is from one train/test split and may vary with other data splits.

## Repository contents

```text
shopsmart-ecommerce-purchase-prediction/
├── Project (4).ipynb
├── shop_smart_ecommerce.csv   # optional; only if redistribution is permitted
└── README.md
```

## Author

**Sparsh Anand**  
B.Tech — Computer Science and Engineering  
[LinkedIn](<your-linkedin-url>) · [GitHub](https://github.com/<your-username>)
