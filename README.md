# Credit Score Classifier · The Overfitters (CIS 412)

Streamlit deployment of our tuned random forest that classifies a customer's monthly
financial snapshot as **Poor**, **Standard** or **Good**
(Kaggle: *Credit score classification*, Rohan Paris).

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app: score one customer, score a CSV batch, model card |
| `prep.py` | Cleaning pipeline used for training and scoring |
| `train_model.py` | Rebuilds `model.joblib`, `model_card.json`, `sample_customers.csv` from Kaggle `train.csv` |
| `model.joblib` | Trained random forest, same settings as the team notebook (150 trees, max depth 24, min 5 per leaf) |
| `model_card.json` | Holdout metrics, confusion matrix, feature importance |
| `sample_customers.csv` | 300 July–August holdout customers for the demo |

## Model
* Train January–June (75,000 rows), test July–August (25,000 rows)
* Holdout accuracy 71.23%, macro F1 0.7015, training accuracy 88.6% (team notebook: 71.25%, 0.7015, 88.6%)
* Decision rule: predicted Poor → underwriter; P(Poor) ≥ 30% → manual review

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Educational project; not for real lending decisions.
