# Bank_Term_Deposit_Marketing
Capstone project (PRCP-1000): predicting which bank customers will subscribe to a term deposit, using EDA and machine learning in Python (scikit-learn), with suggestions for the marketing team.
# PRCP-1000: Portuguese Bank Term Deposit Marketing

Predicts which bank customers are likely to subscribe to a term deposit, so the marketing team can call them first.

## Files in this project
| File | What it is |
|---|---|
| `PRCP-1000_Bank_Term_Deposit_Marketing.ipynb` | Main notebook: analysis, models, suggestions and reports |
| `PRCP-1000-ProtugeseBank.zip` | Data files (CSV) |
| `bank_features.py` | Feature preparation code used by the model |
| `bank_term_deposit_model.joblib` | Saved trained model (tuned Random Forest) |
| `requirements.txt` | Python libraries needed |

## Dataset
The zip contains several CSV files. This project uses only `Data/bank-additional/bank-additional-full.csv` (41,188 records, 20 input features, target `y`).

Source: Moro, Cortez and Rita (2014), *A Data-Driven Approach to Predict the Success of Bank Telemarketing*, Decision Support Systems.

## How to run the notebook
1. Download this repository (**Code > Download ZIP**) and extract it.
2. Extract `PRCP-1000-ProtugeseBank.zip` into the same folder, so that a `Data` folder appears.
3. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
4. Open the notebook:
   ```
   jupyter notebook PRCP-1000_Bank_Term_Deposit_Marketing.ipynb
   ```
5. Choose **Kernel > Restart Kernel and Run All**. It can take several minutes.

Running the notebook creates `bank_features.py` and the model file again.

## How to use the saved model
Keep `bank_features.py`, the model file and the `Data` folder together, then run:

```python
import joblib
import pandas as pd

bundle = joblib.load("bank_term_deposit_model.joblib")

data = pd.read_csv("Data/bank-additional/bank-additional-full.csv", sep=";")
data.columns = [c.replace(".", "_") for c in data.columns]

customers = data.head(100).copy()  # replace with your own customer rows
customers["score"] = bundle["pipeline"].predict_proba(customers[bundle["features"]])[:, 1]
print(customers.sort_values("score", ascending=False).head(10))
```

A higher score means the customer should be called earlier. Use the score to rank customers, not as an exact probability. The sample rows above were also used to train the final model, so they only show how to run it.

## Results
| Test | ROC-AUC | Buyers reached by calling the top 20% |
|---|---|---|
| Random split | 0.81 | about 66% |
| Latest time period | 0.74 | about 39% |

Customer behaviour changed over time, so retrain the model regularly.

## Note
The saved model was created with scikit-learn 1.7.2. Use that version to load it.
