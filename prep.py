"""Cleaning for the Kaggle "Credit score classification" train.csv (Rohan Paris).

Turns the raw 100,000 x 28 file into a model ready table:
placeholders and corrupted values fixed per customer, Credit_History_Age in months,
Month as a number, identifiers kept only for traceability.
"""
import re
import numpy as np
import pandas as pd

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}

NUMERIC_FEATURES = [
    "Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
    "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Delay_from_due_date",
    "Num_of_Delayed_Payment", "Changed_Credit_Limit", "Num_Credit_Inquiries",
    "Outstanding_Debt", "Credit_Utilization_Ratio", "Credit_History_Age_Months",
    "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance",
]
CATEGORICAL_FEATURES = ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Credit_Score"

# plausible ranges; anything outside is treated as corrupted and repaired from the customer's own history
RANGES = {
    "Age": (14, 100), "Num_Bank_Accounts": (0, 11), "Num_Credit_Card": (0, 11),
    "Interest_Rate": (1, 34), "Num_of_Loan": (0, 9), "Num_of_Delayed_Payment": (0, 28),
    "Num_Credit_Inquiries": (0, 17), "Total_EMI_per_month": (0, 1800),
    "Amount_invested_monthly": (0, 2000), "Monthly_Balance": (0, 1700),
}
# values that should be the same every month for a customer
STATIC = ["Age", "Occupation", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
          "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Credit_Mix"]


def _to_num(s):
    return pd.to_numeric(s.astype(str).str.replace("_", "", regex=False).str.strip(), errors="coerce")


def _history_months(v):
    if not isinstance(v, str):
        return np.nan
    m = re.match(r"(\d+)\s+Years?\s+and\s+(\d+)\s+Months?", v)
    return int(m.group(1)) * 12 + int(m.group(2)) if m else np.nan


def _mode(s):
    m = s.mode()
    return m.iloc[0] if len(m) else np.nan


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["Month_Num"] = df["Month"].map(MONTHS)
    df = df.sort_values(["Customer_ID", "Month_Num"]).reset_index(drop=True)

    for c in ["Age", "Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment", "Changed_Credit_Limit",
              "Outstanding_Debt", "Amount_invested_monthly", "Monthly_Balance"]:
        df[c] = _to_num(df[c])

    # placeholders
    df["Occupation"] = df["Occupation"].replace("_______", np.nan)
    df["Credit_Mix"] = df["Credit_Mix"].replace("_", np.nan)
    df["Payment_Behaviour"] = df["Payment_Behaviour"].replace("!@9#%8", np.nan)
    df["Credit_History_Age_Months"] = df["Credit_History_Age"].map(_history_months)

    # corrupted extremes
    for c, (lo, hi) in RANGES.items():
        df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan
    g = df.groupby("Customer_ID")
    inc_med = g["Annual_Income"].transform("median")
    df.loc[df["Annual_Income"] > 3 * inc_med, "Annual_Income"] = np.nan

    # static fields: use the customer's most common value
    g = df.groupby("Customer_ID")
    for c in STATIC:
        df[c] = g[c].transform(_mode)

    # credit history grows one month per month: rebuild gaps from neighbours
    first = df.groupby("Customer_ID")["Credit_History_Age_Months"].transform(
        lambda s: (s - (df.loc[s.index, "Month_Num"])).median())
    df["Credit_History_Age_Months"] = df["Credit_History_Age_Months"].fillna(first + df["Month_Num"])

    # remaining numeric gaps: customer median, then global median
    g = df.groupby("Customer_ID")
    for c in NUMERIC_FEATURES:
        df[c] = df[c].fillna(g[c].transform("median")).fillna(df[c].median())
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].fillna(g[c].transform(_mode)).fillna(df[c].mode().iloc[0])

    keep = ["ID", "Customer_ID", "Month", "Month_Num"] + FEATURES + ([TARGET] if TARGET in df else [])
    return df[keep]
