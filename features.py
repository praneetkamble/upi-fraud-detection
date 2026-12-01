"""Feature building shared by training and the demo export."""
import numpy as np
import pandas as pd

TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

# Main set: only what the app knows BEFORE the money moves (that is when a real UPI risk check has to run).
PRE = ["amount", "hour", "type_CASH_OUT", "type_TRANSFER", "type_PAYMENT", "type_CASH_IN", "type_DEBIT",
       "oldbalanceOrg", "oldbalanceDest", "amount_to_balance", "sends_whole_balance", "dest_is_merchant"]
# Everything, including balances AFTER the transaction. In PaySim these leak the label (see README), so this set is
# only trained to show how inflated the numbers get.
FULL = [
    "amount", "hour", "type_CASH_OUT", "type_TRANSFER", "type_PAYMENT", "type_CASH_IN", "type_DEBIT",
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
    "orig_balance_gap", "dest_balance_gap", "amount_to_balance", "sends_whole_balance", "dest_is_merchant",
]
# Reduced set: no account balances at all. Used to show how much the model leans on the balance columns.
NO_BALANCE = ["amount", "hour", "type_CASH_OUT", "type_TRANSFER", "type_PAYMENT", "type_CASH_IN", "type_DEBIT",
              "dest_is_merchant"]


def build(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["amount"] = df["amount"].astype("float32")
    X["hour"] = (df["step"] % 24).astype("float32")  # step = 1 simulated hour
    for t in TYPES:
        X[f"type_{t}"] = (df["type"] == t).astype("float32")
    for c in ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
        X[c] = df[c].astype("float32")
    # How far the sender's balance moved away from "old - amount" (0 when the books add up).
    X["orig_balance_gap"] = (df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]).astype("float32")
    X["dest_balance_gap"] = (df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]).astype("float32")
    X["amount_to_balance"] = (df["amount"] / (df["oldbalanceOrg"] + 1.0)).astype("float32")
    # The sender is moving out exactly everything they have (known before the payment runs).
    X["sends_whole_balance"] = ((df["amount"] == df["oldbalanceOrg"]) & (df["amount"] > 0)).astype("float32")
    X["dest_is_merchant"] = df["nameDest"].str.startswith("M").astype("float32")
    return X
