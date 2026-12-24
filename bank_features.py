import numpy as np

def add_features(X, cap=20):
    """Stateless feature engineering used inside the model pipeline."""
    X = X.copy()
    X["contacted_before"] = (X["pdays"] != 999).astype(int)
    X["pdays_clean"] = np.where(X["pdays"] == 999, 0, X["pdays"])
    X["campaign"] = X["campaign"].clip(upper=cap)
    return X.drop(columns=["pdays"])
