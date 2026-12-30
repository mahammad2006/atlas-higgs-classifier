import pandas as pd
import numpy as np

def ams_score(y_true, y_pred, weights, b_reg: float = 10.0) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    weights = np.asarray(weights, dtype=np.float64)
    
    s = weights[(y_true == 1) & (y_pred == 1)].sum()
    b = weights[(y_true == 0) & (y_pred == 1)].sum()
    
    if s < 0 or b < 0:
        raise ValueError("weights must be non-negative")
    
    radicand = 2 * ((s + b + b_reg) * np.log(1 + s / (b + b_reg)) - s)
    if radicand < 0:
        return 0.0
    return float(np.sqrt(radicand))