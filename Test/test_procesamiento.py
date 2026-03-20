import pytest
import pandas as pd
from procesamiento import preprocess_data
from sklearn.datasets import load_wine

def test_preprocess_data():
    wine_data = load_wine()
    df = pd.DataFrame(wine_data.data, columns=wine_data.feature_names)
    df["target"] = wine_data.target
    
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df, wine_data.feature_names)
    
    # Comprobaciones básicas
    assert X_train.shape[0] > 0
    assert X_test.shape[0] > 0
    assert len(y_train) == X_train.shape[0]
    assert len(y_test) == X_test.shape[0]
    assert scaler is not None