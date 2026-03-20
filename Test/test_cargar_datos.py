import pytest
from cargar_datos import load_data

def test_load_data():
    df, feature_names = load_data()
    # Comprobamos que devuelve un dataframe
    assert df is not None
    assert len(df) > 0
    # Comprobamos que feature_names es una lista no vacía
    assert isinstance(feature_names, list)
    assert len(feature_names) > 0