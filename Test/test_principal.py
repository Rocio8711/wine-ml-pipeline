from cargar_datos import load_data
from procesamiento import preprocess_data
from models import train_models

def test_load_data():
    df, features = load_data()
    assert df is not None, "No cargamos el DataFrame"
    assert len(features) > 0, "No cargamos los nombres de columnas"

def test_preprocess_data():
    df, features = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df, features)
    assert X_train.shape[0] > 0, "No hay datos de entrenamiento"
    assert X_test.shape[0] > 0, "No hay datos de prueba"

def test_train_models():
    df, features = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df, features)
    models = train_models(X_train, y_train)
    assert "Logistic Regression" in models
    assert "Support Vector Machine" in models
    assert "Decision Tree" in models