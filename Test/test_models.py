import pytest
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from models import train_models

def test_train_models():
    data = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, train_size=0.7, random_state=25)
    
    models = train_models(X_train, y_train)
    
    # Comprobamos que se han entrenado los 3 modelos
    assert "Logistic Regression" in models
    assert "Support Vector Machine" in models
    assert "Decision Tree" in models
    
    # Comprobamos que los modelos pueden predecir
    for model in models.values():
        preds = model.predict(X_test)
        assert len(preds) == len(y_test)