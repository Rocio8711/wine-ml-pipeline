# Test/test_gestion_modelo.py
import pytest
from sklearn.svm import SVC
from gestion_modelo import save_model, load_model

def test_save_load_model(tmp_path):
    # Creamos un modelo SVM
    model = SVC()

    # Creamos un archivo .skops en la carpeta temporal de pytest
    file_path = tmp_path / "svm_test.skops"

    # Guardamos el modelo usando la ruta absoluta de tmp_path
    saved_path = save_model(model, filename=file_path)

    # Comprobamos que el archivo existe
    assert saved_path.exists()

    # Cargamos el modelo guardado
    loaded_model = load_model(saved_path)

    # Comprobamos que el tipo de modelo cargado sea SVC
    assert type(loaded_model).__name__ == "SVC"