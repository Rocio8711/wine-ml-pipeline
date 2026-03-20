# exceptions.py

class DataNotLoadedError(Exception):
    """Se lanza cuando los datos no han sido cargados antes de procesarlos o entrenar."""
    pass

class DataNotPreprocessedError(Exception):
    """Se lanza cuando los datos no han sido preprocesados antes de entrenar."""
    pass

class ModelNotTrainedError(Exception):
    """Se lanza cuando se intenta evaluar o guardar un modelo que no ha sido entrenado."""
    pass

class ModelFileNotFoundError(Exception):
    """Se lanza cuando se intenta cargar un modelo desde una ruta inexistente."""
    pass