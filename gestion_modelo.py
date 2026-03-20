import skops.io as sio
import os
from pathlib import Path

# Guardamos un modelo entrenado usando skops
def save_model(model, folder="skopsModels", filename="model.skops"):
    # Convertimos el filename a un objeto Path para manejar rutas de forma segura y portable
    path = Path(filename)
    
    # Si la ruta no es absoluta, la combinamos con la carpeta predeterminada
    # Esto nos evita problemas con rutas relativas en Windows y en tests
    if not path.is_absolute():
        path = Path(folder) / path
    
    # Nos aseguramos de que el directorio donde guardaremos el modelo exista
    os.makedirs(path.parent, exist_ok=True)
    
    # Guardamos el modelo en la ruta indicada
    sio.dump(model, path)
    
    # Devolvemos la ruta completa del modelo guardado
    return path

#Cargamos un modelo previamente guardado de manera segura
def load_model(path):
    #Obtenemos los tipos de objeto dentro del archivo para verificar seguridad
    types = sio.get_untrusted_types(file=path)
    
    #Cargamos el modelo solo si los tipos son confiables
    return sio.load(path, trusted=types)