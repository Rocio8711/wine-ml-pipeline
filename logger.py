import logging
import os

# Carpeta para logs
os.makedirs("logs", exist_ok=True)

# Configuración básica del logger
logging.basicConfig(
    filename="logs/app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

# Logger para usar en todo el proyecto
logger = logging.getLogger()