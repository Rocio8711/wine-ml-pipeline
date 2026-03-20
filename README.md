# Wine ML Pipeline

Este proyecto es una práctica completa de Machine Learning usando el Wine Dataset.  
La idea es recorrer todo el flujo: desde cargar los datos hasta entrenar modelos, evaluarlos y poder guardarlos o reutilizarlos más adelante.

También incluye una pequeña aplicación con Streamlit para poder interactuar con el sistema sin usar solo la consola.

---

## Qué se puede hacer con este proyecto

- Cargar y explorar los datos  
- Preprocesarlos (escalado y división en train/test)  
- Entrenar varios modelos  
- Evaluar los resultados  
- Guardar y cargar modelos con `skops`  
- Ejecutar tests con `pytest`  
- Usar una interfaz sencilla con Streamlit  

---

## Estructura del proyecto


├── cargar_datos.py
├── procesamiento.py
├── models.py
├── evaluacion.py
├── gestion_modelo.py
├── logger.py
├── excepciones.py
├── main.py
├── main_menu2.py # app con Streamlit
├── Test/
│ ├── test_cargar_datos.py
│ ├── test_procesamiento.py
│ ├── test_models.py
│ ├── test_gestion_modelo.py
│ └── test_principal.py


---

## Cómo ejecutar el proyecto

### 1. Instalar dependencias

```bash
pip install -r requirements.txt
