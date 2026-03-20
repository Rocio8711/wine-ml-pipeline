from cargar_datos import load_data
from procesamiento import preprocess_data
from models import train_models
from evaluacion import evaluate_models
from gestion_modelo import save_model, load_model
from logger import logger
import excepciones 

# Creamos un menu interactivo para que el usuario maneje el flujo completo de Machine Learning
def main():
    print("=== Bienvenido al sistema de ML de Wine Dataset ===")
    
    # Inicializamos todas las variables 
    wine_df = None
    feature_names = None
    # models almacenara los modelos entrenados
    models = {}
    # Variables de preprocesamiento
    X_train = X_test = y_train = y_test = scaler = None

    # Bucle principal del menu: seguimos mostrando opciones hasta que el usuario decida salir
    while True:
        # Mostramos el menu con las opciones disponibles
        print("\nOpciones:\n"
            "1 - Cargar y explorar datos\n"
            "2 - Preprocesar datos\n"
            "3 - Entrenar modelos\n"
            "4 - Evaluar modelos\n"
            "5 - Guardar modelo SVM\n"
            "6 - Cargar modelo SVM y probar\n"
            "7 - Salir")
        
        # Pedimos al usuario que seleccione una opcion
        opcion = input("Selecciona una opcion (1-7): ").strip()

        logger.info(f"Opción seleccionada por el usuario: {opcion}")

        match opcion:

            case "1":
                # Cargamos los datos y guardamos los nombres de las columnas
                wine_df, feature_names = load_data()
                print("Datos cargados correctamente")
                logger.info("Datos cargados correctamente")
                # Mostramos al usuario las primeras filas del dataset
                print(wine_df.head(5))


            case "2":
                # Verificamos que los datos hayan sido cargados
                if wine_df is None:
                    logger.error("Intento de preprocesamiento sin cargar datos")
                    raise excepciones.DataNotLoadedError("Primero debemos cargar los datos (opcion 1)")
    
                # Escalamos las caracteristicas y dividimos los datos en train/test
                X_train, X_test, y_train, y_test, scaler = preprocess_data(wine_df, feature_names)
                print("Datos preprocesados y divididos en train/test")
                logger.info("Datos preprocesados correctamente y conjuntos train/test creados")


            case "3":
                # Verificamos que los datos hayan sido preprocesados
                if X_train is None:
                    logger.error("Intento de entrenamiento sin preprocesar los datos")
                    raise excepciones.DataNotPreprocessedError("Primero debemos preprocesar los datos (opcion 2)")
    
                # Entrenamos los modelos y los guardamos en el diccionario 'models'
                models = train_models(X_train, y_train)
                print("Modelos entrenados correctamente")
                logger.info(f"Modelos entrenados: {list(models.keys())}")


            case "4":
                # Verificamos que existan modelos entrenados
                if not models:                
                    logger.error("Intento de evaluación sin modelos entrenados")
                    raise excepciones.ModelNotTrainedError("Primero debemos entrenar los modelos (opcion 3)")
                    
                # Evaluamos cada modelo usando los datos de prueba
                evaluate_models(models, X_test, y_test)
                logger.info("Evaluación completada de todos los modelos")


            case "5":
                # Verificamos que existan modelos entrenados antes de guardar
                if not models:
                    raise excepciones.ModelNotTrainedError("Primero debemos entrenar los modelos (opcion 3)")
                    
                # Guardamos solo el modelo SVM usando skops y mostramos la ruta
                path = save_model(models["Support Vector Machine"], filename="VectorMachine.skops")
                logger.info(f"Intentando guardar modelo SVM en: {path}")
                print(f"Modelo SVM guardado en: {path}")
                logger.info(f"Modelo SVM guardado correctamente en: {path}")


            case "6":
                # Pedimos al usuario la ruta del modelo SVM guardado
                path = input("Introduce la ruta del modelo SVM a cargar: ").strip()
                try:
                    logger.info(f"Intentando cargar modelo SVM desde: {path}")
                    # Cargamos el modelo desde el archivo
                    loaded_model = load_model(path)
                    # Hacemos predicciones con los datos de prueba
                    preds = loaded_model.predict(X_test)
                    print("Predicciones con el modelo cargado:")
                    # Mostramos los resultados usando la funcion de evaluacion
                    evaluate_models({"SVM cargado": loaded_model}, X_test, y_test)
                    logger.info(f"Modelo cargado y evaluado correctamente desde: {path}")  # <-- AGREGAR

                except Exception as e:
                    logger.error(f"Error al cargar el modelo: {e}")
                    # Capturamos errores si la ruta o el modelo son incorrectos
                    raise excepciones.ModelFileNotFoundError(f"Error al cargar el modelo: {e}")

            case "7":
                # Salimos del bucle y finalizamos el programa
                print("Saliendo... Hasta luego!")
                logger.info("Usuario ha salido del programa")
                break

            case _:
                print("Opcion no valida, selecciona un numero entre 1 y 7")
                logger.warning(f"Opción inválida seleccionada: {opcion}")

if __name__ == "__main__":
    main()


