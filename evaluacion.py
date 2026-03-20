from sklearn.metrics import classification_report

#Evaluamos cada modelo y mostramos su reporte de clasificacion
def evaluate_models(models, X_test, y_test): 
    results = {}   
    #Recorremos todos los modelos entrenados
    for name, model in models.items():
        #Hacemos predicciones con los datos de prueba
        preds = model.predict(X_test)
        accuracy = (preds == y_test).mean()
        results[name] = {"accuracy": accuracy}
    
        #Imprimimos el reporte de clasificacion para cada modelo
        print(f"{name} Results:\n{classification_report(y_test, preds)}", sep="\n\n")
    return results