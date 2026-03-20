import pandas as pd
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
import skops.io as sio
''' EXTRA para la creacion de carpetas podemos crear la carpeta con os'''
import os

#Cargamos los datos en memoria
#C:\Users\rocio.marrom\WorkspacePython

#5/12/25 Exploración de datos.


wine_data = load_wine()
# Convertimos los datos de wine_data a pandas dataframe
wine_df = pd.DataFrame(wine_data.data, columns=wine_data.feature_names)
# Añadimos la table con los datos
wine_df["target"] = wine_data.target

print("Info")
wine_df.info()
print("Describe")
print(wine_df.describe())

print("Tail")
print(wine_df.tail())

#Día 12/12/25 Procesamiento de datos.


# Previsualizamos los datos
wine_df.head()# Dividimos los datos en características y etiquetas
X = wine_df[wine_data.feature_names].copy()
y = wine_df["target"].copy()
# Instanciamos las escalas y ajustamos las características
scaler = StandardScaler()
scaler.fit(X)
# Transformamos las características
X_scaled = scaler.transform(X.values)
# Comprobamos la primera instancia
print(X_scaled[0])



print("#Preparando el entrenamiento del modelo.")
# Dividimos los datos de entrenamiento y de prueba
X_train_scaled, X_test_scaled, y_train, y_test = train_test_split(X_scaled,y,train_size=.7, random_state=25)
# Comprobamos que la division se ha realizado correctamente
print(f"Train size: {round(len(X_train_scaled) / len(X) * 100)}% \n\
Test size: {round(len(X_test_scaled) / len(X) * 100)}%")


# Construcción de los modelos.
# Instanciamos los modelos
logistic_regression = LogisticRegression()
svm=SVC()
tree = DecisionTreeClassifier()

# Entrenamos los modelos
logistic_regression.fit(X_train_scaled, y_train)
svm.fit(X_train_scaled, y_train)
tree.fit(X_train_scaled, y_train)


# Hacemos predicciones con cada modelo
log_reg_preds = logistic_regression.predict(X_test_scaled)
svm_preds = svm.predict(X_test_scaled)
tree_preds = tree.predict(X_test_scaled)

# Evaluación de los modelos.

# Almacenamos los modelos de predicción en un diccionario. # Esto hace más fácil la iteración de cada modelo e imprimir los resultados.
model_preds = {
"Logistic Regression": log_reg_preds,
"Support Vector Machine": svm_preds,
"Decision Tree": tree_preds
}
for model, preds in model_preds.items():
    print(f"{model} Results:\n{classification_report(y_test, preds)}", sep="\n\n")



'''Parte en al que se va a guardar (Priemra clase de enero)'''
'''>python'''


'''Ahora lo guardamoss'''
# Una vez entrenado y evaluado cualquier modelo, podemos guardarlo para su posterior uso o migración
# Para ello utilizaremos la librería skops.io y guardaremos el modelo en un fichero skops


''' EXTRA Aqui crearemos la carpeta si no existe ,Vamos nos aseguramos'''

os.makedirs("skopsModels", exist_ok=True)

'''Importamos el skops'''
VECTOR_MACHINE = "./VectorMachine.skops"


# Guardar el modelo
sio.dump(svm, VECTOR_MACHINE)


""" Cargar de nuevo el modelo y comprobar que funciona correctamente """

# Investigar el tipo de fichero
vector_types = sio.get_untrusted_types(file=VECTOR_MACHINE)

# Cargar el modelo solo si se confía en él
modelVectorMachine = sio.load(VECTOR_MACHINE, trusted=vector_types)
print("Machine Learning con Scikit-Learn")
print("12 de diciembre de 2025 13")
# Comprobamos el modelo después de cargarlo, vemos que con los mismos datos de prueba predice lo mismo que anteriormente
svm_preds = modelVectorMachine.predict(X_test_scaled)
print(f"Support Vector Machine Results:\n{classification_report(y_test, svm_preds)}", sep="\n\n")

'''En resumen:

Guardas tu modelo con sio.dump().

Verificas los tipos con get_untrusted_types().

Cargas el modelo con sio.load(..., trusted=vector_types).'''

