from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

#Entrenamos tres modelos y los devolvemos en un diccionario
def train_models(X_train, y_train):
    #Creamos los modelos que vamos a entrenar
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),#mas iteraciones para que el modelo aprenda correctamente
        "Support Vector Machine": SVC(),
        "Decision Tree": DecisionTreeClassifier()}
    
    #Entrenamos cada modelo con los datos de entrenamiento
    for model in models.values():
        model.fit(X_train, y_train)
    
    #Devolvemos los modelos entrenados
    return models