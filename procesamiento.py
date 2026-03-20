from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


#Escalamos los datos y los dividimos en conjuntos de entrenamiento y prueba
def preprocess_data(df, feature_names, train_size=0.7, random_state=25):
    #Seleccionamos las columnas de caracteristicas y copiamos los datos
    X = df[feature_names].copy()
    
    # Seleccionamos la columna target y copiamos los datos
    y = df["target"].copy()
    
    #Creamos un objeto StandardScaler para normalizar las características
    scaler = StandardScaler()
    
    #Ajustamos el scaler a los datos y transformamos X para que tenga media 0 y desviacion estandar 1
    X_scaled = scaler.fit_transform(X.values)
    
    #Dividimos los datos en conjuntos de entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, train_size=train_size, random_state=random_state)
    
    #Devolvemos los conjuntos de entrenamiento y prueba, junto con el scaler para uso futuro
    return X_train, X_test, y_train, y_test, scaler