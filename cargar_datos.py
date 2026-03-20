# Aqui vamos a cargar y ver los datos
import pandas as pd
from sklearn.datasets import load_wine


#funcion en el cual vamos a cargar el dataset de vinos y lo convertimos a un dataframe
def load_data():
    wine_data = load_wine()#devuelve un bunch (similar a un diccionario)
    wine_df = pd.DataFrame(wine_data.data, columns=wine_data.feature_names)#lo convertimos a un dframe
    wine_df["target"] = wine_data.target#añadimos una nueva columa a la que le ponemos las etiquetas
    return wine_df, wine_data.feature_names# y devolvemos el dframe listo para analizar o procesar y la lista de las columnas de las caracteristicas