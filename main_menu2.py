# app.py
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from cargar_datos import load_data
from procesamiento import preprocess_data
from models import train_models
from evaluacion import evaluate_models
from gestion_modelo import save_model, load_model

# Inicializamos variables en session_state para que persistan
if "wine_df" not in st.session_state:
    st.session_state.wine_df = None
if "feature_names" not in st.session_state:
    st.session_state.feature_names = None
if "X_train" not in st.session_state:
    st.session_state.X_train = st.session_state.X_test = None
if "y_train" not in st.session_state:
    st.session_state.y_train = st.session_state.y_test = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None
if "models" not in st.session_state:
    st.session_state.models = {}

st.title("🍷 Sistema de ML - Wine Dataset")

# Menú
option = st.sidebar.selectbox(
    "Selecciona una opción",
    [
        "1 - Cargar y explorar datos",
        "2 - Preprocesar datos",
        "3 - Entrenar modelos",
        "4 - Evaluar modelos",
        "5 - Guardar modelo SVM",
        "6 - Cargar modelo SVM y probar",
    ]
)

# --- Opción 1: Cargar datos ---
if option.startswith("1"):
    st.subheader("Cargar y explorar datos")
    st.session_state.wine_df, st.session_state.feature_names = load_data()
    st.success("✅ Datos cargados correctamente")
    
    # Mostrar las primeras filas
    st.dataframe(st.session_state.wine_df.head(10))
    
    # Distribuciones de características
    st.subheader("Distribución de características")
    fig, axes = plt.subplots(nrows=3, ncols=5, figsize=(15,8))
    axes = axes.flatten()
    for i, col in enumerate(st.session_state.feature_names):
        sns.histplot(st.session_state.wine_df[col], kde=True, ax=axes[i], color="skyblue")
        axes[i].set_title(col)
    plt.tight_layout()
    st.pyplot(fig)
    
    # Matriz de correlación
    st.subheader("Matriz de correlación")
    corr = st.session_state.wine_df.corr()
    fig_corr, ax_corr = plt.subplots(figsize=(10,8))
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax_corr)
    st.pyplot(fig_corr)

# --- Opción 2: Preprocesar datos ---
elif option.startswith("2"):
    st.subheader("Preprocesar datos")
    if st.session_state.wine_df is None:
        st.error("Primero debemos cargar los datos")
    else:
        (st.session_state.X_train, st.session_state.X_test,
         st.session_state.y_train, st.session_state.y_test,
         st.session_state.scaler) = preprocess_data(
            st.session_state.wine_df, st.session_state.feature_names
        )
        st.success("✅ Datos preprocesados y divididos en train/test")

# --- Opción 3: Entrenar modelos ---
elif option.startswith("3"):
    st.subheader("Entrenar modelos")
    if st.session_state.X_train is None:
        st.error("Primero debemos preprocesar los datos")
    else:
        st.session_state.models = train_models(st.session_state.X_train, st.session_state.y_train)
        st.success(f"✅ Modelos entrenados: {list(st.session_state.models.keys())}")

# --- Opción 4: Evaluar modelos ---
elif option.startswith("4"):
    st.subheader("Evaluar modelos")
    if not st.session_state.models:
        st.error("Primero debemos entrenar los modelos")
    else:
        results = evaluate_models(
            st.session_state.models, st.session_state.X_test, st.session_state.y_test
        )
        st.success("✅ Evaluación completada")
        
        if results: #nos aseguramos de que hay resultados
            # Mostrar resultados de precisión en gráfico de barras
            st.subheader("Precisión de los modelos")
            fig_acc, ax_acc = plt.subplots(figsize=(8,5))
            sns.barplot(
                #si no da fallo en el virtual antes x=list(results.keys())
                x=list(results.keys()),                 # nombres de los modelos
                y=[v["accuracy"] for v in results.values()],  # accuracies
                palette="viridis", ax=ax_acc
            )
            ax_acc.set_ylim(0, 1)
            ax_acc.set_ylabel("Accuracy")
            ax_acc.set_xlabel("Modelos")
            st.pyplot(fig_acc)
        else:
            st.warning("No hay resultados para mostrar.")
# --- Opción 5: Guardar modelo SVM ---
elif option.startswith("5"):
    st.subheader("Guardar modelo SVM")
    if not st.session_state.models:
        st.error("Primero debemos entrenar los modelos")
    else:
        path = save_model(st.session_state.models["Support Vector Machine"])
        st.success(f"✅ Modelo SVM guardado en: {path}")

# --- Opción 6: Cargar modelo SVM y probar ---
elif option.startswith("6"):
    st.subheader("Cargar modelo SVM")
    uploaded_path = st.text_input("Introduce la ruta del modelo SVM a cargar:")
    if st.button("Cargar y predecir"):
        try:
            loaded_model = load_model(uploaded_path)
            preds = loaded_model.predict(st.session_state.X_test)
            st.success("✅ Modelo cargado y predicciones realizadas")
            
            st.subheader("Evaluación del modelo cargado")
            evaluate_models({"SVM cargado": loaded_model}, st.session_state.X_test, st.session_state.y_test)
        except Exception as e:
            st.error(f"Error al cargar el modelo: {e}")



#python -m streamlit run .\main_menu2.py