from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib

# 1. Inicializamos la API
app = FastAPI(
    title="FinanceAI - ML API (Equipo 38)",
    description="Microservicio de NLP para clasificar transacciones financieras.",
    version="1.0.0"
)

# 2. Cargamos el "cerebro" (Modelos) al arrancar el servidor
# Asegúrate de que la ruta coincida con donde pusiste tus archivos .joblib
try:
    modelo_rf = joblib.load('clasificador_gastos_rf.joblib')
    vectorizador = joblib.load('vectorizador_tfidf.joblib')
except Exception as e:
    print(f"Error al cargar los modelos. Verifica las rutas: {e}")

# 3. Definimos la estructura de los datos que esperamos recibir (JSON)
class Transaccion(BaseModel):
    descripcion: str

# 4. Creamos el Endpoint (La URL a la que el Back-End de Java llamará)
@app.post("/predecir_categoria")
def predecir(transaccion: Transaccion):
    try:
        # Extraemos el texto que envió el usuario
        texto = [transaccion.descripcion]
        
        # El mismo proceso que hiciste en tu cuaderno: Traducir a números y predecir
        texto_vectorizado = vectorizador.transform(texto)
        prediccion = modelo_rf.predict(texto_vectorizado)
        
        # Devolvemos la respuesta estructurada en JSON
        return {
            "descripcion_original": transaccion.descripcion,
            "categoria_predicha": prediccion[0]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Para probarlo localmente, se ejecuta desde la terminal con:
# uvicorn main:app --reload