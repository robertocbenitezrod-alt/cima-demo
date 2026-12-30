# CIMA — Control Inteligente de Merma en Aglomerado

Sistema de apoyo a la decisión que **clasifica la merma de producción por lote** en el proceso de aglomerado de café soluble, usando **Random Forest**. Se desarrolló como proyecto de la Maestría en Ingeniería Industrial (Tópicos de Inteligencia Artificial, TecNM / Instituto Tecnológico de Orizaba) con datos reales de una planta de **Empresa cafetalera**.

> **Nota sobre los datos.** Este repositorio es una **demo pública con datos sintéticos**. Los datos de producción, el modelo original y los nombres reales de los instrumentos de planta son confidenciales y no se incluyen. Las variables, rangos y reglas que verás en la app son ilustrativos; las métricas de la sección *Resultados* corresponden al modelo original.

**Demo en vivo:** `https://<tu-app>.streamlit.app` *(reemplazar después de desplegar)*

![Captura de la app](assets/captura_app.png)

---

## El problema

En el aglomerado, el café soluble en polvo se humedece y se aglomera para formar gránulos. Parte del producto se pierde como finos, adherencias o humedad, y esa **merma** varía de un lote a otro sin una causa evidente. El proceso depende de 15 variables que interactúan entre sí: temperaturas, presiones, velocidades de rotación y caudales.

La pregunta operativa es: **con las lecturas del proceso, ¿este lote va a tener merma alta?** Una alerta temprana permite corregir antes de terminar el lote.

## Enfoque

**1. Primero se intentó regresión y no funcionó.** El objetivo inicial era predecir el % de merma exacto. Con las 15 variables, la regresión alcanzó un **R² de 4.46%**, y ninguna variable tenía correlación lineal relevante con la merma (|r| máx. = 0.11). El diagnóstico fue que la relación entre el proceso y la merma **no es lineal**. Hay umbrales e interacciones (por ejemplo, una temperatura alta solo es crítica si coincide con baja circulación) que un modelo lineal no capta.

**2. Se replanteó como clasificación.** Para el operador no importa si la merma será 0.41% o 0.47%, sino si el lote está en zona aceptable o requiere intervención. Por eso se definieron tres clases con el personal de planta:

| Clase | Merma | Significado |
|---|---|---|
| C1 — Negativa | < 0% | Ganancia de masa, condición óptima |
| C2 — Baja | 0 – 0.35% | Aceptable |
| C3 — Alta | > 0.35% | Requiere intervención |

El umbral de 0.35% se eligió con una búsqueda exhaustiva por validación cruzada entre varias configuraciones.

**3. Limpieza de datos y selección de variables.**
- Se partió de 52 variables y se redujo a **15** en tres etapas: filtro estadístico (importancia MDI, importancia por permutación y correlación de Pearson), eliminación de colinealidad y validación con expertos de proceso.
- Se excluyeron los lotes con merma exactamente 0, que probablemente son redondeo o faltantes del PLC.
- También se excluyeron los lotes con desviaciones anómalas del proceso.
- Quedaron **557 lotes** para entrenar.

**4. Modelo.** Random Forest (scikit-learn) con 500 árboles, `max_features=4`, `min_samples_leaf=2`, `max_leaf_nodes=51` y validación **Out-of-Bag (OOB)**. Se comparó con una red neuronal (MATLAB `patternnet` [64, 32]), que obtuvo 69.9% de exactitud en prueba.

## Resultados (modelo original, datos reales)

| Métrica | Valor |
|---|---|
| Exactitud OOB | **82.8%** |
| Recall en merma alta (C3) | **100%** |
| Lotes de entrenamiento | 557 |
| Variables de proceso | 15 |

- **Ningún lote de merma alta pasa sin alerta**, que es el error más costoso para la operación.
- Las tres variables más importantes para el modelo (temperatura de camisa de la cámara, rotación de circulación y presión de vapor) **coinciden con las que identificaron los expertos de planta**. Esto indica que el modelo aprendió relaciones físicas reales del proceso y no ruido.
- El Random Forest superó a la red neuronal en este conjunto de datos.

## Qué hace la app

- **Clasifica un lote** en C1/C2/C3 y muestra la probabilidad de cada clase.
- Tiene tres modos de entrada: lotes de ejemplo, carga de CSV/Excel con lecturas de un lote (se usa el promedio) o captura manual.
- **Ajuste fino** de las 5 variables más importantes para simular qué pasaría si el operador corrige una variable.
- **Semáforo de variables** contra los rangos intercuartílicos de cada clase.
- **Reglas para el operador** y pasos a seguir ante merma alta.
- Clasificación en lote de los 50 ejemplos y una plantilla CSV descargable.

### Sobre la demo

- `data/lotes_demo.csv` tiene 50 lotes simulados con un mecanismo no lineal y ruidoso que imita la estructura del problema.
- `models/rf_model_demo.pkl` usa los **mismos hiperparámetros** que el modelo original, pero está entrenado con 600 lotes sintéticos (OOB ≈ 77%).
- Las variables se llaman genéricamente (T-01, R-01, P-01…) y sus rangos no corresponden a los de la planta.
- Para regenerar los datos y el modelo: `python scripts/generar_sinteticos.py`.

## Estructura

```
cima-demo/
├── app.py                      App de Streamlit
├── cima_config.py              Variables, rangos genéricos y clases
├── scripts/
│   └── generar_sinteticos.py   Genera los datos sintéticos y entrena el modelo demo
├── data/
│   └── lotes_demo.csv          50 lotes sintéticos
├── models/
│   └── rf_model_demo.pkl       Random Forest de demostración (≈4.6 MB)
├── assets/
│   └── captura_app.png
├── .streamlit/config.toml      Tema
├── requirements.txt
└── README.md
```

## Cómo correrla localmente

Requiere Python 3.11 o superior.

```bash
git clone https://github.com/<tu-usuario>/cima-demo.git
cd cima-demo
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

La app abre en `http://localhost:8501`.

## Tecnologías

Python · scikit-learn · pandas · NumPy · Streamlit · MATLAB (red neuronal comparativa)

## Autor

**Roberto Carlos Benítez Rodríguez** — Ingeniero Industrial, Maestría en Ingeniería Industrial (Toma de Decisiones), TecNM / Instituto Tecnológico de Orizaba.
[LinkedIn](https://www.linkedin.com/in/roberto-carlos-benitez-rodriguez-783b0127a)
