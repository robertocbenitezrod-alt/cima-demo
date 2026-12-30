"""
Genera los datos sintéticos de la demo pública de CIMA y entrena el modelo de demostración.

Los datos NO provienen de ninguna planta real: se simulan con un mecanismo
no lineal y ruidoso que imita la estructura del problema (15 variables de
proceso -> % de merma -> 3 clases). Las variables tienen nombres y rangos
genéricos, distintos de los de la planta original.

Uso (desde la raíz del repositorio):
    python scripts/generar_sinteticos.py

Salidas:
    data/lotes_demo.csv          50 lotes de ejemplo que se muestran en la app
    models/rf_model_demo.pkl     Random Forest de demostración
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cima_config import FEATURE_COLS, VAR_META, clasificar_merma  # noqa: E402

SEED_ENTRENAMIENTO = 2026
SEED_DEMO = 7
N_ENTRENAMIENTO = 600
N_DEMO = 50

# Mismos hiperparámetros que el modelo original del proyecto
RF_PARAMS = dict(
    n_estimators=500,
    max_features=4,
    min_samples_leaf=2,
    max_leaf_nodes=51,
    oob_score=True,
    random_state=42,
    n_jobs=-1,
)


def simular_lotes(n: int, seed: int) -> pd.DataFrame:
    """Simula n lotes: variables de proceso, % de merma y clase."""
    rng = np.random.default_rng(seed)
    datos = {}
    for v in FEATURE_COLS:
        m = VAR_META[v]
        x = rng.normal(m["media"], m["sd"], n)
        datos[v] = np.clip(x, m["min"], m["max"])
    df = pd.DataFrame(datos)

    # Algunas variables saturan en su máximo (como una rotación al 100 %)
    df["V02"] = np.minimum(df["V02"], 100.0)

    z = {v: (df[v] - VAR_META[v]["media"]) / VAR_META[v]["sd"] for v in FEATURE_COLS}

    # Mecanismo no lineal: efectos principales, umbrales e interacción
    score = (
        0.55 * z["V01"]
        + 0.35 * np.maximum(z["V01"] - 1.0, 0) ** 2
        - 0.50 * z["V02"]
        + 0.40 * np.maximum(z["V03"] - 0.8, 0) * 1.5
        + 0.35 * np.abs(z["V04"])
        + 0.40 * z["V05"]
        + 0.25 * (z["V01"] > 0.8) * (z["V02"] < -0.8)
        + 0.12 * z["V07"]
        - 0.10 * z["V09"]
        + 0.08 * z["V06"]
    )
    # Vacío perdido (presión >= 0) -> merma alta
    score = score + 1.2 * (df["V05"] >= -0.2)

    merma = 0.13 + 0.26 * score + rng.normal(0, 0.085, n)
    df["Merma_pct"] = merma.round(3)
    df["Clase"] = df["Merma_pct"].apply(clasificar_merma)
    return df


def construir_bundle():
    """Entrena el modelo de demostración. Devuelve (bundle, lotes_demo)."""
    entrenamiento = simular_lotes(N_ENTRENAMIENTO, SEED_ENTRENAMIENTO)
    demo = simular_lotes(N_DEMO, SEED_DEMO)

    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(entrenamiento[FEATURE_COLS].values, entrenamiento["Clase"].values)

    # Rangos intercuartílicos por clase (datos sintéticos)
    rangos = {}
    for v in FEATURE_COLS:
        rangos[v] = {}
        for c in range(3):
            s = entrenamiento.loc[entrenamiento["Clase"] == c, v]
            rangos[v][f"C{c+1}"] = (round(float(s.quantile(0.25)), 2), round(float(s.quantile(0.75)), 2))

    bundle = {
        "model": rf,
        "features": FEATURE_COLS,
        "classes": ["C1 Negativa", "C2 Baja", "C3 Alta"],
        "rangos": rangos,
        "n_entrenamiento": N_ENTRENAMIENTO,
        "oob": float(rf.oob_score_),
    }
    demo.insert(0, "Lote", [f"L-{i:03d}" for i in range(1, N_DEMO + 1)])
    return bundle, demo.round(2)


def main() -> None:
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    bundle, demo = construir_bundle()
    with open(os.path.join(ROOT, "models", "rf_model_demo.pkl"), "wb") as f:
        pickle.dump(bundle, f)
    demo.to_csv(os.path.join(ROOT, "data", "lotes_demo.csv"), index=False)

    print(f"OOB modelo demo: {bundle['oob']:.3f}")
    print("Clases demo:", demo["Clase"].value_counts().sort_index().to_dict())
    imp = sorted(zip(FEATURE_COLS, bundle["model"].feature_importances_), key=lambda t: -t[1])
    print("Importancias:", [(v, round(i * 100, 1)) for v, i in imp])


if __name__ == "__main__":
    main()
