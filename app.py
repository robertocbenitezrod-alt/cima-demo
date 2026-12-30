"""
CIMA — Control Inteligente de Merma en Aglomerado (demo pública)

Versión de demostración del sistema de apoyo a la decisión desarrollado para
una planta de café soluble. Usa datos SINTÉTICOS y un modelo Random Forest de
demostración con los mismos hiperparámetros que el modelo original.
"""
import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st

from cima_config import FEATURE_COLS, VAR_META

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "rf_model_demo.pkl")
DEMO_PATH = os.path.join(BASE_DIR, "data", "lotes_demo.csv")

# Métricas del modelo original (datos reales, no incluidos en este repositorio)
OOB_ORIGINAL = 82.8
RECALL_C3_ORIGINAL = 100
N_LOTES_ORIGINAL = 557

st.set_page_config(
    page_title="CIMA — Demo",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLASS_INFO = {
    0: {"label": "C1 — Merma Negativa", "desc": "Ganancia de masa. Condición óptima de operación.", "merma": "< 0%"},
    1: {"label": "C2 — Merma Baja", "desc": "Merma aceptable (0 – 0.35%). Proceso dentro de norma.", "merma": "0 – 0.35%"},
    2: {"label": "C3 — Merma Alta", "desc": "Merma elevada (> 0.35%). Se requiere intervención correctiva.", "merma": "> 0.35%"},
}
CLASES_CORTAS = ["C1 Negativa", "C2 Baja", "C3 Alta"]


def nombre(v: str) -> str:
    return f"{VAR_META[v]['label']} ({VAR_META[v]['tag']})"


# ─────────────────────────────────────────────
#  MODELO Y DATOS
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Cargando modelo Random Forest...")
def load_model():
    try:
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
        bundle["model"].predict(np.zeros((1, len(FEATURE_COLS))))
        return bundle
    except Exception:
        # Si el .pkl falta o no es compatible con la versión instalada de
        # scikit-learn, se reentrena el modelo de demo (tarda unos segundos).
        from scripts.generar_sinteticos import construir_bundle
        bundle, _ = construir_bundle()
        return bundle


@st.cache_data
def load_demo():
    return pd.read_csv(DEMO_PATH)


bundle = load_model()
rf_model = bundle["model"]
RANGOS = bundle["rangos"]
IMP = dict(zip(FEATURE_COLS, rf_model.feature_importances_ * 100))
CRITICAS = sorted(FEATURE_COLS, key=lambda v: -IMP[v])[:5]
df_demo = load_demo()
LOTE_INICIAL = "L-035"  # lote de merma alta bien clasificado, para la vista inicial


def leer_archivo(uploaded_file) -> pd.DataFrame:
    """Lee un CSV/XLSX con lecturas de un lote (columnas V01..V15 o T-01, R-01, ...)."""
    if uploaded_file.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
    df.columns = [str(c).strip() for c in df.columns]
    por_tag = {VAR_META[v]["tag"]: v for v in FEATURE_COLS}
    df = df.rename(columns=por_tag)
    cols = [v for v in FEATURE_COLS if v in df.columns]
    df = df[cols].apply(pd.to_numeric, errors="coerce").dropna(how="all")
    return df


# ─────────────────────────────────────────────
#  CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .header-bar { padding-bottom:12px; border-bottom:1px solid #e0e0e0; margin-bottom:4px; }
    .main-title { font-size:1.4rem; font-weight:600; color:#1a1a1a; margin:0; line-height:1.2; }
    .sub-title  { font-size:0.80rem; color:#6c757d; margin:0; margin-top:2px; }
    .demo-badge { display:inline-block; background:#e7f1ff; color:#084298; border-radius:10px;
                  padding:2px 10px; font-size:.75rem; font-weight:600; margin-left:8px; vertical-align:middle; }

    .clase-box { border-radius:8px; padding:18px 24px; font-size:1.35rem; font-weight:600; margin-top:8px; }
    .clase-C1  { background:#d1e7dd; color:#0f5132; border-left:5px solid #198754; }
    .clase-C2  { background:#fff3cd; color:#664d03; border-left:5px solid #ffc107; }
    .clase-C3  { background:#f8d7da; color:#842029; border-left:5px solid #dc3545; }

    .alert-green { background:#d1e7dd; border-radius:6px; padding:10px 14px; color:#0f5132; margin:8px 0; font-size:.9rem; }
    .alert-amber { background:#fff3cd; border-radius:6px; padding:10px 14px; color:#664d03; margin:8px 0; font-size:.9rem; }
    .alert-red   { background:#f8d7da; border-radius:6px; padding:10px 14px; color:#842029; margin:8px 0; font-size:.9rem; }

    .metric-card       { background:#f8f9fa; border-radius:8px; padding:12px 16px; border-left:4px solid #198754; margin-bottom:8px; }
    .metric-card.amber { border-left-color:#fd7e14; }
    .metric-card.red   { border-left-color:#dc3545; }
    .imp-chip { display:inline-block; background:#e8f4ea; color:#0f5132; border-radius:10px; padding:1px 7px; font-size:.72rem; font-weight:600; }

    section[data-testid="stSidebar"] { background-color:#f8fdf9; }
    div[data-testid="stMetric"] label { font-size:0.78rem !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  ESTADO DE SESIÓN
# ─────────────────────────────────────────────
def fijar_valores(valores: dict) -> None:
    """Actualiza los valores base y los widgets que los muestran."""
    st.session_state.valores = {v: float(valores[v]) for v in FEATURE_COLS}
    for v in FEATURE_COLS:
        st.session_state[f"adj_{v}"] = st.session_state.valores[v]
        st.session_state[f"man_{v}"] = st.session_state.valores[v]


def valores_lote(lote_id: str) -> dict:
    fila = df_demo.loc[df_demo["Lote"] == lote_id].iloc[0]
    return {v: float(fila[v]) for v in FEATURE_COLS}


def on_lote_change():
    st.session_state.lote_actual = st.session_state.lote_sel
    fijar_valores(valores_lote(st.session_state.lote_actual))


def restablecer():
    fijar_valores(valores_lote(st.session_state.lote_actual))


if "valores" not in st.session_state:
    st.session_state.lote_actual = LOTE_INICIAL
    fijar_valores(valores_lote(st.session_state.lote_actual))
    st.session_state.df_lote = None
    st.session_state.archivo = None


def input_variable(v: str, key: str, etiqueta_imp: bool = False):
    m = VAR_META[v]
    actual = st.session_state.get(key, st.session_state.valores[v])
    st.session_state[key] = float(np.clip(actual, m["min"], m["max"]))
    extra = f"  [{IMP[v]:.1f}%]" if etiqueta_imp else ""
    return st.sidebar.number_input(
        f"{nombre(v)} ({m['unit']}){extra}",
        min_value=float(m["min"]), max_value=float(m["max"]),
        step=float(m["step"]), format="%.2f", key=key,
    )


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.markdown("**Planta de aglomerado — Empresa cafetalera**")
st.sidebar.caption("Demo con datos sintéticos")
modo = st.sidebar.radio(
    "Modo de entrada:",
    ["Lotes de ejemplo", "Cargar archivo", "Ingresar manualmente"],
)
st.sidebar.markdown("---")

if modo == "Lotes de ejemplo":
    st.session_state.lote_sel = st.session_state.lote_actual
    st.sidebar.selectbox(
        "Selecciona un lote (50 lotes sintéticos):",
        df_demo["Lote"].tolist(), key="lote_sel", on_change=on_lote_change,
    )
    fuente = f"lote sintético {st.session_state.lote_actual}"

elif modo == "Cargar archivo":
    st.sidebar.markdown("**Sube un CSV o Excel con las lecturas de un lote:**")
    uploaded = st.sidebar.file_uploader(
        "Archivo", type=["csv", "xlsx"], label_visibility="collapsed",
    )
    st.sidebar.caption("Columnas: V01…V15 o sus etiquetas (T-01, R-01, …). Se usa el promedio de las filas.")
    if uploaded is not None and uploaded.name != st.session_state.archivo:
        try:
            df_lote = leer_archivo(uploaded)
            if len(df_lote) == 0 or len(df_lote.columns) == 0:
                st.sidebar.error("No se encontraron columnas o filas válidas.")
            else:
                medias = df_lote.mean()
                nuevos = dict(st.session_state.valores)
                for v in df_lote.columns:
                    if not np.isnan(medias[v]):
                        nuevos[v] = float(np.clip(medias[v], VAR_META[v]["min"], VAR_META[v]["max"]))
                fijar_valores(nuevos)
                st.session_state.df_lote = df_lote
                st.session_state.archivo = uploaded.name
        except Exception as e:
            st.sidebar.error(f"Error al leer el archivo: {e}")
    if st.session_state.df_lote is not None:
        st.sidebar.success(f"{len(st.session_state.df_lote)} lecturas cargadas de {st.session_state.archivo}.")
    fuente = st.session_state.archivo or "sin archivo (valores actuales)"

if modo in ("Lotes de ejemplo", "Cargar archivo"):
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Ajuste fino de variables críticas:**")
    st.sidebar.caption("Simula cambios sobre los valores del lote.")
    valores = dict(st.session_state.valores)
    for v in CRITICAS:
        valores[v] = input_variable(v, f"adj_{v}")
else:
    st.sidebar.markdown("**Ingresa las lecturas del proceso:**")
    valores = {}
    for v in FEATURE_COLS:
        valores[v] = input_variable(v, f"man_{v}", etiqueta_imp=True)
    st.sidebar.button(
        "Restablecer al lote seleccionado", width="stretch",
        on_click=restablecer,
    )
    fuente = "captura manual"

# ─────────────────────────────────────────────
#  PREDICCIÓN
# ─────────────────────────────────────────────
X_input = np.array([[valores[v] for v in FEATURE_COLS]])
proba = rf_model.predict_proba(X_input)[0]
pred = int(np.argmax(proba))
info = CLASS_INFO[pred]


def var_status(var, val):
    r = RANGOS[var]
    if r["C1"][0] <= val <= r["C1"][1]:
        return "C1"
    if r["C2"][0] <= val <= r["C2"][1]:
        return "C2"
    return "fuera"


statuses = {v: var_status(v, valores[v]) for v in FEATURE_COLS}
n_fuera = sum(1 for s in statuses.values() if s == "fuera")
n_c1 = sum(1 for s in statuses.values() if s == "C1")
top2 = " y ".join(nombre(v) for v in CRITICAS[:2])

# ─────────────────────────────────────────────
#  ENCABEZADO
# ─────────────────────────────────────────────
st.markdown(
    '<div class="header-bar">'
    '<p class="main-title">CIMA — Control Inteligente de Merma en Aglomerado'
    '<span class="demo-badge">DEMO · DATOS SINTÉTICOS</span></p>'
    f'<p class="sub-title">Random Forest · 500 árboles · 15 variables de proceso | Fuente: {fuente}</p>'
    '</div>',
    unsafe_allow_html=True,
)
st.info(
    f"Esta demo usa datos **sintéticos** y un modelo de demostración (OOB {bundle['oob']*100:.1f}%). "
    f"El modelo original, entrenado con {N_LOTES_ORIGINAL} lotes reales de producción, obtuvo "
    f"**{OOB_ORIGINAL}% de exactitud OOB** y **{RECALL_C3_ORIGINAL}% de recall en merma alta**. "
    "Variables, rangos y reglas son ilustrativos.",
)

col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Clasificación", CLASES_CORTAS[pred])
col_m2.metric("Variables en rango C1", f"{n_c1} / 15")
col_m3.metric("Variables fuera de rango", f"{n_fuera} / 15")
st.divider()

# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Resultado del lote",
    "Lotes y datos cargados",
    "Variables del proceso",
    "Reglas para operador",
    "Rangos óptimos",
])

# ══ TAB 1 — RESULTADO ══════════════════════════
with tab1:
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("#### Clasificación del lote")
        st.markdown(
            f'<div class="clase-box clase-C{pred+1}">{info["label"]}<br>'
            f'<span style="font-size:.9rem;font-weight:400">{info["merma"]}</span></div>',
            unsafe_allow_html=True)
        st.markdown(f"*{info['desc']}*")
        if pred == 0:
            st.markdown('<div class="alert-green"><b>Proceso en condición óptima.</b> Mantener los parámetros actuales.</div>', unsafe_allow_html=True)
        elif pred == 1:
            st.markdown(f'<div class="alert-amber"><b>Merma baja.</b> Revisar {top2} para alcanzar condición C1.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="alert-red"><b>Merma alta detectada.</b> Se requiere acción correctiva inmediata.</div>', unsafe_allow_html=True)

        if modo == "Lotes de ejemplo":
            fila = df_demo.loc[df_demo["Lote"] == st.session_state.lote_actual].iloc[0]
            st.caption(
                f"Merma simulada del lote {fila['Lote']}: {fila['Merma_pct']:.2f}% "
                f"→ clase real {CLASES_CORTAS[int(fila['Clase'])]}."
            )

    with c2:
        st.markdown("#### Probabilidad por clase")
        df_p = pd.DataFrame({
            "Clase": ["C1 Negativa  (< 0%)", "C2 Baja  (0–0.35%)", "C3 Alta  (> 0.35%)"],
            "Probabilidad (%)": [round(p * 100, 1) for p in proba],
        })
        st.bar_chart(df_p.set_index("Clase"), color=["#198754"], horizontal=True)

    st.divider()
    st.markdown("#### Importancia de variables — modelo Random Forest (demo)")
    df_imp = pd.DataFrame({
        "Variable": [VAR_META[v]["label"] for v in FEATURE_COLS],
        "Etiqueta": [VAR_META[v]["tag"] for v in FEATURE_COLS],
        "Importancia (%)": [round(IMP[v], 2) for v in FEATURE_COLS],
        "Valor actual": [round(valores[v], 2) for v in FEATURE_COLS],
        "Unidad": [VAR_META[v]["unit"] for v in FEATURE_COLS],
    }).sort_values("Importancia (%)", ascending=False)
    st.dataframe(df_imp, width="stretch", hide_index=True,
                 column_config={"Importancia (%)": st.column_config.ProgressColumn(
                     "Importancia (%)", min_value=0, max_value=30, format="%.2f%%")})

# ══ TAB 2 — LOTES ══════════════════════════════
with tab2:
    if modo == "Cargar archivo" and st.session_state.df_lote is not None:
        df_lote = st.session_state.df_lote
        st.markdown(f"#### Lecturas del archivo — {len(df_lote)} filas")
        completo = pd.DataFrame([{v: r.get(v, valores[v]) for v in FEATURE_COLS} for _, r in df_lote.iterrows()])
        preds = rf_model.predict(completo[FEATURE_COLS].values)
        df_show = df_lote.rename(columns={v: VAR_META[v]["tag"] for v in FEATURE_COLS}).copy()
        df_show["Clasificación RF"] = [CLASES_CORTAS[int(p)] for p in preds]
        st.dataframe(df_show.round(2), width="stretch")
    else:
        st.markdown(f"#### Lotes sintéticos de ejemplo — {len(df_demo)} lotes")
        st.caption("Cada fila es un lote simulado. 'Clase real' sale de la merma simulada; 'Clasificación RF' es la predicción del modelo.")
        preds = rf_model.predict(df_demo[FEATURE_COLS].values)
        df_show = df_demo.rename(columns={v: VAR_META[v]["tag"] for v in FEATURE_COLS}).copy()
        df_show["Clase real"] = [CLASES_CORTAS[int(c)] for c in df_demo["Clase"]]
        df_show["Clasificación RF"] = [CLASES_CORTAS[int(p)] for p in preds]
        df_show = df_show.drop(columns=["Clase"])
        st.dataframe(df_show, width="stretch", hide_index=True)
        acierto = (preds == df_demo["Clase"].values).mean() * 100
        st.caption(f"Coincidencia del modelo demo con la clase simulada en estos 50 lotes: {acierto:.0f}%.")

    st.markdown("#### Resumen")
    conteo = pd.Series([CLASES_CORTAS[int(p)] for p in preds]).value_counts()
    c1b, c2b, c3b = st.columns(3)
    c1b.metric("C1 Negativa", int(conteo.get("C1 Negativa", 0)))
    c2b.metric("C2 Baja", int(conteo.get("C2 Baja", 0)))
    c3b.metric("C3 Alta", int(conteo.get("C3 Alta", 0)))
    plantilla = df_demo.head(5)[FEATURE_COLS].rename(columns={v: VAR_META[v]["tag"] for v in FEATURE_COLS})
    st.download_button(
        "Descargar plantilla CSV para 'Cargar archivo'",
        plantilla.to_csv(index=False).encode("utf-8"),
        file_name="plantilla_lote.csv", mime="text/csv",
    )

# ══ TAB 3 — VARIABLES ══════════════════════════
with tab3:
    st.markdown("#### Estado de variables vs rango C1 (merma negativa)")
    st.caption("Verde: dentro de rango C1 | Amarillo: rango C2 aceptable | Rojo: fuera de rango")
    cols = st.columns(3)
    color_map = {"C1": "green", "C2": "amber", "fuera": "red"}

    def hint(var, s):
        if s == "fuera":
            return "Fuera de rango óptimo"
        return f"Rango {s}: {RANGOS[var][s][0]} – {RANGOS[var][s][1]}"

    orden = sorted(FEATURE_COLS, key=lambda v: -IMP[v])
    for i, var in enumerate(orden):
        m = VAR_META[var]
        s = statuses[var]
        with cols[i % 3]:
            st.markdown(
                f'<div class="metric-card {color_map[s]}">'
                f'<small style="color:#6c757d">{nombre(var)} '
                f'<span class="imp-chip">{IMP[var]:.1f}%</span></small><br>'
                f'<b style="font-size:1.25rem">{valores[var]:.2f}</b> <small>{m["unit"]}</small><br>'
                f'<small style="color:#6c757d">{hint(var, s)}</small></div>',
                unsafe_allow_html=True)

    st.divider()
    if n_fuera >= 2:
        st.markdown(f'<div class="alert-red"><b>{n_fuera} variables fuera del rango óptimo.</b> Revisar {top2} con prioridad.</div>', unsafe_allow_html=True)
    elif n_fuera == 1:
        st.markdown(f'<div class="alert-amber"><b>1 variable fuera de rango.</b> Monitorear. Si es {top2}, actuar de inmediato.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert-green"><b>Proceso estable.</b> {n_c1}/15 variables dentro del rango C1.</div>', unsafe_allow_html=True)

# ══ TAB 4 — REGLAS ═════════════════════════════
with tab4:
    st.markdown("#### Reglas de decisión para el operador")
    st.caption("Ilustrativas: se derivan de los rangos C1 del modelo de demostración, no de la planta real.")
    for v in CRITICAS:
        m = VAR_META[v]
        lo, hi = RANGOS[v]["C1"]
        lo3, hi3 = RANGOS[v]["C3"]
        with st.expander(f"{nombre(v)}  [{IMP[v]:.1f}% importancia]"):
            st.markdown(
                f"Mantener entre **{lo} – {hi} {m['unit']}** (rango intercuartílico de los lotes C1). "
                f"En los lotes con merma alta (C3) esta variable se ubicó entre {lo3} y {hi3} {m['unit']}."
            )

    st.divider()
    st.markdown("#### Pasos si el modelo clasifica C3 — Merma Alta")
    pasos = "\n".join(
        f"{i}. Verificar **{nombre(v)}** y llevarla al rango {RANGOS[v]['C1'][0]} – {RANGOS[v]['C1'][1]} {VAR_META[v]['unit']}"
        for i, v in enumerate(CRITICAS[:4], start=1)
    )
    st.markdown(pasos + "\n5. Si las anteriores están en rango y el modelo mantiene C3, revisar el resto de variables en la pestaña *Variables del proceso*.")

# ══ TAB 5 — RANGOS ═════════════════════════════
with tab5:
    st.markdown(f"#### Rangos IQR por clase — {bundle['n_entrenamiento']} lotes sintéticos")
    st.caption("Rango intercuartílico (Q1 – Q3): el 50% central de los lotes en cada clase.")
    rows = []
    for v in FEATURE_COLS:
        r = RANGOS[v]
        rows.append({
            "Variable": VAR_META[v]["label"],
            "Etiqueta": VAR_META[v]["tag"],
            "Unidad": VAR_META[v]["unit"],
            "Importancia (%)": round(IMP[v], 2),
            "C1 Negativa": f"{r['C1'][0]} – {r['C1'][1]}",
            "C2 Baja": f"{r['C2'][0]} – {r['C2'][1]}",
            "C3 Alta": f"{r['C3'][0]} – {r['C3'][1]}",
            "Valor actual": round(valores[v], 2),
        })
    df_r = pd.DataFrame(rows).sort_values("Importancia (%)", ascending=False)
    st.dataframe(df_r, width="stretch", hide_index=True,
                 column_config={"Importancia (%)": st.column_config.ProgressColumn(
                     "Importancia (%)", min_value=0, max_value=30, format="%.2f%%")})

st.divider()
st.caption("CIMA · Demo pública con datos sintéticos · Desarrollado por Roberto Carlos Benítez Rodríguez")
