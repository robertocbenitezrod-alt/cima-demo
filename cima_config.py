"""Configuración compartida de la demo: variables genéricas y clases de merma."""

FEATURE_COLS = [f"V{i:02d}" for i in range(1, 16)]

# Nombres, unidades y rangos genéricos (no corresponden a los de la planta original).
# media/sd se usan solo para simular datos; min/max limitan las entradas de la app.
VAR_META = {
    "V01": {"tag": "T-01", "label": "Temp. de camisa de cámara", "unit": "°C",    "media": 74.0,  "sd": 2.5,  "min": 60.0,  "max": 90.0,  "step": 0.1},
    "V02": {"tag": "R-01", "label": "Rotación de circulación",   "unit": "%",     "media": 92.0,  "sd": 4.0,  "min": 60.0,  "max": 100.0, "step": 0.5},
    "V03": {"tag": "R-02", "label": "Rotación de alimentación",  "unit": "%",     "media": 52.0,  "sd": 8.0,  "min": 25.0,  "max": 95.0,  "step": 0.5},
    "V04": {"tag": "P-01", "label": "Presión de vapor",          "unit": "bar",   "media": 6.2,   "sd": 0.35, "min": 4.0,   "max": 9.0,   "step": 0.01},
    "V05": {"tag": "P-02", "label": "Presión de vacío en cámara","unit": "mbar",  "media": -1.4,  "sd": 0.35, "min": -3.0,  "max": 0.5,   "step": 0.01},
    "V06": {"tag": "P-03", "label": "Presión de inyección de agua","unit": "bar", "media": 3.5,   "sd": 1.5,  "min": 0.0,   "max": 14.0,  "step": 0.1},
    "V07": {"tag": "T-02", "label": "Temp. de difusor",          "unit": "°C",    "media": 60.0,  "sd": 2.0,  "min": 45.0,  "max": 75.0,  "step": 0.1},
    "V08": {"tag": "F-01", "label": "Caudal por boquilla",       "unit": "L/h",   "media": 14.0,  "sd": 2.5,  "min": 5.0,   "max": 30.0,  "step": 0.1},
    "V09": {"tag": "R-03", "label": "Velocidad de disco aglomerador","unit": "%", "media": 68.0,  "sd": 7.0,  "min": 35.0,  "max": 100.0, "step": 0.5},
    "V10": {"tag": "T-03", "label": "Temp. zonas 2 y 3",         "unit": "°C",    "media": 62.0,  "sd": 2.0,  "min": 45.0,  "max": 80.0,  "step": 0.1},
    "V11": {"tag": "T-04", "label": "Temp. zona 1",              "unit": "°C",    "media": 25.0,  "sd": 1.5,  "min": 10.0,  "max": 60.0,  "step": 0.1},
    "V12": {"tag": "P-04", "label": "Presión primaria",          "unit": "mbar",  "media": 240.0, "sd": 22.0, "min": 120.0, "max": 380.0, "step": 1.0},
    "V13": {"tag": "R-04", "label": "Potencia de soplador",      "unit": "%",     "media": 58.0,  "sd": 6.0,  "min": 30.0,  "max": 85.0,  "step": 0.5},
    "V14": {"tag": "T-05", "label": "Temp. de producto",         "unit": "°C",    "media": 48.0,  "sd": 2.0,  "min": 35.0,  "max": 60.0,  "step": 0.1},
    "V15": {"tag": "P-05", "label": "Presión secundaria",        "unit": "mbar",  "media": 95.0,  "sd": 12.0, "min": 40.0,  "max": 200.0, "step": 1.0},
}

UMBRAL_BAJA = 0.35  # % de merma que separa C2 de C3


def clasificar_merma(m: float) -> int:
    """0 = C1 merma negativa, 1 = C2 merma baja, 2 = C3 merma alta."""
    if m < 0:
        return 0
    return 1 if m <= UMBRAL_BAJA else 2
