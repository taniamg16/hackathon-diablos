"""
API de scoring de Stuff+, Location+ y Pitching+ (Hackathon ISAC 2026, Diablos Rojos).

Uso:
    from stuff_model import score, score_at_altitude
    out = score(df)                                   # condiciones observadas
    out = score_at_altitude(df, "Extreme Altitude")   # ¿cómo calificaría este pitch en altitud extrema?

`df` trae las columnas de data/processed/stuff_features.parquet (las del modelo que se califique) y,
para la escala plus, `year`. Para Location+/Pitching+ el xRV usa el conteo real (Balls, Strikes).

Los modelos finales (models/*_final.cbm) se entrenan con todos los datos; las constantes de la escala
plus (models/plus_constants.json) salen de las predicciones out-of-fold por pitcher (Día 4).
Convención: xRV positivo = bueno para el bateador; plus > 100 = mejor que la liga para el pitcher.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"

CLASSES = ["ball", "called_strike", "whiff", "foul", "hbp", "in_play_out", "single", "xbh", "hr"]
CAT_FEATURES = ["AutoPitchType", "PitcherThrows", "BatterSide", "altitude_category"]
MODEL_NAMES = {"stuff": "Stuff+", "location": "Location+", "pitching": "Pitching+"}
ALTITUDES = ["No Altitude", "Medium Altitude", "Extreme Altitude"]
MIN_PAIRS_FACTOR = 30  # tipos con menos pares usan el factor de "Todos"


# ---------------------------------------------------------------------------
# Features y tablas
# ---------------------------------------------------------------------------
@lru_cache
def feature_lists():
    fl = pd.read_csv(DATA / "feature_list.csv", encoding="utf-8-sig")
    return {m: fl.loc[fl["modelos"].str.split("|").apply(lambda s: nombre in s), "feature"].tolist()
            for m, nombre in MODEL_NAMES.items()}


def prepare_X(df, model):
    """Matriz de features en el orden del modelo, con las categóricas como texto (CatBoost)."""
    X = df[feature_lists()[model]].copy()
    for c in CAT_FEATURES:
        if c in X:
            X[c] = X[c].astype(str)
    return X


@lru_cache
def run_value_tables():
    rv = pd.read_csv(DATA / "run_values.csv")
    neutral = rv[rv["count"] == "neutral"].set_index("outcome_class")["run_value"].reindex(CLASSES)
    by_count = rv[rv["count"] != "neutral"].pivot(index="count", columns="outcome_class",
                                                    values="run_value").reindex(columns=CLASSES)
    return neutral.to_numpy(), by_count


def xrv_from_probs(P, model, df=None):
    """xRV = Σ p(clase) × run value(clase). Stuff+ usa valores neutrales; Location+/Pitching+ los del conteo."""
    P = np.asarray(P, float)
    neutral, by_count = run_value_tables()
    if model == "stuff":
        return P @ neutral
    cnt = df["Balls"].astype(int).astype(str) + "-" + df["Strikes"].astype(int).astype(str)
    V = by_count.reindex(cnt).to_numpy()
    return (P * V).sum(axis=1)


@lru_cache
def plus_constants():
    with open(MODELS / "plus_constants.json", encoding="utf-8") as f:
        return json.load(f)


def plus_from_xrv(xrv, model, year=None):
    """plus = 100 + 10 × z, z = −(xRV − media_temporada) / sd_temporada. Sin normalizar por altitud."""
    k = plus_constants()[model]
    xrv = np.asarray(xrv, float)
    if year is None:
        mu, sd = k["all"]["mean"], k["all"]["sd"]
    else:
        yrs = pd.Series(year).astype(str).to_numpy()
        mu = np.array([k.get(y, k["all"])["mean"] for y in yrs])
        sd = np.array([k.get(y, k["all"])["sd"] for y in yrs])
    return 100 - 10 * (xrv - mu) / sd


@lru_cache
def load_model(model):
    from catboost import CatBoostClassifier
    m = CatBoostClassifier()
    m.load_model(str(MODELS / f"{model}_final.cbm"))
    return m


def predict_proba(model_obj, X):
    """Probabilidades en el orden CLASSES, sin importar cómo las guarde CatBoost."""
    P = model_obj.predict_proba(X)
    orden = [list(model_obj.classes_).index(c) for c in CLASSES]
    return P[:, orden]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score(df, model="stuff", model_obj=None):
    """Probabilidades de cada clase, xRV y escala plus con las condiciones observadas."""
    m = model_obj if model_obj is not None else load_model(model)
    P = predict_proba(m, prepare_X(df, model))
    out = pd.DataFrame(P, columns=[f"p_{c}" for c in CLASSES], index=df.index)
    out["xrv"] = xrv_from_probs(P, model, df)
    out[f"{model}_plus"] = plus_from_xrv(out["xrv"], model, df["year"] if "year" in df else None)
    return out


@lru_cache
def movement_factors():
    """Factor de IVB y HB_arm de cada tipo y altitud relativo a No Altitude (= 1)."""
    mt = pd.read_csv(DATA / "movement_translation.csv")
    fac = {}
    for alt in ALTITUDES[1:]:
        sub = mt[mt["altitude_category"] == alt].set_index("AutoPitchType")
        for tipo, r in sub.iterrows():
            src = r if r["pares"] >= MIN_PAIRS_FACTOR else sub.loc["Todos"]
            fac[(tipo, alt)] = (float(src["ivb_factor"]), float(src["hb_factor"]))
    return fac


def _factor(tipos, alts, k):
    fac = movement_factors()
    return np.array([1.0 if a == "No Altitude" else fac.get((t, a), fac[("Todos", a)])[k]
                     for t, a in zip(tipos, alts)])


def translate_movement(df, altitude):
    """Lleva IVB y HB_arm de la altitud observada a `altitude` (factor_destino / factor_origen) y
    recalcula TotalBreak y las diferencias contra la recta. La recta de referencia se traduce con el
    factor de su propio tipo (columna fb_type; Four-Seam si no existe)."""
    if altitude not in ALTITUDES:
        raise ValueError(f"altitude debe ser una de {ALTITUDES}")
    out = df.copy()
    obs = df["altitude_category"].astype(str).to_numpy()
    tipo = df["AutoPitchType"].astype(str).to_numpy()
    fb = (df["fb_type"].astype(str).replace("nan", "Four-Seam") if "fb_type" in df
          else pd.Series("Four-Seam", index=df.index)).to_numpy()
    dest = np.full(len(df), altitude)
    for k, col, dcol in [(0, "InducedVertBreak", "ivb_diff_vs_fb"), (1, "HB_arm", "hb_diff_vs_fb")]:
        r_pitch = _factor(tipo, dest, k) / _factor(tipo, obs, k)
        r_fb = _factor(fb, dest, k) / _factor(fb, obs, k)
        nuevo = df[col].to_numpy() * r_pitch
        if dcol in df:
            ref = df[col].to_numpy() - df[dcol].to_numpy()
            out[dcol] = nuevo - ref * r_fb
            out.loc[df[dcol].eq(0).to_numpy() & (tipo == fb), dcol] = 0.0  # la recta principal sigue en 0
        out[col] = nuevo
    out["TotalBreak"] = np.hypot(out["InducedVertBreak"], out["HB_arm"])
    return out


def score_at_altitude(df, altitude, model="stuff", translate=True, set_category=True, model_obj=None):
    """Califica los pitches como si se lanzaran en `altitude`. Los pitches que ya están en esa altitud
    no cambian. translate/set_category permiten separar el efecto del movimiento y el de la categoría."""
    x = translate_movement(df, altitude) if translate else df.copy()
    if set_category:
        x["altitude_category"] = altitude
    return score(x, model, model_obj)
