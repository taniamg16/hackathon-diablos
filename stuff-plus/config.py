# Rutas, constantes y listas de features que comparten todos los scripts.
# Si mueves el parquet a otra carpeta solo hay que cambiar DATA.
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# el parquet de ISAC junto a los scripts; si no esta, el que trae el repo en modelo/
DATA = ROOT / "stuff_model_df.parquet"
if not DATA.exists():
    DATA = ROOT.parent / "modelo" / "stuff_model_df.parquet"
OUT = ROOT / "outputs"
FIGS = OUT / "figs"
MODELS = ROOT / "models"
for p in (OUT, FIGS, MODELS):
    p.mkdir(exist_ok=True)

SEED = 42

# Pesos lineales en carreras sobre el promedio, estimados con datos de la LMB (Dia 2,
# src/build_targets.py, reports/dia2/linear_weights.csv): OLS sin intercepto de las carreras
# por media entrada sobre los eventos (31,693 medias entradas, R2 = 0.765), re-centrados para
# que el PA promedio valga 0. Como en esa regresion, el error cuenta como out (no es culpa del
# pitcher). Antes usabamos los de MLB (The Book): Out -0.299, BB 0.323, 1B 0.475, HR 1.397.
LW = {
    "Out": -0.259, "Strikeout": -0.259, "FieldersChoice": -0.259, "Sacrifice": -0.259,
    "Error": -0.259, "Walk": 0.241, "HitByPitch": 0.290,
    "Single": 0.385, "Double": 0.672, "Triple": 0.958, "HomeRun": 1.266,
}
OUTS = {"Out", "Strikeout", "FieldersChoice", "Sacrifice"}

# El dataset no trae estadio, solo el bucket de altitud. Segun el conteo de juegos del Dia 1
# (reports/dia1_limpieza.md, seccion 4b), Extreme agrupa ~5 estadios de gran altitud, no solo
# el Harp Helu; lo usamos como el entorno de Harp Helu sabiendo que es una aproximacion.
ALT_CODE = {"No Altitude": 0, "Medium Altitude": 1, "Extreme Altitude": 2}
ALT_NOMBRE = {0: "Nivel del mar", 1: "Altitud media", 2: "Harp Helú (altitud extrema)"}
ALT_METROS = {0: 150, 1: 1700, 2: 2240}   # altitud aproximada representativa de cada bucket

PITCH_TYPES = ["Four-Seam", "Sinker", "Cutter", "Slider", "Curveball", "Changeup", "Splitter"]
PITCH_CODE = {p: i for i, p in enumerate(PITCH_TYPES)}
PITCH_ABREV = {"Four-Seam": "FF", "Sinker": "SI", "Cutter": "CT", "Slider": "SL",
               "Curveball": "CU", "Changeup": "CH", "Splitter": "FS"}
FASTBALLS = ["Four-Seam", "Sinker", "Cutter"]

# Zona de strike que usa el dataset (pies). Sale de los limites de in_strike_zone.
ZONA_LADO = 0.708
ZONA_ABAJO, ZONA_ARRIBA = 1.62, 3.21

# Capa 1: solo fisica en el release + arsenal + entorno. Sin zona, conteo ni bateador.
STUFF_FEATS = [
    "RelSpeed", "InducedVertBreak", "hb_arm", "SpinRate", "axis_m",
    "RelHeight", "rel_side_arm", "Extension", "mov_total", "mov_por_rpm",
    "velo_diff_fb", "ivb_diff_fb", "hb_diff_fb", "rel_dist_fb", "usage",
    "throws_L", "alt",
]
# Capa 2: solo ubicacion + conteo + lados, condicionado al tipo de pitch.
LOC_FEATS = [
    "loc_side_b", "PlateLocHeight", "in_zone", "zona", "Balls", "Strikes",
    "batter_L", "throws_L", "same_side", "pitch_code",
]
# Capa 3: todo junto, mas la secuencia (pitch anterior).
PITCHING_FEATS = STUFF_FEATS + [
    "loc_side_b", "PlateLocHeight", "in_zone", "zona", "Balls", "Strikes",
    "batter_L", "same_side", "pitch_code", "prev_code", "velo_diff_prev",
]
CATEGORICAS = ["alt", "zona", "pitch_code", "prev_code"]

# Parametros de LightGBM (API nativa). Hojas grandes porque el target es muy ruidoso;
# el numero de arboles lo decide early stopping sobre pitchers apartados.
LGB_BASE = dict(learning_rate=0.03, num_leaves=31, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=10, verbose=-1, seed=SEED, num_threads=0)
LGB_REG = dict(LGB_BASE, objective="regression", min_data_in_leaf=1000)
LGB_CLF = dict(LGB_BASE, objective="binary", min_data_in_leaf=500)
MAX_ROUNDS, EARLY_STOP = 2000, 100
