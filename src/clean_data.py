"""
Día 1 - Limpieza del dataset pitch-by-pitch LMB 2024-2026 (Hackathon ISAC 2026, Stuff+).

Uso (desde la carpeta del proyecto):
    python src/clean_data.py                       # usa modelo/stuff_model_df.parquet
    python src/clean_data.py ruta/al/archivo.parquet

Genera:
    data/processed/stuff_clean.parquet   dataset limpio
    data/processed/columns_final.csv     diccionario final (tipo, descripción, rol, redundancia)
    reports/perfil/*.csv                 perfil del dataset crudo (tarea 1)
    reports/evidencia/*.csv              evidencia para organizadores (tarea 4)
    reports/limpieza_log.json            conteos de cada regla de limpieza

No modifica los archivos originales. No usa ningún servicio externo.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "modelo" / "stuff_model_df.parquet"
OUT_DATA = ROOT / "data" / "processed"
OUT_PERFIL = ROOT / "reports" / "perfil"
OUT_EVID = ROOT / "reports" / "evidencia"
for d in (OUT_DATA, OUT_PERFIL, OUT_EVID):
    d.mkdir(parents=True, exist_ok=True)

ALT_ORDEN = ["No Altitude", "Medium Altitude", "Extreme Altitude"]
HANDS = ["Right", "Left"]
LOG = {"archivo_crudo": str(RAW.relative_to(ROOT)) if RAW.is_relative_to(ROOT) else str(RAW)}


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# 0. Carga
# ---------------------------------------------------------------------------
if not RAW.exists():
    sys.exit(f"Falta el dataset: descarga stuff_model_df.parquet de ISAC y ponlo en modelo/ (se buscó en {RAW})")
raw = pd.read_parquet(RAW)
# Las columnas dictionary de parquet llegan como category con niveles vacíos
# (p.ej. BallIntentional = 0); se pasan a texto para que los conteos sean reales.
for c in raw.columns:
    if isinstance(raw[c].dtype, pd.CategoricalDtype):
        n_na = raw[c].isna().sum()
        raw[c] = raw[c].astype("str")
        assert raw[c].isna().sum() == n_na, c
log(f"Crudo: {raw.shape[0]:,} filas x {raw.shape[1]} columnas")

# ---------------------------------------------------------------------------
# 1. Perfil del dataset completo (crudo)
# ---------------------------------------------------------------------------
perfil = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "n_faltantes": raw.isna().sum(),
    "pct_faltantes": (raw.isna().mean() * 100).round(3),
    "n_unicos": raw.nunique(dropna=True),
})
perfil.index.name = "columna"
perfil.to_csv(OUT_PERFIL / "columnas_crudo.csv")

for c in ["altitude_category", "AutoPitchType", "PitchCall", "play_result"]:
    ct = pd.crosstab(raw[c].fillna("<vacío>"), raw["year"], margins=True, margins_name="Total")
    ct.to_csv(OUT_PERFIL / f"anio_x_{c}.csv")

iz = raw[raw["in_strike_zone"] == 1]
LOG["perfil"] = {
    "filas": int(len(raw)),
    "columnas": int(raw.shape[1]),
    "pitchuid_duplicados": int(raw["PitchUID"].duplicated().sum()),
    "anios": [int(raw["year"].min()), int(raw["year"].max())],
    "juegos": int(raw["game_anon_id"].nunique()),
    "pitchers": int(raw["pitcher_anon_id"].nunique()),
    "bateadores": int(raw["batter_anon_id"].nunique()),
    "memoria_gb": round(raw.memory_usage(deep=True).sum() / 1e9, 2),
    "is_hit_by_pitch_suma": float(raw["is_hit_by_pitch"].sum()),
    "pitchcall_hbp": int(raw["PitchCall"].eq("HitByPitch").sum()),
    "in_strike_zone_pct": round(float(raw["in_strike_zone"].mean()) * 100, 1),
    "in_strike_zone_lado_max": round(float(iz["PlateLocSide"].abs().max()), 3),
    "in_strike_zone_alto": [round(float(iz["PlateLocHeight"].min()), 3), round(float(iz["PlateLocHeight"].max()), 3)],
    "hit_type_no_inplay": int((raw["hit_type"].notna() & raw["PitchCall"].ne("InPlay")).sum()),
    "hit_type_no_inplay_por_pitchcall": raw.loc[raw["hit_type"].notna() & raw["PitchCall"].ne("InPlay"), "PitchCall"]
    .value_counts().to_dict(),
    "inplay_sin_hit_type": int((raw["hit_type"].isna() & raw["PitchCall"].eq("InPlay")).sum()),
    "exitspeed_no_inplay": int((raw["ExitSpeed"].notna() & raw["PitchCall"].ne("InPlay")).sum()),
    "is_swing_inconsistente": raw.loc[raw["is_swing"].eq(1) & raw["PitchCall"].isin(
        ["BallCalled", "BallinDirt", "StrikeCalled", "HitByPitch", "Undefined"]), "PitchCall"].value_counts().to_dict(),
    "hbp_con_play_result_walk": int((raw["PitchCall"].eq("HitByPitch") & raw["play_result"].eq("Walk")).sum()),
    "effectivevelo_dtype": str(raw["EffectiveVelo"].dtype),
    "y0_rango": [float(raw["y0"].min()), float(raw["y0"].max())],
    "trayectoria_medias": raw[[c for c in raw.columns if c.startswith("PitchTrajectory")]
                              + ["x0", "z0", "vy0"]].mean().round(2).to_dict(),
    "pitcher_id_vacio": int(raw["pitcher_anon_id"].isna().sum()),
    "batter_id_vacio": int(raw["batter_anon_id"].isna().sum()),
    "catcher_id_vacio": int(raw["catcher_anon_id"].isna().sum()),
    "PitcherThrows": raw["PitcherThrows"].value_counts(dropna=False).to_dict(),
    "BatterSide": raw["BatterSide"].value_counts(dropna=False).to_dict(),
    "AutoPitchType": raw["AutoPitchType"].value_counts(dropna=False).to_dict(),
    "PitchCall": raw["PitchCall"].value_counts(dropna=False).to_dict(),
    "play_result": raw["play_result"].value_counts(dropna=False).to_dict(),
    "altitude_category": raw["altitude_category"].value_counts(dropna=False).to_dict(),
}
LOG["perfil"] = {k: ({str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else v)
                 for k, v in LOG["perfil"].items()}

df = raw.copy()
del raw
pasos = []  # (regla, filas eliminadas, filas restantes)


def paso(nombre, antes):
    pasos.append({"regla": nombre, "eliminadas": int(antes - len(df)), "restantes": int(len(df))})
    log(f"  {nombre}: -{antes - len(df):,} -> {len(df):,}")


log("Limpieza:")
# ---------------------------------------------------------------------------
# 2a. PitchUID duplicados
# ---------------------------------------------------------------------------
n = len(df)
df = df.drop_duplicates(subset="PitchUID", keep="first")
paso("a. PitchUID duplicado", n)

# ---------------------------------------------------------------------------
# 2b. EffectiveVelo -> numérico
# ---------------------------------------------------------------------------
ev_na_antes = int(df["EffectiveVelo"].isna().sum())
df["EffectiveVelo"] = pd.to_numeric(df["EffectiveVelo"], errors="coerce")
LOG["effectivevelo_no_convertibles"] = int(df["EffectiveVelo"].isna().sum() - ev_na_antes)

# ---------------------------------------------------------------------------
# 2c. altitude_category: una categoría por juego; rellenar vacíos desde el juego
# ---------------------------------------------------------------------------
cats_juego = df.dropna(subset=["altitude_category"]).groupby("game_anon_id")["altitude_category"].agg(
    lambda s: sorted(s.unique()))
multi = cats_juego[cats_juego.str.len() > 1]
LOG["juegos_con_mas_de_una_altitud"] = {k: v for k, v in multi.items()}
pd.Series({k: "|".join(v) for k, v in multi.items()}, name="categorias").to_csv(
    OUT_EVID / "juegos_multi_altitud.csv", index_label="game_anon_id")
moda_juego = df.dropna(subset=["altitude_category"]).groupby("game_anon_id")["altitude_category"].agg(
    lambda s: s.value_counts().index[0])
vacia = df["altitude_category"].isna()
df.loc[vacia, "altitude_category"] = df.loc[vacia, "game_anon_id"].map(moda_juego)
LOG["altitud_vacia"] = int(vacia.sum())
LOG["altitud_rellenada"] = int((vacia & df["altitude_category"].notna()).sum())
juegos_sin_alt = sorted(df.loc[df["altitude_category"].isna(), "game_anon_id"].unique())
LOG["juegos_sin_altitud"] = juegos_sin_alt
n = len(df)
df = df[df["altitude_category"].notna()]
paso("c. altitude_category no recuperable", n)


# ---------------------------------------------------------------------------
# 2e. Tipos de pitch (antes de la mano, para no imputar con pitches que se van)
# ---------------------------------------------------------------------------
df["AutoPitchType"] = df["AutoPitchType"].replace({"Sweeper": "Slider", "TwoSeamFastBall": "Sinker"})
LOG["pitch_types_eliminados"] = df.loc[df["AutoPitchType"].isin(
    ["Other", "OneSeamFastBall", "Knuckleball", "Undefined"]) | df["AutoPitchType"].isna(),
    "AutoPitchType"].value_counts(dropna=False).to_dict()
n = len(df)
df = df[~df["AutoPitchType"].isin(["Other", "OneSeamFastBall", "Knuckleball", "Undefined"])
        & df["AutoPitchType"].notna()]
paso("e. AutoPitchType Other/OneSeam/Knuckle/Undefined", n)


# ---------------------------------------------------------------------------
# 2d. PitcherThrows / BatterSide
# ---------------------------------------------------------------------------
def moda_valida(col, id_col):
    """Mano más frecuente (Right/Left) por jugador; empates -> Right (mayoritaria en la liga)."""
    v = df[df[col].isin(HANDS) & df[id_col].notna()]
    ct = pd.crosstab(v[id_col], v[col]).reindex(columns=HANDS, fill_value=0)
    return pd.Series(np.where(ct["Left"] > ct["Right"], "Left", "Right"), index=ct.index), ct


# Pitcher
moda_p, ct_p = moda_valida("PitcherThrows", "pitcher_anon_id")
LOG["pitchers_con_ambas_manos"] = int(((ct_p > 0).sum(axis=1) > 1).sum())
mal_p = ~df["PitcherThrows"].isin(HANDS)
LOG["PitcherThrows_invalida"] = int(mal_p.sum())
df.loc[mal_p, "PitcherThrows"] = df.loc[mal_p, "pitcher_anon_id"].map(moda_p)
LOG["PitcherThrows_rellenada"] = int((mal_p & df["PitcherThrows"].isin(HANDS)).sum())
n = len(df)
df = df[df["PitcherThrows"].isin(HANDS)]
paso("d. PitcherThrows no recuperable", n)

# Bateador. "Switch" = faltante. Decisión propia: si el bateador aparece de ambos lados
# (switch hitter real, lado minoritario >= 10%), se le asigna el lado contrario a la mano
# del pitcher, que es como batea un ambidiestro; si no, su lado más frecuente.
moda_b, ct_b = moda_valida("BatterSide", "batter_anon_id")
switch_hitters = ct_b.index[(ct_b.min(axis=1) / ct_b.sum(axis=1)) >= 0.10]
LOG["bateadores_con_ambos_lados"] = int(((ct_b > 0).sum(axis=1) > 1).sum())
LOG["switch_hitters_umbral10"] = int(len(switch_hitters))
mal_b = ~df["BatterSide"].isin(HANDS)
LOG["BatterSide_invalida"] = df.loc[mal_b, "BatterSide"].value_counts(dropna=False).to_dict()
opuesto = df["PitcherThrows"].map({"Right": "Left", "Left": "Right"})
es_sw = df["batter_anon_id"].isin(switch_hitters)
df.loc[mal_b & es_sw, "BatterSide"] = opuesto[mal_b & es_sw]
df.loc[mal_b & ~es_sw, "BatterSide"] = df.loc[mal_b & ~es_sw, "batter_anon_id"].map(moda_b)
LOG["BatterSide_rellenada"] = int((mal_b & df["BatterSide"].isin(HANDS)).sum())
LOG["BatterSide_rellenada_switch"] = int((mal_b & es_sw).sum())
n = len(df)
df = df[df["BatterSide"].isin(HANDS)]
paso("d. BatterSide no recuperable", n)

# ---------------------------------------------------------------------------
# 2f-g. Resultados derivados
# ---------------------------------------------------------------------------
df["is_hbp"] = df["PitchCall"].eq("HitByPitch").astype("int8")
df["bb_type"] = df["hit_type"].where(df["PitchCall"].eq("InPlay"))

# ---------------------------------------------------------------------------
# 2h. Normalización al lado del brazo (zurdos con signo invertido)
# ---------------------------------------------------------------------------
zurdo = df["PitcherThrows"].eq("Left")
signo = np.where(zurdo, -1.0, 1.0)
df["HB_arm"] = df["HorzBreak"] * signo
df["RelSide_arm"] = df["RelSide"] * signo
df["SpinAxis_arm"] = np.where(zurdo, 360 - df["SpinAxis"], df["SpinAxis"])
df["HorzApprAngle_arm"] = df["HorzApprAngle"] * signo
df["HorzRelAngle_arm"] = df["HorzRelAngle"] * signo
df["pfxx_arm"] = df["pfxx"] * signo

# ---------------------------------------------------------------------------
# 2i. Zona estándar
# ---------------------------------------------------------------------------
df["in_zone_rb"] = ((df["PlateLocSide"].abs() <= 0.83)
                    & df["PlateLocHeight"].between(1.5, 3.5)).astype("int8")

# ---------------------------------------------------------------------------
# 2j. Física imposible -> bandera (no se borra)
# ---------------------------------------------------------------------------
REQ = ["RelSpeed", "SpinRate", "InducedVertBreak", "HorzBreak", "RelHeight", "RelSide", "Extension"]
reglas = {
    "faltante_requerido": df[REQ].isna().any(axis=1),
    "RelSpeed_fuera_50_105": (df["RelSpeed"] < 50) | (df["RelSpeed"] > 105),
    "SpinRate_fuera_300_3800": (df["SpinRate"] < 300) | (df["SpinRate"] > 3800),
    "Extension_fuera_3_9": (df["Extension"] < 3) | (df["Extension"] > 9),
    "RelHeight_fuera_2_8": (df["RelHeight"] < 2) | (df["RelHeight"] > 8),
}
for c in REQ:
    reglas[f"  falta_{c}"] = df[c].isna()
invalida = pd.concat([v for k, v in reglas.items() if not k.startswith("  ")], axis=1).any(axis=1)
df["valid_physics"] = ~invalida
LOG["valid_physics_reglas"] = {k.strip(): int(v.sum()) for k, v in reglas.items()}
LOG["valid_physics_false"] = int(invalida.sum())

# ---------------------------------------------------------------------------
# 2k. Resultado indefinido
# ---------------------------------------------------------------------------
df["valid_outcome"] = df["PitchCall"].ne("Undefined")
LOG["valid_outcome_false"] = int((~df["valid_outcome"]).sum())

# ---------------------------------------------------------------------------
# 2l. Columnas redundantes / inútiles
# ---------------------------------------------------------------------------
drop = [c for c in df.columns if c.startswith("PitchTrajectory")] + ["y0", "Tilt"]
df = df.drop(columns=drop)
LOG["columnas_eliminadas"] = drop

# Tipos compactos para categóricas
for c in ["PitcherThrows", "BatterSide", "altitude_category", "AutoPitchType", "PitchCall", "play_result",
          "KorBB", "hit_type", "bb_type", "Top/Bottom", "count"]:
    df[c] = df[c].astype("category")
df = df.reset_index(drop=True)

# ---------------------------------------------------------------------------
# 2m. Guardar
# ---------------------------------------------------------------------------
df.to_parquet(OUT_DATA / "stuff_clean.parquet", index=False)
LOG["pasos"] = pasos
LOG["final"] = {"filas": int(len(df)), "columnas": int(df.shape[1]),
                "filas_eliminadas_total": int(LOG["perfil"]["filas"] - len(df))}
log(f"Limpio: {len(df):,} filas x {df.shape[1]} columnas -> data/processed/stuff_clean.parquet")
log(f"valid_physics = False: {LOG['valid_physics_false']:,}   valid_outcome = False: {LOG['valid_outcome_false']:,}")

# ---------------------------------------------------------------------------
# 3. Redundancia (Spearman, Four-Seam, física válida) y diccionario final
# ---------------------------------------------------------------------------
fs = df[(df["AutoPitchType"] == "Four-Seam") & df["valid_physics"]].copy()
fz = np.where(fs["PitcherThrows"].eq("Left"), -1.0, 1.0)
# x0, vx0 y ax0 dependen de la mano igual que RelSide; se comparan ya normalizadas al brazo
for c in ["x0", "vx0", "ax0"]:
    fs[c] = fs[c] * fz
CAND = ["RelSpeed", "EffectiveVelo", "ZoneSpeed", "ZoneTime", "SpeedDrop", "vy0", "ay0",
        "SpinRate", "SpinAxis_arm", "InducedVertBreak", "pfxz", "VertBreak", "az0",
        "HB_arm", "pfxx_arm", "ax0", "RelHeight", "z0", "RelSide_arm", "x0", "Extension",
        "VertRelAngle", "vz0", "HorzRelAngle_arm", "vx0", "VertApprAngle", "HorzApprAngle_arm"]
rho = fs[CAND].corr(method="spearman")
rho.round(3).to_csv(OUT_EVID / "spearman_fourseam.csv")
pares = [(a, b, round(float(rho.loc[a, b]), 3)) for i, a in enumerate(CAND) for b in CAND[i + 1:]
         if abs(rho.loc[a, b]) >= 0.85]
pd.DataFrame(pares, columns=["col_a", "col_b", "spearman"]).sort_values(
    "spearman", key=abs, ascending=False).to_csv(OUT_EVID / "pares_redundantes.csv", index=False)

# Grupos = componentes conexas del grafo |rho| >= 0.85
grupo = {c: c for c in CAND}


def raiz(c):
    while grupo[c] != c:
        c = grupo[c]
    return c


for a, b, _ in pares:
    grupo[raiz(a)] = raiz(b)
comp = {}
for c in CAND:
    comp.setdefault(raiz(c), []).append(c)
# Preferencia: variables físicas interpretables y estándar en modelos Stuff+ públicos
PRIORIDAD = ["RelSpeed", "InducedVertBreak", "HB_arm", "SpinRate", "SpinAxis_arm", "Extension", "RelHeight",
             "RelSide_arm", "VertApprAngle", "HorzApprAngle_arm", "VertRelAngle", "HorzRelAngle_arm",
             "SpeedDrop", "VertBreak", "EffectiveVelo", "ZoneSpeed", "ZoneTime", "pfxz", "pfxx_arm"]
red = {}
n_g = 0
for miembros in comp.values():
    if len(miembros) < 2:
        continue
    n_g += 1
    orden = sorted(miembros, key=lambda c: PRIORIDAD.index(c) if c in PRIORIDAD else 99)
    # Greedy: se conserva la prioritaria y cualquier otra sin |rho| >= 0.85 directo con una ya
    # conservada (el grupo es por cadena, dos miembros pueden no ser redundantes entre sí)
    conservadas = []
    for c in orden:
        if c in PRIORIDAD and all(abs(rho.loc[c, k]) < 0.85 for k in conservadas):
            conservadas.append(c)
    for c in miembros:
        red[c] = {"grupo_redundancia": f"G{n_g}: " + "/".join(orden), "conservar": c in conservadas}
LOG["grupos_redundancia"] = sorted({v["grupo_redundancia"] for v in red.values()})

DESC = {
    "year": "Temporada", "PitchUID": "ID único del pitch", "game_anon_id": "ID anónimo del juego",
    "pitcher_anon_id": "ID anónimo del pitcher", "batter_anon_id": "ID anónimo del bateador",
    "catcher_anon_id": "ID anónimo del cátcher", "PitcherThrows": "Mano del pitcher (Right/Left, imputada)",
    "BatterSide": "Lado del bateador (Right/Left, imputado)",
    "altitude_category": "Categoría de altitud del estadio (imputada por juego)",
    "AutoPitchType": "Tipo de pitch (Sweeper->Slider, TwoSeam->Sinker)", "RelSpeed": "Velocidad al soltar (mph)",
    "EffectiveVelo": "Velocidad efectiva (mph, convertida a número)", "ZoneSpeed": "Velocidad al llegar al plato (mph)",
    "SpinRate": "Giro (rpm)", "SpinAxis": "Eje de giro (grados, original)", "RelHeight": "Altura de soltado (ft)",
    "RelSide": "Lado de soltado (ft, original)", "Extension": "Extensión (ft)",
    "VertBreak": "Quiebre vertical con gravedad (in)", "InducedVertBreak": "Quiebre vertical inducido (in)",
    "HorzBreak": "Quiebre horizontal (in, original)", "VertRelAngle": "Ángulo vertical de salida (grados)",
    "HorzRelAngle": "Ángulo horizontal de salida (grados, original)",
    "VertApprAngle": "Ángulo vertical de llegada (grados)",
    "HorzApprAngle": "Ángulo horizontal de llegada (grados, original)",
    "SpeedDrop": "Pérdida de velocidad soltado-plato (mph)", "ZoneTime": "Tiempo al plato (s)",
    "x0": "Posición inicial x (ft, depende de la mano)", "z0": "Posición inicial z (ft)",
    "vx0": "Velocidad inicial x (ft/s, depende de la mano)", "vy0": "Velocidad inicial y (ft/s)",
    "vz0": "Velocidad inicial z (ft/s)", "ax0": "Aceleración x (ft/s², depende de la mano)",
    "ay0": "Aceleración y (ft/s²)", "az0": "Aceleración z (ft/s²)",
    "pfxx": "Movimiento horizontal últimos 40 ft (in, original, signo opuesto a HorzBreak)",
    "pfxz": "Movimiento vertical últimos 40 ft (in)", "PitchCall": "Resultado del pitch",
    "KorBB": "Ponche/base por bolas al cerrar turno", "play_result": "Resultado de la jugada",
    "hit_type": "Tipo de batazo (original; también lleno fuera de InPlay - NO usar)",
    "ExitSpeed": "Velocidad de salida (mph; también llena en fouls)", "Angle": "Ángulo de salida (grados)",
    "Direction": "Dirección del batazo (grados)", "Distance": "Distancia (ft)",
    "is_swing": "Hubo swing", "is_whiff": "Swing y fallo", "is_contact": "Contacto",
    "is_called_strike": "Strike cantado", "is_swinging_strike": "Strike tirándole",
    "is_ball_in_play": "Bola en juego", "is_batted": "Batazo registrado", "is_hit": "Hit", "single": "Sencillo",
    "double": "Doble", "triple": "Triple", "home_run": "Jonrón", "base_on_balls": "Base por bolas",
    "strikeout": "Ponche", "is_hit_by_pitch": "Golpeado (ORIGINAL, SIEMPRE 0 - NO usar; usar is_hbp)",
    "RunsScored": "Carreras anotadas en la jugada", "OutsOnPlay": "Outs en la jugada", "Inning": "Entrada",
    "Top/Bottom": "Alta/baja", "Outs": "Outs antes del pitch", "Balls": "Bolas antes del pitch",
    "Strikes": "Strikes antes del pitch", "count": "Cuenta antes del pitch",
    "PlateLocHeight": "Altura al cruzar el plato (ft)", "PlateLocSide": "Lado al cruzar el plato (ft)",
    "in_strike_zone": "En zona (definición original estrecha)", "outside_strike_zone": "Fuera de zona (original)",
    "swung_outside_strike_zone": "Swing fuera de zona (original)",
    "is_hbp": "Golpeado (PitchCall == HitByPitch)", "bb_type": "Tipo de batazo solo si PitchCall == InPlay",
    "HB_arm": "Quiebre horizontal al lado del brazo (in)", "RelSide_arm": "Lado de soltado al lado del brazo (ft)",
    "SpinAxis_arm": "Eje de giro al lado del brazo (grados)",
    "HorzApprAngle_arm": "Ángulo horizontal de llegada al lado del brazo",
    "HorzRelAngle_arm": "Ángulo horizontal de salida al lado del brazo",
    "pfxx_arm": "pfxx al lado del brazo (signo opuesto a HB_arm)",
    "in_zone_rb": "En zona estándar (|lado|<=0.83, 1.5<=alto<=3.5)",
    "valid_physics": "False si falta física clave o está fuera de rango",
    "valid_outcome": "False si PitchCall == Undefined",
}
ROL = {
    "PitchUID": "id",
    **{c: "grouping" for c in ["game_anon_id", "pitcher_anon_id", "batter_anon_id", "catcher_anon_id"]},
    **{c: "context" for c in ["year", "altitude_category", "Inning", "Top/Bottom", "Outs", "Balls", "Strikes",
                              "count"]},
    **{c: "location_feature" for c in ["PlateLocHeight", "PlateLocSide", "in_strike_zone", "outside_strike_zone",
                                       "in_zone_rb"]},
    **{c: "flag" for c in ["valid_physics", "valid_outcome"]},
    **{c: "target" for c in ["PitchCall", "KorBB", "play_result", "hit_type", "bb_type", "ExitSpeed", "Angle",
                             "Direction", "Distance", "is_swing", "is_whiff", "is_contact", "is_called_strike",
                             "is_swinging_strike", "is_ball_in_play", "is_batted", "is_hit", "single", "double",
                             "triple", "home_run", "base_on_balls", "strikeout", "is_hit_by_pitch", "is_hbp",
                             "RunsScored", "OutsOnPlay", "swung_outside_strike_zone"]},
}
# Originales dependientes de la mano: se conservan, pero para modelar se usan las *_arm
ORIG_MANO = {"HorzBreak": "HB_arm", "RelSide": "RelSide_arm", "SpinAxis": "SpinAxis_arm",
             "HorzApprAngle": "HorzApprAngle_arm", "HorzRelAngle": "HorzRelAngle_arm", "pfxx": "pfxx_arm"}
filas = []
for c in df.columns:
    rol = ROL.get(c, "stuff_feature")
    r = red.get(c, {})
    if c in ORIG_MANO:
        rec = f"no (usar {ORIG_MANO[c]})"
    elif c in ("x0", "vx0", "ax0"):
        rec = "no (depende de la mano; redundante, ver grupo)"
    elif c in ("PitcherThrows", "BatterSide", "AutoPitchType"):
        rec = "sí (categórica)"
    elif rol == "stuff_feature":
        rec = ("sí" if r.get("conservar", True) else "no (redundante)")
    elif rol == "location_feature":
        rec = "sí, solo Location+" if c in ("PlateLocHeight", "PlateLocSide") else "opcional, solo Location+"
    elif c in ("hit_type", "is_hit_by_pitch"):
        rec = "no (usar " + ("bb_type" if c == "hit_type" else "is_hbp") + ")"
    else:
        rec = ""
    filas.append({"columna": c, "tipo": str(df[c].dtype), "descripcion": DESC.get(c, ""), "rol": rol,
                  "pct_faltantes": round(float(df[c].isna().mean() * 100), 3),
                  "grupo_redundancia": r.get("grupo_redundancia", ""), "recomendado": rec})
cols_final = pd.DataFrame(filas)
cols_final.to_csv(OUT_DATA / "columns_final.csv", index=False, encoding="utf-8-sig")
# Reglas del diccionario original: IDs y ubicación nunca son features de Stuff+
assert not cols_final.loc[cols_final["rol"] == "stuff_feature", "columna"].str.contains(
    "anon_id|PlateLoc|zone").any()

# ---------------------------------------------------------------------------
# 4. Evidencia para organizadores
# ---------------------------------------------------------------------------
# a. ¿Corredores en base?
patron = re.compile(r"(?i)runner|on_?(1b|2b|3b|first|second|third)|base_?state|^on\d|bases|occup")
crudo_cols = pq.ParquetFile(RAW).schema_arrow.names
LOG["columnas_crudo"] = crudo_cols
LOG["columnas_corredores"] = [c for c in crudo_cols if patron.search(c)]

# b. Juegos únicos por altitud y temporada -> estadios estimados
jg = df.groupby(["year", "altitude_category"], observed=True)["game_anon_id"].nunique().unstack()[ALT_ORDEN]
jg["Total"] = jg.sum(axis=1)
est = jg[ALT_ORDEN].div(45).round(1).add_suffix(" (/45)")
share = (jg[ALT_ORDEN].div(jg["Total"], axis=0) * 20).round(1).add_suffix(" (x20 equipos)")
juegos = pd.concat([jg, est, share], axis=1)
juegos.to_csv(OUT_EVID / "juegos_por_altitud.csv")
LOG["juegos_por_altitud"] = juegos.reset_index().to_dict("records")

# c. Recta Four-Seam por altitud y temporada
fsv = df[(df["AutoPitchType"] == "Four-Seam") & df["valid_physics"]]
cal = fsv.groupby(["altitude_category", "year"], observed=True).agg(
    n=("RelSpeed", "size"), velo=("RelSpeed", "mean"), spin=("SpinRate", "mean"),
    ivb=("InducedVertBreak", "mean"), hb_arm=("HB_arm", "mean"), ext=("Extension", "mean"),
    pitchers=("pitcher_anon_id", "nunique")).round(2).reindex(ALT_ORDEN, level=0)
cal.to_csv(OUT_EVID / "recta_por_altitud_anio.csv")
LOG["recta_por_altitud_anio"] = cal.reset_index().to_dict("records")

# Control: mismo pitcher, misma altitud, temporada t vs t-1 (aísla calibración de cambios de roster)
g = fsv.groupby(["pitcher_anon_id", "altitude_category", "year"], observed=True).agg(
    n=("RelSpeed", "size"), velo=("RelSpeed", "mean"), spin=("SpinRate", "mean"),
    ivb=("InducedVertBreak", "mean"), hb_arm=("HB_arm", "mean"))
g = g[g["n"] >= 30].reset_index()
yoy = []
for alt in ALT_ORDEN:
    for y0_, y1_ in [(2024, 2025), (2025, 2026)]:
        a = g[(g.altitude_category == alt) & (g.year == y0_)].set_index("pitcher_anon_id")
        b = g[(g.altitude_category == alt) & (g.year == y1_)].set_index("pitcher_anon_id")
        m = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
        fila = {"altitude_category": alt, "cambio": f"{y0_}->{y1_}", "pitchers": int(len(m))}
        for v in ["velo", "spin", "ivb", "hb_arm"]:
            d = m[f"{v}_b"] - m[f"{v}_a"]
            fila[v] = round(float(d.mean()), 2) if len(d) else None
            fila[v + "_ee"] = round(float(d.std(ddof=1) / np.sqrt(len(d))), 2) if len(d) > 1 else None
        yoy.append(fila)
yoy = pd.DataFrame(yoy)
yoy.to_csv(OUT_EVID / "recta_mismo_pitcher_anio_vs_anio.csv", index=False)
LOG["recta_mismo_pitcher_yoy"] = yoy.to_dict("records")

with open(ROOT / "reports" / "limpieza_log.json", "w", encoding="utf-8") as f:
    json.dump(LOG, f, ensure_ascii=False, indent=1, default=str)
log("Listo: reports/limpieza_log.json, reports/perfil/, reports/evidencia/, data/processed/columns_final.csv")
