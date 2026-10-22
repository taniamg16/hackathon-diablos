# Funciones que se repiten entre scripts: carga y limpieza, espejo de zurdos,
# zona de strike, escala Stuff+ y el ajuste de movimiento por altitud.
import json
import numpy as np
import pandas as pd

from config import (DATA, OUT, LW, ALT_CODE, PITCH_TYPES, PITCH_CODE, FASTBALLS,
                    ZONA_LADO, ZONA_ABAJO, ZONA_ARRIBA)


def cargar_datos():
    df = pd.read_parquet(DATA)
    df["EffectiveVelo"] = pd.to_numeric(df["EffectiveVelo"], errors="coerce")
    # Sweeper es un slider para fines de forma; el resto de etiquetas raras se va.
    df["AutoPitchType"] = df["AutoPitchType"].astype(str).replace({"Sweeper": "Slider"})
    df = df[df["AutoPitchType"].isin(PITCH_TYPES)]
    df = df[df["PitchCall"] != "Undefined"]
    df = df[df["altitude_category"].notna()]
    df = df[df["PitcherThrows"].isin(["Right", "Left"]) & df["BatterSide"].isin(["Right", "Left"])]
    df = df[df["pitcher_anon_id"].notna() & df["batter_anon_id"].notna()]
    return df.reset_index(drop=True)


def quitar_outliers(df):
    # Rangos fisicamente plausibles; lo que cae fuera suele ser error de Trackman.
    ok = (df["RelSpeed"].between(60, 105) & df["SpinRate"].between(500, 3700)
          & df["InducedVertBreak"].abs().le(30) & df["HorzBreak"].abs().le(30)
          & df["RelHeight"].between(3, 8) & df["RelSide"].abs().le(5)
          & (df["Extension"].between(3, 8.5) | df["Extension"].isna())
          & df["PlateLocHeight"].between(0, 6) & df["PlateLocSide"].abs().le(3.5))
    return df[ok].copy()


def espejo_zurdos(df):
    # Reflejamos a los zurdos para que "lado del brazo" sea positivo para todos.
    L = df["PitcherThrows"].eq("Left")
    df["throws_L"] = L.astype(int)
    df["hb_arm"] = np.where(L, -df["HorzBreak"], df["HorzBreak"])
    df["rel_side_arm"] = np.where(L, -df["RelSide"], df["RelSide"])
    df["axis_m"] = np.where(L, (360 - df["SpinAxis"]) % 360, df["SpinAxis"])
    # Ubicacion vista desde el bateador: positivo = adentro, negativo = afuera.
    R = df["BatterSide"].eq("Right")
    df["batter_L"] = (~R).astype(int)
    df["loc_side_b"] = np.where(R, df["PlateLocSide"], -df["PlateLocSide"])
    df["same_side"] = (df["PitcherThrows"] == df["BatterSide"]).astype(int)
    return df


def zona_statcast(side, height):
    # 1-9 dentro de la zona (fila por fila desde arriba), 11-14 los cuadrantes de afuera.
    side, height = np.asarray(side), np.asarray(height)
    dentro = (np.abs(side) <= ZONA_LADO) & (height >= ZONA_ABAJO) & (height <= ZONA_ARRIBA)
    col = np.clip(((side + ZONA_LADO) / (2 * ZONA_LADO) * 3).astype(int), 0, 2)
    fila = np.clip(((ZONA_ARRIBA - height) / (ZONA_ARRIBA - ZONA_ABAJO) * 3).astype(int), 0, 2)
    centro = (ZONA_ABAJO + ZONA_ARRIBA) / 2
    fuera = 11 + (side > 0).astype(int) + 2 * (height < centro).astype(int)
    return np.where(dentro, fila * 3 + col + 1, fuera)


def features_stuff(df):
    # Derivadas de forma. mov_por_rpm es un proxy burdo de eficiencia de spin.
    df["mov_total"] = np.sqrt(df["InducedVertBreak"] ** 2 + df["hb_arm"] ** 2)
    df["mov_por_rpm"] = df["mov_total"] / df["SpinRate"] * 1000
    df["velo_diff_fb"] = df["RelSpeed"] - df["fb_velo"]
    df["ivb_diff_fb"] = df["InducedVertBreak"] - df["fb_ivb"]
    df["hb_diff_fb"] = df["hb_arm"] - df["fb_hb"]
    df["rel_dist_fb"] = np.sqrt((df["RelHeight"] - df["fb_rh"]) ** 2 + (df["rel_side_arm"] - df["fb_rs"]) ** 2)
    return df


def arsenal_por_pitcher(df):
    # Promedios por pitcher-temporada-tipo y la recta primaria (la fastball mas usada).
    g = df.groupby(["pitcher_anon_id", "year", "AutoPitchType"]).agg(
        n=("PitchUID", "size"), velo=("RelSpeed", "mean"), ivb=("InducedVertBreak", "mean"),
        hb=("hb_arm", "mean"), rh=("RelHeight", "mean"), rs=("rel_side_arm", "mean")).reset_index()
    g["usage"] = g["n"] / g.groupby(["pitcher_anon_id", "year"])["n"].transform("sum")
    # empates (13 pitcher-temporadas lanzan dos rectas el mismo numero de veces): se rompen con un
    # orden fijo (Four-Seam, Sinker, Cutter). Sin esto la recta primaria dependia de la version de
    # pandas/numpy y el pipeline no daba lo mismo en otra computadora.
    fb = g[g["AutoPitchType"].isin(FASTBALLS)].assign(orden=lambda t: t["AutoPitchType"].map(FASTBALLS.index))
    fb = (fb.sort_values(["n", "orden"], ascending=[False, True], kind="stable")
          .drop_duplicates(["pitcher_anon_id", "year"]).drop(columns="orden"))
    fb = fb.rename(columns={"AutoPitchType": "fb_tipo"}).set_index(["pitcher_anon_id", "year"])
    fb = fb[["fb_tipo", "velo", "ivb", "hb", "rh", "rs"]].rename(
        columns={"velo": "fb_velo", "ivb": "fb_ivb", "hb": "fb_hb", "rh": "fb_rh", "rs": "fb_rs"})
    return g, fb


def recta_por_parque(df, min_n=15):
    # Referencia de la recta primaria medida en el mismo bucket de altitud que el pitch, para que
    # los diferenciales (sobre todo IVB y HB) no comparen un pitch de CDMX contra una recta medida
    # a nivel del mar. La recta primaria (tipo) se decide con toda la temporada; si en ese bucket
    # hay menos de `min_n` rectas, se usa el promedio de la temporada. Igual que src/build_features.py.
    _, fb = arsenal_por_pitcher(df)
    rect = df.join(fb[["fb_tipo"]], on=["pitcher_anon_id", "year"])
    rect = rect[rect["AutoPitchType"].eq(rect["fb_tipo"])]
    cols = dict(fb_velo=("RelSpeed", "mean"), fb_ivb=("InducedVertBreak", "mean"), fb_hb=("hb_arm", "mean"),
                fb_rh=("RelHeight", "mean"), fb_rs=("rel_side_arm", "mean"))
    por_alt = rect.groupby(["pitcher_anon_id", "year", "alt"]).agg(n_fb=("PitchUID", "size"), **cols)
    por_alt = por_alt[por_alt["n_fb"] >= min_n].drop(columns="n_fb")
    llave = df[["pitcher_anon_id", "year", "alt"]]
    out = llave.join(fb, on=["pitcher_anon_id", "year"])           # temporada completa (respaldo)
    alt_ref = llave.join(por_alt, on=["pitcher_anon_id", "year", "alt"])
    usa_alt = alt_ref["fb_velo"].notna()
    for c in cols:
        out.loc[usa_alt, c] = alt_ref.loc[usa_alt, c]
    out["fb_ref_parque"] = usa_alt.astype(int)
    return out.drop(columns=["pitcher_anon_id", "year", "alt"])


def escala_stuff(xrv, mu, sigma):
    # 100 = promedio, 10 puntos por desviacion estandar. El signo se invierte
    # porque xrv esta en carreras del bateador (menos es mejor para el pitcher).
    return 100 - 10 * (np.asarray(xrv) - mu) / sigma


def guardar_modelo(booster, ruta):
    # LightGBM en Windows no puede escribir ni leer archivos en rutas con acentos o ñ
    # (p. ej. "Otoño"), asi que pasamos el modelo como texto y Python escribe el archivo.
    ruta.write_text(booster.model_to_string(), encoding="utf-8")


def cargar_modelo(ruta):
    import lightgbm as lgb
    return lgb.Booster(model_str=ruta.read_text(encoding="utf-8"))


def cargar_factores():
    with open(OUT / "factores_altitud.json") as f:
        return json.load(f)


def factor_mov(factores, tipo, var, alt_de, alt_a):
    # Cuanto cambia el movimiento al pasar de un bucket de altitud a otro.
    # Si el tipo tiene pocos pares usamos el factor conjunto.
    tabla = factores["ratio"].get(tipo, factores["ratio"]["_pooled"])
    r = tabla[var]
    return r[str(alt_a)] / r[str(alt_de)]


def mover_a_altitud(df, alt_destino, factores):
    # Simula el mismo pitch en otro parque: reescala IVB/HB (el spin no cambia),
    # recalcula los diferenciales contra la recta y cambia el entorno.
    d = df.copy()
    for tipo in PITCH_TYPES:
        m = d["AutoPitchType"].eq(tipo)
        if not m.any():
            continue
        for alt_de in d.loc[m, "alt"].unique():
            mm = m & d["alt"].eq(alt_de)
            d.loc[mm, "InducedVertBreak"] *= factor_mov(factores, tipo, "ivb", alt_de, alt_destino)
            d.loc[mm, "hb_arm"] *= factor_mov(factores, tipo, "hb", alt_de, alt_destino)
    # la recta primaria del pitcher tambien se mueve menos
    for alt_de in d["alt"].unique():
        mm = d["alt"].eq(alt_de)
        for tipo in FASTBALLS:
            mt = mm & d["fb_tipo"].eq(tipo)
            d.loc[mt, "fb_ivb"] *= factor_mov(factores, tipo, "ivb", alt_de, alt_destino)
            d.loc[mt, "fb_hb"] *= factor_mov(factores, tipo, "hb", alt_de, alt_destino)
    d["alt"] = alt_destino
    return features_stuff(d)


def densidad_relativa(metros):
    # Atmosfera estandar: densidad del aire respecto al nivel del mar.
    T = 288.15 - 0.0065 * metros
    p = 101325 * (T / 288.15) ** 5.2559
    return (p / T) / (101325 / 288.15)
