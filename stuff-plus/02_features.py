# Construye la tabla de modelado: run value por pitch, features de stuff,
# arsenal, ubicacion y secuencia. Guarda outputs/pitches_features.parquet.
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import cross_val_predict

from config import OUT, MODELS, LW, OUTS, ALT_CODE, PITCH_CODE, SEED
from utils import (cargar_datos, quitar_outliers, espejo_zurdos, zona_statcast, recta_por_parque, features_stuff,
                   guardar_modelo)

df = cargar_datos()
df = quitar_outliers(df)
df = espejo_zurdos(df)
df["alt"] = df["altitude_category"].map(ALT_CODE)
df["pitch_code"] = df["AutoPitchType"].map(PITCH_CODE)
df["Balls"] = df["Balls"].astype(int)
df["Strikes"] = df["Strikes"].astype(int)
print(f"{len(df):,} pitches despues de limpiar")

# ---- 1. Reconstruir turnos al bat ------------------------------------------
# Las filas vienen en orden cronologico dentro del juego. Un PA nuevo empieza
# cuando cambia el bateador en la entrada o cuando el conteo regresa a 0-0.
llave = (df["game_anon_id"] + "|" + df["Inning"].astype(str) + "|" + df["Top/Bottom"].astype(str)
         + "|" + df["batter_anon_id"])
df["pa_id"] = ((llave != llave.shift()) | ((df["Balls"] == 0) & (df["Strikes"] == 0))).cumsum()
df["terminal"] = df["play_result"].isin(LW)

# pitch anterior dentro del mismo PA (para el efecto de secuencia); el primer pitch lleva su propio codigo
mismo_pa = df["pa_id"].eq(df["pa_id"].shift())
df["prev_code"] = np.where(mismo_pa, df["pitch_code"].shift(), len(PITCH_CODE)).astype(int)
df["velo_diff_prev"] = np.where(mismo_pa, df["RelSpeed"] - df["RelSpeed"].shift(), np.nan)

# ---- 2. Valor esperado del contacto (estilo xwOBA) --------------------------
# El resultado real de una bola en juego tiene mucha suerte y defensa. Lo
# sustituimos por lo que normalmente vale esa EV/angulo en ese parque.
ip = df[df["PitchCall"].eq("InPlay") & df["ExitSpeed"].notna() & df["Angle"].notna()].copy()
ip["lw"] = ip["play_result"].map(LW)
Xc = ip[["ExitSpeed", "Angle", "alt"]]
m_contacto = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                               min_child_samples=200, verbose=-1, random_state=SEED)
oof = cross_val_predict(m_contacto, Xc, ip["lw"], cv=5)
print(f"modelo de contacto: R2 fuera de muestra = {1 - np.var(ip['lw'] - oof) / np.var(ip['lw']):.3f} (n={len(ip):,})")
m_contacto.fit(Xc, ip["lw"], categorical_feature=["alt"])
guardar_modelo(m_contacto.booster_, MODELS / "contacto_xlw.txt")
df["xlw_contacto"] = np.nan
df.loc[ip.index, "xlw_contacto"] = m_contacto.predict(Xc)

# valor terminal: xLW si hubo contacto medido, si no el peso lineal observado
df["valor_terminal"] = np.where(df["terminal"], df["play_result"].map(LW), np.nan)
con_ev = df["terminal"] & df["xlw_contacto"].notna()
df.loc[con_ev, "valor_terminal"] = df.loc[con_ev, "xlw_contacto"]

# ---- 3. Run expectancy por conteo y run value por pitch ---------------------
# RE(conteo) = valor promedio con el que termina el PA cuando pasa por ese conteo.
df["pa_valor"] = df["pa_id"].map(df[df["terminal"]].groupby("pa_id")["valor_terminal"].last())
df["conteo"] = df["Balls"].astype(str) + "-" + df["Strikes"].astype(str)
re = df.groupby("conteo")["pa_valor"].mean()
re.round(4).rename("run_expectancy").to_csv(OUT / "re_conteo.csv")
print("\nRE por conteo:\n", re.round(3).to_string())

bola = df["PitchCall"].isin(["BallCalled", "BallinDirt"])
strike = df["PitchCall"].isin(["StrikeCalled", "StrikeSwinging"])
foul = df["PitchCall"].str.startswith("Foul")
b_desp = np.where(bola, df["Balls"] + 1, df["Balls"])
s_desp = np.where(strike | (foul & (df["Strikes"] < 2)), df["Strikes"] + 1, df["Strikes"])
re_desp = pd.Series(b_desp.astype(str)).str.cat(pd.Series(s_desp.astype(str)), sep="-").map(re).values
df["rv"] = np.where(df["terminal"], df["valor_terminal"], re_desp) - df["conteo"].map(re)
# mismo calculo con el resultado real de la bola en juego (sin el modelo de contacto):
# sirve para evaluar contra lo que de verdad paso, no solo contra el target suavizado
df["rv_real"] = np.where(df["terminal"], df["play_result"].map(LW), re_desp) - df["conteo"].map(re)
df = df[df["rv"].notna()]   # un puñado de conteos imposibles (bola con 3 bolas sin walk, etc.)
print(f"\nrv: media {df.rv.mean():.4f}, sd {df.rv.std():.4f}")

# ---- 4. Arsenal: cada pitch relativo a la recta primaria del pitcher --------
fb = recta_por_parque(df)
df = pd.concat([df, fb], axis=1)
print(f"recta de referencia medida en el mismo parque: {100 * df['fb_ref_parque'].mean():.1f}% de los pitches")
uso = df.groupby(["pitcher_anon_id", "year", "AutoPitchType"])["PitchUID"].transform("size")
df["usage"] = uso / df.groupby(["pitcher_anon_id", "year"])["PitchUID"].transform("size")
# pitchers sin ninguna recta (rarisimo) se van, no hay contra que comparar
df = df[df["fb_velo"].notna()].copy()
df = features_stuff(df)

# ---- 5. Ubicacion y targets -------------------------------------------------
df["in_zone"] = df["in_strike_zone"].astype(int)
df["zona"] = zona_statcast(df["loc_side_b"], df["PlateLocHeight"])
# swing desde PitchCall: is_swing del dataset marca ~1,100 bolas/strikes cantados y pelotazos
# como swing (viene de la deteccion de contacto; ver reports/dia2_targets.md, seccion 1)
pc = df["PitchCall"].astype(str)
df["swing"] = pc.isin(["StrikeSwinging", "FoulBall", "FoulBallFieldable", "FoulBallNotFieldable", "InPlay"]).astype(int)
df["whiff"] = df["is_whiff"].astype(int)                       # condicionar a swing
df["called_strike"] = df["is_called_strike"].astype(int)       # condicionar a no swing
df["chase"] = (df["swing"].eq(1) & df["in_zone"].eq(0)).astype(int)   # condicionar a fuera de zona
df["bip"] = df["PitchCall"].eq("InPlay").astype(int)
df["groundball"] = df["hit_type"].eq("GroundBall").astype(int)         # condicionar a bip
df["hard_hit"] = (df["ExitSpeed"] >= 95).astype(int)                   # condicionar a bip con EV
df["weak_hit"] = (df["ExitSpeed"] < 80).astype(int)
df["pa_out"] = df["pa_id"].map(df[df["terminal"]].groupby("pa_id")["play_result"].last().isin(OUTS)).astype(float)

cols = ["PitchUID", "year", "game_anon_id", "pitcher_anon_id", "batter_anon_id", "pa_id", "alt",
        "AutoPitchType", "pitch_code", "PitcherThrows", "BatterSide", "conteo", "Balls", "Strikes",
        "RelSpeed", "InducedVertBreak", "hb_arm", "SpinRate", "axis_m", "RelHeight", "rel_side_arm",
        "Extension", "mov_total", "mov_por_rpm", "fb_tipo", "fb_velo", "fb_ivb", "fb_hb", "fb_rh", "fb_rs",
        "velo_diff_fb", "ivb_diff_fb", "hb_diff_fb", "rel_dist_fb", "usage", "throws_L",
        "PlateLocHeight", "PlateLocSide", "loc_side_b", "in_zone", "zona", "batter_L", "same_side",
        "prev_code", "velo_diff_prev", "PitchCall", "play_result", "hit_type", "ExitSpeed", "Angle",
        "rv", "rv_real", "valor_terminal", "swing", "whiff", "called_strike", "chase", "bip", "groundball",
        "hard_hit", "weak_hit", "pa_out", "home_run"]
df[cols].to_parquet(OUT / "pitches_features.parquet", index=False)
print(f"\nguardado {len(df):,} pitches x {len(cols)} columnas en outputs/pitches_features.parquet")
