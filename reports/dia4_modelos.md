# Día 4: modelos Stuff+, Location+ y Pitching+

**Fecha:** 12 oct 2026 | **Rama:** `dia4-modelos`

**Scripts:**
- `src/train_models.py`: entrenamiento y evaluación. Se corre con `python src/train_models.py`; los ajustes se guardan en `models/cache` para poder reanudar.
- `src/stuff_model.py`: API de scoring.

**Salidas:**
- `data/processed/preds_oof.parquet`: 631,147 × 41.
- `models/`: 24 modelos y las constantes de la escala plus (no está en el repo).
- `reports/dia4/*.csv` y `reports/dia4_log.json`.

Las métricas salen de `src/eval_utils.py` sin reimplementar; los baselines son los del Día 3.

## 0. Ajuste de features (Paso 0)

Se quitaron `SpinAxis_sin`, `SpinAxis_cos` y `axis_deviation` de Stuff+ y Pitching+. El `SpinAxis` de este Trackman se infiere del movimiento (Día 3), así que repite la información de IVB y HB. Siguen en `stuff_features.parquet` como diagnóstico, y `feature_list.csv` está actualizado.

| Modelo | Features |
|---|---:|
| Stuff+ | **21** (11 físicas, 6 de arsenal, 4 categóricas) |
| Location+ | **8** |
| Pitching+ | **25** |

## 1. Entrenamiento

**Datos:**
- Se entrena con 628,484 pitches: `valid_physics`, `valid_outcome` y `outcome_class` no vacío.
- El target es `outcome_class`, con 9 clases.
- CatBoostClassifier con loss MultiClass, **sin pesos de clase**.
- Las categóricas (`AutoPitchType`, `PitcherThrows`, `BatterSide`, `altitude_category`) son nativas de CatBoost, codificadas como one-hot porque tienen ≤ 7 niveles. Eso duplicó la velocidad frente a las estadísticas de target.

**Búsqueda de hiperparámetros:**
- Se probaron depth {6, 8} × learning_rate {0.05, 0.1}, con l2_leaf_reg = 3 y early stopping (40 iteraciones).
- Se usó una submuestra de 150k pitches del train, con validación del 20% **separada por pitcher**.

| Modelo | d6 / lr 0.05 | d6 / lr 0.1 | d8 / lr 0.05 | d8 / lr 0.1 | **Usado** |
|---|---:|---:|---:|---:|---|
| Stuff+ | **1.68364** | 1.68495 | 1.68472 | 1.68570 | depth 6, lr 0.05 |
| Location+ | **1.19680** | 1.19810 | 1.20080 | 1.20151 | depth 6, lr 0.05 |
| Pitching+ | 1.18758 | 1.18845 | **1.18715** | 1.18971 | **depth 6**, lr 0.05 (ver nota) |

> **Pitching+:** depth 8 ganó la búsqueda por **0.0004** de log loss (1.18715 contra 1.18758). Elegimos depth 6, el modelo más simple con desempeño equivalente. Además, depth 8 agotó la memoria del equipo en el primer intento (el sistema detuvo el proceso).

**Ajustes:**
- Cada split se entrena con early stopping sobre una validación interna: 10% de los pitchers del train, separados por pitcher.
- El **modelo final** de cada tipo se entrena con todos los datos, con iteraciones fijas = mediana de las mejores iteraciones de sus 7 ajustes × 1.1:

  | Modelo final | Iteraciones | Tiempo |
  |---|---:|---:|
  | Stuff+ | 548 | 1.7 min |
  | Location+ | 1,167 | 2.5 min |
  | Pitching+ | 1,259 | 4.3 min |

**Tiempos y memoria:**

| Etapa | Tiempo |
|---|---:|
| Búsqueda | 4.8 min |
| Stuff+ (7 ajustes) | ~11 min (1–3 min c/u) |
| Location+ (7 ajustes) | ~11 min |
| Pitching+ (7 ajustes) | ~20 min (2.5–3.3 min c/u) |
| Modelos finales | 8.5 min |
| Evaluación, API y binarios | 0.6 min |
| **Total** | **~56 min**, dentro del presupuesto de 2 h |

- Después del corte de memoria, Pitching+ y los finales se entrenaron con `thread_count=4` y `used_ram_limit="4gb"`, features en float32 y `del` + `gc.collect()` entre ajustes.
- Stuff+ y Location+ ya se habían ajustado antes, con 16 hilos; sus resultados pueden diferir en los últimos decimales de un re-entrenamiento con 4 hilos.
- **No hizo falta la muestra del 50%:** todos los ajustes usaron el train completo.

## 2. Escala plus

- **Fórmula:** `plus = 100 + 10 × z`, con `z = −(xRV − media) / sd`.
- La media y la desviación estándar se calculan **por temporada**, sobre todos los pitches de la liga con física válida, a partir de las predicciones fuera de fold por pitcher.
- **No se normaliza por altitud.**
- Las constantes están en `models/plus_constants.json` y las usa la API.

| Modelo | SD de xRV por pitch (carreras) | 10 puntos plus equivalen a |
|---|---:|---|
| Stuff+ | 0.0083 | 0.0083 carreras por pitch (~0.83 carreras por 100 pitches) |
| Location+ | 0.0361 | 0.036 carreras por pitch |
| Pitching+ | 0.0372 | 0.037 carreras por pitch |

El xRV de Stuff+ varía mucho menos que el de Location+ o Pitching+, porque no depende del conteo ni de la ubicación. En la escala plus, los tres quedan con media ≈ 100 y SD ≈ 10 por pitch.

**xRV:**
- Stuff+ usa los valores neutrales al conteo de `run_values.csv`.
- Location+ y Pitching+ usan los valores del conteo real.

## 3. Evaluación contra los baselines (3 splits)

### Clasificación

| Split | Frecuencia global | Frecuencia por conteo | **Stuff+** | **Location+** | **Pitching+** |
|---|---:|---:|---:|---:|---:|
| season | 1.7185 | 1.6560 | **1.6958** | **1.1978** | **1.1820** |
| pitcher (OOF) | 1.7104 | 1.6442 | **1.6870** | **1.2037** | **1.1865** |
| park | 1.7174 | 1.6513 | **1.6961** | **1.2167** | **1.1973** |

- **Stuff+** le gana al baseline **sin conteo** en los 3 splits (−0.023 en pitcher), pero **no** al baseline por conteo. Stuff+ no ve el conteo por diseño, y el conteo explica más de los resultados que la física del pitch.
- **Location+ y Pitching+** bajan el log loss ~0.45 frente al baseline por conteo, porque la ubicación determina buena parte de bola o strike.

**Brier por clase (split pitcher):**

| Clase | Por conteo | Stuff+ | Location+ | Pitching+ |
|---|---:|---:|---:|---:|
| ball | 0.2317 | 0.2330 | 0.0988 | **0.0966** |
| called_strike | 0.1179 | 0.1292 | 0.0919 | **0.0905** |
| whiff | 0.0998 | **0.0982** | 0.0929 | **0.0909** |
| foul | 0.1395 | 0.1412 | 0.1253 | **0.1247** |
| hbp | 0.0036 | 0.0036 | 0.0026 | 0.0026 |
| in_play_out | 0.1021 | 0.1031 | 0.0934 | **0.0928** |
| single | 0.0428 | 0.0429 | 0.0414 | 0.0412 |
| xbh | 0.0132 | 0.0132 | 0.0131 | 0.0130 |
| hr | 0.0072 | 0.0072 | 0.0072 | 0.0072 |

Stuff+ supera al baseline por conteo justo en **whiff**, que es lo que la física del pitch debería predecir. En ball y called_strike pierde, porque esas clases dependen de la ubicación y del conteo.

### Run value (pitcher × tipo, ≥ 50 pitches)

| Split | Modelo | RMSE pitch | **RMSE pitcher × tipo** | Corr. ponderada | Piso de ruido | **% var. explicable** |
|---|---|---:|---:|---:|---:|---:|
| pitcher | nulo / conteo × tipo | 0.19458 / 0.19457 | 0.01898 / 0.01886 | −0.13 / 0.12 | 0.01716 | 0% / 6.9% |
| pitcher | **Stuff+** | 0.19444 | **0.01875** | **0.30** | 0.01716 | **13.3%** |
| pitcher | **Location+** | 0.19143 | **0.01815** | **0.32** | 0.01716 | **46.8%** |
| pitcher | **Pitching+** | 0.19114 | **0.01751** | **0.42** | 0.01716 | **81.5%** |
| season | nulo / conteo × tipo | 0.19333 | 0.02118 / 0.02117 | −0.11 / 0.07 | 0.02022 | 0% / 0.2% |
| season | Stuff+ | 0.19315 | 0.02033 | 0.29 | 0.02022 | 88.7% |
| season | Location+ | 0.18994 | 0.02030 | 0.32 | 0.02022 | 92.1% |
| season | Pitching+ | 0.18976 | 0.01966 | 0.41 | 0.02022 | 156.9%* |
| park | nulo / conteo × tipo | 0.20191 / 0.20188 | 0.02351 / 0.02335 | −0.03 / 0.17 | 0.02094 | 0% / 6.5% |
| park | Stuff+ | 0.20198 | 0.02457 | 0.20 | 0.02094 | **−44.6%** |
| park | Location+ | 0.19951 | 0.02383 | 0.28 | 0.02094 | −13.2% |
| park | Pitching+ | 0.19898 | 0.02211 | 0.32 | 0.02094 | 55.7% |

\* Más de 100% significa que el RMSE quedó por debajo del piso de ruido estimado. El piso es una aproximación: supone que cada grupo tiene varianza constante. En la temporada 2026 el denominador es muy chico (0.02118 contra 0.02022), así que el % es inestable. Para comparar modelos conviene el split **pitcher**.

**Split park: el fallo es de nivel, no de ordenamiento.**
- Entrenados sin altitud extrema, los modelos subestiman cuánto peor le va a cualquier pitcher ahí.
- En el test de altitud extrema, Stuff+ predice un xRV medio de −0.0056 (mejor que la liga para el pitcher), pero el run value observado es +0.0061. El sesgo por grupo es −0.011 carreras por pitch.
- Restando ese sesgo, el RMSE de Stuff+ baja de 0.0246 a **0.0218**, ≈ 69% de la varianza explicable, y la correlación se mantiene en 0.20.
- Pitching+ tiene el mismo sesgo, aunque menor (−0.006).
- **Conclusión:** el modelo ordena bien a los pitchers en altitud extrema aunque nunca la haya visto, pero no puede inventar el entorno de carreras de un nivel de altitud que no conoce.

## 4. Calibración

Se usaron predicciones fuera de fold por pitcher, en deciles por clase (`reports/dia4/calibracion_*_pitcher.csv`). El criterio para aplicar isotónica era un error medio > 0.01 o una desviación máxima en un decil > 0.03.

| Clase | Error medio Stuff+ | Error medio Location+ | Error medio Pitching+ | Desv. máx. decil (peor modelo) |
|---|---:|---:|---:|---:|
| ball | 0.0034 | 0.0043 | 0.0059 | 0.0094 |
| called_strike | 0.0022 | 0.0042 | 0.0052 | 0.0083 |
| whiff | 0.0027 | 0.0023 | 0.0035 | 0.0095 |
| foul | 0.0027 | 0.0016 | 0.0017 | 0.0047 |
| in_play_out | 0.0011 | 0.0009 | 0.0019 | 0.0047 |
| single / xbh / hr / hbp | ≤ 0.0006 | ≤ 0.0005 | ≤ 0.0006 | ≤ 0.0023 |

**Los tres modelos están bien calibrados** (todos los errores < 0.01), así que **no se aplicó isotónica**.

## 5. Estabilidad

Se comparó el promedio de cada métrica de un pitcher en el año t contra su RV observado en t+1. Se usaron pitchers con ≥ 200 pitches en ambos años (335 pares) y predicciones fuera de fold por pitcher.

| Predictor de RV(t+1) | Corr (juntos) | Ponderada | 2024→25 | 2025→26 |
|---|---:|---:|---:|---:|
| RV observado (t), **referencia** | **0.173** | 0.160 | 0.223 | 0.243 |
| Stuff+ (−plus) | 0.164 | 0.166 | 0.053 | **0.257** |
| Location+ (−plus) | 0.153 | 0.144 | 0.105 | 0.202 |
| **Pitching+ (−plus)** | **0.286** | **0.275** | 0.187 | **0.376** |

- **Pitching+ supera con claridad la referencia** (0.29 contra 0.17).
- **Stuff+ empata con la referencia** (0.164 contra 0.173). Con 335 pares, el error estándar de r es ~0.05.
- La estabilidad de Stuff+ es muy distinta por par: 0.05 en 2024→25 y 0.26 en 2025→26. Hay que investigarlo en el Día 5. Las hipótesis son la composición de altitudes de cada pitcher entre años y el sesgo de nivel por altitud descrito arriba.

### Punto de control

| Criterio | Stuff+ | Referencia | ¿Lo supera? |
|---|---:|---:|---|
| Log loss contra el baseline por conteo (criterio original) | 1.687 | 1.644 | No |
| **Log loss contra el baseline sin conteo (criterio usado)** | **1.687** | **1.710** | **Sí** |
| Estabilidad | 0.164 | 0.173 | No (empate estadístico) |

El script se detuvo la primera vez con el criterio original y se reportó. Para completar el día se adoptó la **opción A**: Stuff+ no ve el conteo, así que su log loss se compara contra el baseline sin conteo. Ver Decisiones.

## 6. Sanity checks

**Stuff+ medio por tipo y altitud** (pitches con física válida, fuera de fold):

| Tipo | No Altitude | Medium | Extreme | Todos |
|---|---:|---:|---:|---:|
| Four-Seam | 107.3 | 92.7 | 91.4 | 99.1 |
| Sinker | 105.0 | 91.6 | 90.3 | 97.9 |
| Cutter | 107.4 | 99.3 | 96.4 | 101.2 |
| Slider | 109.1 | 102.2 | 99.0 | **104.2** |
| Curveball | 105.5 | 99.6 | 95.7 | 101.3 |
| Changeup | 102.5 | 93.0 | 89.1 | **97.0** |
| Splitter | 101.1 | 97.6 | 92.0 | 97.6 |
| **Todos** | **106.3** | **95.8** | **93.4** | 100.0 |

**Lectura:**
- El slider es el pitch con mejor Stuff+ y el cambio el peor, el orden habitual en modelos Stuff+ públicos.
- Como no se normaliza por altitud, **un mismo pitch vale ~13 puntos menos en altitud extrema que a nivel del mar**. Hay dos causas: el pitch se mueve menos y el modelo sabe que el entorno es peor para el pitcher.
- **Consecuencia para rankings:** los pitchers que lanzan mucho en altitud (Diablos, por ejemplo) aparecen castigados. Para comparar pitchers entre sí, conviene un Stuff+ "neutral" calculado con `score_at_altitude(df, "No Altitude")`. Queda como tarea del Día 5.

**Top 10 y bottom 10 de pitcher × tipo** (≥ 100 pitches; detalle en `reports/dia4/top_bottom_pitcher_tipo.csv`). La SD de Stuff+ entre pitcher × tipo es 6.4.

| # (B = bottom) | Pitcher | Tipo | n | Stuff+ | Velo | IVB | HB_arm | Spin | VAA_adj | ΔVelo vs recta | Lectura |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | pitcher_00875 | Cutter | 212 | 121.7 | 90.8 | 9.2 | −3.4 | 2631 | −6.4 | −2.8 | Cutter rápido con mucho spin, separado de la recta |
| 2 | pitcher_00332 | Four-Seam | 487 | 119.5 | 89.9 | **20.6** | 9.5 | 2347 | **−4.55** | 0 | Recta con mucho "ride" y VAA plano: el perfil clásico de élite |
| 3 | pitcher_00821 | Slider | 330 | 119.5 | 77.9 | 4.8 | −11.9 | 2440 | −6.6 | −10.9 | Sweeper: mucho quiebre al lado del guante y 11 mph menos que la recta |
| 4 | pitcher_00743 | Curveball | 315 | 118.7 | 73.0 | 3.4 | −14.2 | 2493 | −6.4 | −14.0 | Curva lenta con mucho quiebre horizontal |
| 5 | pitcher_00511 | Sinker | 487 | 118.6 | 86.0 | −4.3 | 14.9 | 2112 | −4.7 | 0 | Sinker de brazo bajo (salida a 3.2 ft): hunde y corre mucho |
| … | | | | | | | | | | | |
| B6 | pitcher_00161 | Four-Seam | 265 | 84.2 | **95.1** | 11.0 | 7.2 | 2316 | −5.4 | 0 | Rápida pero con poco IVB y poca extensión (4.7 ft) |
| B9 | pitcher_00834 | Changeup | 106 | 81.1 | 84.5 | 12.7 | 6.9 | 1875 | −7.0 | −6.0 | Cambio con mucho IVB, sin la caída que se espera |
| B10 | pitcher_00544 | Four-Seam | 138 | 79.7 | 87.6 | 14.9 | 6.5 | 2152 | −6.1 | 0 | Recta lenta, con IVB medio y VAA empinado |

**¿Tiene sentido? Sí.**
- El top lo encabezan perfiles reconocibles: recta con IVB de 20.6 in y VAA plano, sweeper, sinker de brazo bajo y cutter de mucho spin.
- El bottom está dominado por rectas de 88–95 mph con IVB de 11–15 in (la "zona muerta" de movimiento) y cambios con poca diferencia de velocidad o de caída contra la recta.
- La velocidad sola no basta: una recta de 95 mph aparece en el bottom por su falta de movimiento y extensión.

## 7. Importancia de features (PredictionValuesChange, modelo final de Stuff+)

| # | Feature | Importancia | | # | Feature | Importancia |
|---:|---|---:|---|---:|---|---:|
| 1 | BatterSide | 9.08 | | 12 | TotalBreak | 4.19 |
| 2 | **VAA_adj** | 8.30 | | 13 | ivb_diff_vs_fb | 4.10 |
| 3 | **velo_diff_vs_fb** | 7.68 | | 14 | Extension | 4.01 |
| 4 | InducedVertBreak | 7.34 | | 15 | HAA_adj | 2.96 |
| 5 | RelSpeed | 7.07 | | 16 | AutoPitchType | 2.72 |
| 6 | PitcherThrows | 6.58 | | 17 | release_dist_vs_fb | 2.35 |
| 7 | HB_arm | 6.34 | | 18 | RelSide_arm | 2.29 |
| 8 | **SpinRate** | **5.68** | | 19 | arm_angle | 2.29 |
| 9 | RelHeight | 5.13 | | 20 | altitude_category | 2.22 |
| 10 | pitch_usage_pct | 5.10 | | 21 | no_fb | 0.01 |
| 11 | hb_diff_vs_fb | 4.56 | | | | |

**Primera evidencia para H4 ("la forma importa más que el spin"):**
- `SpinRate` queda en el **lugar 8 de 21** (5.68).
- Las features de forma suman bastante más: IVB 7.34, HB 6.34 y TotalBreak 4.19, es decir **17.9**, o 26.6 si se agregan `ivb_diff_vs_fb` y `hb_diff_vs_fb`.
- Entre las 5 físicas más importantes hay dos de forma o trayectoria (`VAA_adj` e IVB) y una relacional (diferencia de velocidad contra la recta). La tercera de la lista, `RelSpeed`, es velocidad.
- **Advertencia:** PredictionValuesChange reparte la importancia entre variables correlacionadas. Para una prueba formal de H4 hace falta una ablación (quitar `SpinRate` contra quitar las de forma) en el Día 5.

`BatterSide` es la primera porque cambia mucho las probabilidades de ball y de hbp según el lado del bateador. Es un efecto de "platoon" legítimo (el diccionario la marca como `stuff_feature`), pero no describe la calidad del pitch. Vale la pena probar en el Día 5 un Stuff+ calificado en `BatterSide` neutral, promediando derecho y zurdo.

**Pitching+ y Location+:** la ubicación domina. En Pitching+, `PlateLocSide` vale 34.5 y `PlateLocHeight` 27.1, seguidas de `Strikes` y `BatterSide`. Las físicas aparecen después, con valores de 0.9 a 2.5.

## 8. API de scoring y prueba de `score_at_altitude`

`src/stuff_model.py` ofrece:
- `score(df, model)`: probabilidades de las 9 clases, xRV y escala plus.
- `score_at_altitude(df, altitude)`: traduce IVB y HB con los factores de `movement_translation.csv` (factor destino / factor origen, por tipo; los tipos con < 30 pares usan el factor de "Todos"). Recalcula `TotalBreak` y las diferencias contra la recta, cuya referencia se traduce con el factor de su propio tipo. Después fija `altitude_category` y califica. Los pitches que ya están en esa altitud no cambian: se verificó una diferencia máxima de 0.0.

**Prueba:** 1,000 rectas Four-Seam de nivel del mar con física válida (semilla 2026), calificadas con el modelo final.
- Antes de la traducción: IVB 16.99 in, HB 9.56 in y Stuff+ 107.3.
- En "Extreme Altitude": IVB 13.22 in y HB 6.88 in.

| Escenario | Cambio medio de Stuff+ | Mediana | p10 – p90 |
|---|---:|---:|---:|
| **Completo (movimiento + categoría)** | **−16.2** | −16.4 | −21.3 a −10.7 |
| Solo movimiento traducido | −7.8 | −8.2 | −13.3 a −1.3 |
| Solo categoría de altitud | −7.9 | −8.0 | −9.9 a −5.6 |
| Completo, a "Medium Altitude" | −14.2 | | |

**Lectura:** la mitad de la caída viene de la física (la recta pierde ~4 in de IVB y ~3 in de HB) y la otra mitad del entorno (el modelo sabe que en altitud extrema le va peor al pitcher). A "Medium Altitude" la caída es casi igual, porque esa categoría también tiene un entorno de muchas carreras: 4.1 carreras por 100 pitches contra 4.5 en Extreme.

**Limitación:** `VAA_adj` no se traduce. En la realidad, con menos IVB la recta llega más empinada, así que la prueba probablemente **subestima** la caída por movimiento.

## 9. Modelos binarios (Paso 8, opcional)

Se entrenaron con las features de Stuff+, solo sobre pitches InPlay, con predicciones fuera de fold por pitcher (depth 6, lr 0.05). Están en `preds_oof.parquet` como `p_gb` y `p_hard_hit`.

| Target | n | Tasa base | Log loss (tasa base) | Log loss modelo | AUC |
|---|---:|---:|---:|---:|---:|
| Rodado (`is_gb`) | 108,390 | 44.8% | 0.6878 | **0.6636** | **0.624** |
| Contacto duro (`hard_hit`) | 107,177 | 24.4% | 0.5559 | **0.5508** | 0.567 |

La física predice mejor *dónde* va la pelota (rodado) que *qué tan fuerte* (contacto duro). Es una primera evidencia para H3; la prueba formal queda para el Día 5.

## 10. Decisiones que tomé por mi cuenta

- **Pitching+ con depth 6:** acordado contigo; ver la sección 1.
- **Punto de control con el baseline sin conteo (opción A):** Stuff+ no ve el conteo por diseño, así que compararlo contra frecuencias por conteo no es justo. El criterio original se sigue reportando ("no superado").
- **Categóricas en one-hot** (`one_hot_max_size=10`): duplica la velocidad y no pierde información, porque tienen ≤ 7 niveles.
- **`border_count=128`:** la mitad del valor por defecto de CatBoost, por velocidad.
- **Búsqueda en una submuestra de 150k:** necesaria para el presupuesto de tiempo. Los modelos finales y los de cada split usan los datos completos.
- **Validación para early stopping:** 10% de los pitchers del train de cada split, separados por pitcher. En la búsqueda fue el 20%.
- **Modelo final con iteraciones fijas** (mediana de las 7 mejores iteraciones × 1.1) y sin validación, para aprovechar todos los datos.
- **Constantes de la escala plus:** salen de las predicciones fuera de fold, no del modelo final, para que la API y los rankings usen la misma escala.
- **`preds_oof` incluye pitches con `valid_physics = False`** (CatBoost maneja los valores raros), pero las constantes plus se calculan sin ellos. Para rankings, filtrar por `valid_physics`.
- **Pitches sin `pitcher_anon_id`** (2,546): no tienen fold, así que tampoco predicción fuera de fold.
- **Prueba de altitud:** se separó en "solo movimiento" y "solo categoría" para entender de dónde viene la caída.
- **Isotónica:** no se aplicó, porque ninguna clase pasó los umbrales. El código está listo por si se necesita.
- **Corrección a lo que reporté antes:** al detenerse en el punto de control dije que Stuff+ fallaba en el split park por "castigar el movimiento perdido". El diagnóstico muestra lo contrario: el modelo *subestima* lo mal que le va al pitcher en altitud extrema. Es un sesgo de nivel del entorno, no de la física.

## 11. Pendientes para el Día 5

1. **Stuff+ neutral para rankings:** calificar todos los pitches con `score_at_altitude(..., "No Altitude")` y con `BatterSide` promediado.
2. **Opción B:** entrenar Stuff+ con el conteo y calificar en conteo neutral, para hacer justo el log loss y probablemente mejorar la estabilidad.
3. **Opción C:** entrenar con el movimiento traducido a nivel del mar.
4. **Ablación para H4:** quitar `SpinRate` contra quitar las features de forma.
5. **Investigar la estabilidad de Stuff+ en 2024→25** (0.05).
6. **Traducir también `VAA_adj`** en `score_at_altitude`.
