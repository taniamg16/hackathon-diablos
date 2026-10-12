# Protocolo de evaluación (Días 4–6)

**Fijado el:** 12 oct 2026 (Día 3)
**Código:** `src/eval_utils.py`. Todo modelo se evalúa con esas funciones; no se reimplementan métricas.
**Valores de referencia:** `reports/dia3/baselines_run_value.csv` y `baselines_clasificacion.csv`. Se regeneran con `python src/build_features.py`.

## 1. Datos de evaluación

- Se usa `load_eval_frame()`, que une `stuff_targets.parquet` con `splits.parquet` y conserva solo los pitches con `run_value`. Son 630,411 pitches.
- **Target de run value:** `run_value`, positivo = bueno para el bateador.
- **Target de clasificación:** `outcome_class`, con 9 clases: `ball`, `called_strike`, `whiff`, `foul`, `hbp`, `in_play_out`, `single`, `xbh` y `hr`.
- **Features:** solo las de `data/processed/feature_list.csv`, según el modelo (Stuff+, Location+ o Pitching+).
- Las filas con `valid_physics = False` se pueden excluir del entrenamiento. Si se excluyen de la evaluación, hay que decirlo y reportar también las métricas sin excluirlas.

## 2. Particiones (`data/processed/splits.parquet`, fijas)

| Split | Columna | Train | Test | Qué responde |
|---|---|---|---|---|
| **season** | `season_split` | 2024–2025 (498,046 pitches) | 2026 (133,101) | ¿Generaliza a una temporada nueva? |
| **pitcher** | `pitcher_fold` | 4 de 5 folds | 1 fold, rotando | ¿Generaliza a pitchers que nunca vio? (anti-memorización) |
| **park** | `park_split` | No Altitude + Medium (447,992) | Extreme Altitude (183,155) | ¿Generaliza a altitud extrema sin haberla visto? |

**Detalles del split pitcher:**
- Es GroupKFold de 5 por `pitcher_anon_id`.
- Se verificó que ningún pitcher aparece en más de un fold (1,044 pitchers, unos 209 por fold).
- Las predicciones se hacen fuera de fold y se concatenan, así que cada pitch se predice una sola vez. Las métricas se calculan sobre esa concatenación.
- Los 2,546 pitches sin `pitcher_anon_id` no tienen fold y quedan fuera de este split.

**Detalles del split park:**
- 817 pitchers lanzan tanto en train como en test. Es intencional: el split mide la altitud, no al pitcher.
- Un modelo que use `altitude_category` como feature verá en test una categoría que nunca vio en entrenamiento. Debe manejarlo (por ejemplo, con la traducción de movimiento del Día 3) o reportar que no aplica.

**Ajustes y preprocesamiento:** cualquier transformación aprendida (escaladores, codificaciones de target, tablas de frecuencia, coeficientes de VAA/HAA) se ajusta solo con el train de cada split. Hay una excepción ya fijada: `VAA_adj` y `HAA_adj` usan coeficientes del train de temporada para todos los splits. Solo dependen de la física de la trayectoria y no de resultados.

**Búsqueda de hiperparámetros:** dentro del train de cada split (por ejemplo, GroupKFold interno por pitcher). Nunca con el test.

## 3. Métricas de clasificación (`outcome_class`)

`cls_metrics(test)` requiere columnas `p_<clase>` para las 9 clases. Calcula:
- **Log loss multiclase.** Es la métrica principal. Las probabilidades se recortan a [1e-15, 1] y se renormalizan.
- **Brier por clase**, que es el error cuadrático uno-contra-resto, y el Brier multiclase (suma de los 9).
- **Curvas de calibración** con `calibration_table(test)`: deciles de probabilidad predicha contra frecuencia observada, por clase. Se reportan al menos para `whiff`, `called_strike`, `ball` y `in_play_out`.

**Referencia:** la frecuencia de cada clase por conteo, calculada solo con train, con suavizado de Laplace (+1).

| Split | Log loss: frecuencia global | **Log loss: frecuencia por conteo (referencia)** | Brier multiclase (referencia) |
|---|---:|---:|---:|
| season | 1.7185 | **1.6561** | 0.7620 |
| pitcher | 1.7104 | **1.6442** | 0.7579 |
| park | 1.7174 | **1.6513** | 0.7571 |

## 4. Métricas de run value

`rv_metrics(test, pred_col="xrv", rmse_null_group=...)` calcula:

1. **RMSE por pitch.**
2. **RMSE por pitcher × tipo.** Se usan grupos con ≥ 50 pitches en el test (`MIN_N_GROUP`) y se compara el xRV promedio contra el RV observado promedio. Es la **métrica principal**.
3. **Correlación ponderada por n** entre el xRV promedio y el RV observado promedio de cada pitcher × tipo.
4. **Piso de ruido:** √media(var/n). Es el RMSE que tendría incluso un modelo perfecto, solo por el tamaño de muestra.
5. **% de varianza explicable capturada:**
   ```
   (RMSE_null² − RMSE_modelo²) / (RMSE_null² − piso²) × 100
   ```
   Se calcula a nivel pitcher × tipo, con el RMSE del baseline nulo y el piso del mismo split. 0% equivale al baseline nulo; 100% equivale a alcanzar el piso de ruido.

Si el modelo predice clases, el run value esperado se calcula como xRV = Σ p_clase × valor, usando `data/processed/run_values.csv`. Para Stuff+ se usan los valores con `count = "neutral"`; para xRV por conteo, los de clase × conteo.

**Referencias:**

| Split | Baseline | RMSE pitch | **RMSE pitcher × tipo** | Corr. ponderada | Piso de ruido | % var. explicable |
|---|---|---:|---:|---:|---:|---:|
| season | nulo (media por conteo) | 0.19333 | **0.02118** | −0.106 | 0.02022 | 0% |
| season | conteo × tipo | 0.19333 | 0.02117 | 0.070 | 0.02022 | 0.2% |
| pitcher | nulo | 0.19458 | **0.01898** | −0.132 | 0.01716 | 0% |
| pitcher | conteo × tipo | 0.19457 | 0.01886 | 0.122 | 0.01716 | 6.9% |
| park | nulo | 0.20191 | **0.02351** | −0.035 | 0.02094 | 0% |
| park | conteo × tipo | 0.20188 | 0.02335 | 0.170 | 0.02094 | 6.5% |

## 5. Estabilidad

Se calcula con `stability(ev, value_col)`:

- **Muestra:** pitchers con ≥ 200 pitches (`MIN_N_STAB`) en el año t y en el t+1. Se juntan los pares 2024→25 y 2025→26.
- **Pregunta:** ¿el xRV promedio del pitcher en t predice su RV observado promedio en t+1?
- **Cómo se obtiene xRV(t):** con las **predicciones fuera de fold del split pitcher**, para que el modelo nunca haya visto a ese pitcher. Si no, la estabilidad se infla por memorización.
- **Criterio de éxito:** el modelo debe superar la correlación de RV(t) → RV(t+1).
- **Qué se reporta:** la correlación de Pearson juntando ambos pares (métrica principal), la ponderada por min(n_t, n_t1) y la de cada par por separado.

**Valor a superar:**

| Predictor de RV(t+1) | Pares | Corr (juntos) | Corr ponderada | 2024→25 | 2025→26 |
|---|---:|---:|---:|---:|---:|
| **RV observado (t)** | 335 | **0.173** | 0.160 | 0.223 (181) | 0.243 (154) |
| xRV conteo × tipo (t) | 335 | −0.011 | −0.039 | −0.126 | 0.099 |

La correlación con ambos pares juntos es menor que la de cada par, porque el nivel promedio de RV cambia entre temporadas. Por eso se reportan los tres valores.

## 6. Reglas

- Siempre se reportan los tres splits. No se elige el "mejor split".
- La tabla de cada modelo lleva las mismas columnas que las de las secciones 3 y 4, más la estabilidad.
- **Prohibido como feature:** IDs, `year`, `PitchUID`, cualquier target o resultado (`PitchCall`, `play_result`, `ExitSpeed`, `run_value`, etc.) y, en Stuff+, cualquier variable de ubicación. `build_features.py` tiene un `assert` que lo verifica.
- Las semillas son fijas (2026) y cada modelo deja su script en `src/`.
