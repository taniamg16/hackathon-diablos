# Día 3: features, traducción de movimiento por altitud y protocolo de evaluación

**Fecha:** 12 oct 2026
**Scripts:**
- `src/build_features.py`: se corre con `python src/build_features.py` usando `.venv` (~30 s).
- `src/eval_utils.py`: métricas compartidas para los Días 4–6.

**Salidas en `data/processed/`:**
- `stuff_features.parquet`: 631,147 filas × 30 columnas (`PitchUID`, 28 features y `axis_movement`).
- `feature_list.csv`
- `movement_translation.csv`
- `vaa_haa_coefs.csv`
- `splits.parquet`, actualizado con `park_split`.

**Otras salidas:** `reports/eval_protocol.md`, `reports/dia3/*.csv` y `reports/dia3_log.json`.

## 0. Pendientes del Día 2

**a. `.gitignore`.** Agregué cuatro patrones:
- `reports/**/eda_resultados.json`
- `reports/**/*.parquet`
- `reports/**/pa_ejemplos_raros.csv`
- `reports/**/*_pitch.csv`, como convención para cualquier CSV futuro con filas por pitch.

`git status` ya no lista los dos `eda_resultados.json` ni `pa_ejemplos_raros.csv`. Los demás archivos de `reports/` son agregados y los revisé uno por uno.

**b y c.** El baseline conteo × tipo y el baseline de clasificación están en la sección 5.

## 1. Features creadas

| Feature | Media | SD | p5 | Mediana | p95 | % faltante |
|---|---:|---:|---:|---:|---:|---:|
| RelSpeed | 87.42 | 5.55 | 77.53 | 88.39 | 94.90 | 0.00 |
| SpinRate | 2276 | 345 | 1548 | 2320 | 2744 | 0.01 |
| InducedVertBreak | 8.02 | 7.84 | −6.49 | 9.14 | 18.84 | 0.11 |
| HB_arm | 5.18 | 8.58 | −10.72 | 7.22 | 16.76 | 0.11 |
| RelHeight | 5.77 | 0.49 | 4.98 | 5.80 | 6.50 | 0.00 |
| RelSide_arm | 1.81 | 0.79 | 0.64 | 1.74 | 3.17 | 0.00 |
| Extension | 5.86 | 0.56 | 4.99 | 5.85 | 6.77 | 0.12 |
| SpinAxis_sin / SpinAxis_cos | −0.25 / −0.47 | 0.65 / 0.55 | | | | 0.11 |
| axis_deviation (°) | 0.17 | 8.70 | −5.28 | −1.60 | 10.72 | 0.11 |
| TotalBreak (in) | 13.91 | 5.72 | 3.99 | 14.67 | 22.50 | 0.11 |
| arm_angle (°) | 72.6 | 7.9 | 59.4 | 73.3 | 84.0 | 0.00 |
| VAA_adj (°) | −6.32 | 1.41 | −8.89 | −5.97 | −4.56 | 0.00 |
| HAA_adj (°) | −1.54 | 1.31 | −3.87 | −1.39 | 0.33 | 0.00 |
| velo_diff_vs_fb (mph) | −3.81 | 4.84 | −12.75 | −0.54 | 0.23 | 0.43 |
| ivb_diff_vs_fb (in) | −5.13 | 7.56 | −20.44 | −0.83 | 1.26 | 0.45 |
| hb_diff_vs_fb (in) | −4.68 | 8.14 | −21.34 | 0.00 | 4.14 | 0.45 |
| release_dist_vs_fb (ft) | 0.18 | 0.27 | 0.00 | 0.10 | 0.64 | 0.43 |
| pitch_usage_pct (%) | 33.0 | 17.9 | 6.7 | 31.0 | 64.7 | 0.40 |
| no_fb | 0.0001 | | | | | 0.40 |

**Sobre los faltantes:**
- El 0.40% corresponde a los 2,546 pitches sin `pitcher_anon_id`, que no tienen pitcher-temporada.
- El 0.43–0.45% de las diferencias contra la recta suma lo anterior y los pitches sin física.
- Se dejan como nulos.

**VAA_adj y HAA_adj.** Se ajustaron con una regresión por tipo de pitch, solo con el train de temporada y física válida. Los coeficientes están en `vaa_haa_coefs.csv`.

| Tipo | Pendiente VAA ~ PlateLocHeight | R² | Pendiente HAA ~ PlateLocSide_arm | R² |
|---|---:|---:|---:|---:|
| Four-Seam | 1.06 | 0.80 | 1.05 | 0.55 |
| Sinker | 1.14 | 0.76 | 1.04 | 0.53 |
| Cutter | 1.09 | 0.81 | 1.08 | 0.48 |
| Slider | 1.12 | 0.71 | 1.06 | 0.47 |
| Curveball | 1.04 | 0.55 | 1.09 | 0.48 |
| Changeup | 1.19 | 0.72 | 1.06 | 0.51 |
| Splitter | 1.24 | 0.72 | 1.05 | 0.57 |

La ubicación explica entre 55% y 81% del VAA crudo. Por eso el VAA crudo no puede entrar a Stuff+: casi todo lo que mide es dónde cruzó el pitch.

### ⚠️ axis_deviation no mide "seam-shifted wake" en estos datos

| Tipo | Media (°) | SD | p10 | p90 |
|---|---:|---:|---:|---:|
| Four-Seam | −1.52 | 0.62 | −2.19 | −0.77 |
| Sinker | −2.76 | 0.74 | −3.63 | −2.05 |
| Changeup | −4.26 | 2.37 | −6.38 | −2.45 |
| Cutter | 0.47 | 4.65 | −2.20 | 3.49 |
| Curveball | 4.27 | 6.37 | 1.38 | 7.98 |
| Slider | 6.32 | 15.59 | −2.75 | 15.72 |

En las rectas, la desviación es casi constante, con SD de 0.6°. Si fuera "seam-shifted wake" real, se esperarían SD de 10–20° y diferencias entre pitchers.

**Conclusión:**
- El `SpinAxis` de este Trackman se **infiere a partir del movimiento** (eje 2D). No es un eje de giro medido.
- El pequeño desplazamiento sistemático por tipo probablemente viene de que `SpinAxis` y el IVB/HB se calculan sobre tramos distintos de la trayectoria.
- Solo en slider y curva hay dispersión. Ahí probablemente refleja el componente de giro "gyro" y el ruido de medición, no un efecto de costura.
- **Con estos datos, H4 ("la forma importa más que el spin") no se puede probar vía SSW.** Habría que probarla comparando la importancia de las features de forma (IVB, HB, TotalBreak, diferencias contra la recta) contra las de giro (`SpinRate`, `SpinAxis`).
- Mantengo `axis_deviation` en la lista porque así lo pide el plan, pero espero que aporte poco.

## 2. Features de arsenal: sanity checks

**Recta principal por pitcher-temporada:**

| Recta principal | Pitcher-temporadas |
|---|---:|
| Four-Seam | 1,128 |
| Sinker | 493 |
| Cutter | 2 |
| Sin recta (`no_fb = 1`) | 4 |

**Origen de la referencia de la recta:**

| Referencia | Pitches |
|---|---:|
| Misma categoría de altitud (≥15 rectas ahí) | 595,743 |
| Toda la temporada | 32,595 |
| Sin referencia | 2,809 |

**Mediana de cada diferencia por tipo**, sin contar la recta principal (con ella todo es 0). El detalle por tipo de recta está en `reports/dia3/arsenal_sanity_por_recta.csv`.

| Tipo | Velo vs recta (mph) | IVB vs recta (in) | HB vs recta (in) | Distancia de salida (ft) | Uso (%) |
|---|---:|---:|---:|---:|---:|
| Changeup | −7.0 | −6.4 | +1.0 | 0.26 | 19.7 |
| Splitter | −8.0 | −9.7 | −3.6 | 0.24 | 8.5 |
| Slider | −7.8 | −10.3 | −12.9 | 0.26 | 27.7 |
| Curveball | −12.5 | −20.8 | −17.4 | 0.26 | 15.6 |
| Cutter | −2.3 | −3.5 | −7.1 | 0.22 | 14.1 |
| Sinker (si la principal es Four-Seam) | −0.3 | −3.4 | +3.4 | 0.20 | 16.6 |
| Four-Seam (si la principal es Sinker) | +0.4 | +3.7 | −3.2 | 0.22 | 20.4 |

**Lectura:**
- Todas las direcciones tienen sentido físico:
  - las rompientes van más lento y con menos IVB;
  - el slider y la curva quiebran hacia el lado del guante (HB negativo);
  - el sinker corre hacia el lado del brazo y cae más que la recta.
- **El cambio está −7.0 mph contra la recta**, por debajo del rango esperado de −8 a −10. No es un error de cálculo:
  - el cambio contra una Four-Seam principal da −7.3 mph y contra un Sinker principal −6.4;
  - la diferencia entre medianas de toda la liga es −8.4 (91.9 contra 83.5), pero eso mezcla a pitchers distintos;
  - lo que importa es la diferencia dentro de cada pitcher, y en la LMB es menor que la referencia de MLB.

## 3. Conjuntos de features (`feature_list.csv`)

| Modelo | n | Features |
|---|---:|---|
| **Stuff+** | **24** | 14 físicas (`RelSpeed`, `SpinRate`, `InducedVertBreak`, `HB_arm`, `RelHeight`, `RelSide_arm`, `Extension`, `SpinAxis_sin`, `SpinAxis_cos`, `axis_deviation`, `TotalBreak`, `arm_angle`, `VAA_adj`, `HAA_adj`) + 6 de arsenal (`velo_diff_vs_fb`, `ivb_diff_vs_fb`, `hb_diff_vs_fb`, `release_dist_vs_fb`, `pitch_usage_pct`, `no_fb`) + 4 categóricas (`AutoPitchType`, `PitcherThrows`, `BatterSide`, `altitude_category`) |
| **Location+** | **8** | `PlateLocHeight`, `PlateLocSide`, `Balls`, `Strikes`, `BatterSide`, `PitcherThrows`, `AutoPitchType`, `altitude_category` |
| **Pitching+** | **28** | La unión de las dos anteriores |

El script verifica con un `assert` que ninguna feature sea un ID, `year`, `PitchUID` ni un target o resultado.

## 4. Traducción de movimiento por altitud (`movement_translation.csv`)

**Método:**
- Los pares son mismo pitcher + mismo tipo + misma temporada, con ≥15 pitches con física válida en No Altitude y ≥15 en la altitud comparada.
- El **factor** es la pendiente de la regresión sin intercepto del promedio en altitud sobre el promedio a nivel del mar.
- Los IC al 95% salen de un bootstrap por pitcher (2,000 réplicas), porque el mismo pitcher aparece en dos temporadas.
- El modelo **proporcional** (altitud = factor × mar) se compara contra un **desplazamiento constante** (altitud = mar + c). Ambos tienen un solo parámetro. Se comparan con RMSE validado dejando fuera un pitcher a la vez.

### Altitud extrema contra nivel del mar

| Tipo | Pares | **Factor IVB [IC 95%]** | Δ IVB constante (in) | **Factor HB_arm [IC 95%]** | Δ HB constante (in) | ΔVelo (mph) | ΔSpin (rpm) | ΔSpeedDrop (mph) |
|---|---:|---|---:|---|---:|---:|---:|---:|
| Four-Seam | 710 | **0.778** [0.773, 0.783] | −3.70 | **0.719** [0.711, 0.727] | −2.75 | +0.09 | +2 (n.s.) | −1.36 |
| Sinker | 384 | **0.759** [0.748, 0.770] | −2.27 | **0.729** [0.719, 0.738] | −4.22 | +0.08 | −2 (n.s.) | −1.33 |
| Cutter | 79 | 0.788 [0.762, 0.816] | −2.27 | 0.769 [0.664, 0.859] | −0.40 | +0.33 | −15 (n.s.) | −0.87 |
| Slider | 535 | **0.712** [0.682, 0.746] | −0.73 | **0.668** [0.647, 0.690] | +1.28 | +0.41 | +35 | −0.75 |
| Curveball | 170 | **0.755** [0.736, 0.777] | +1.83 | **0.689** [0.670, 0.707] | +3.31 | +0.08 | +10 (n.s.) | −0.92 |
| Changeup | 271 | **0.708** [0.685, 0.731] | −2.03 | **0.686** [0.672, 0.698] | −4.28 | −0.36 | −8 (n.s.) | −1.11 |
| Splitter | 17 | 0.588 [0.433, 0.725] | −0.77 | 0.610 [0.536, 0.670] | −2.86 | −0.33 | −28 (n.s.) | −0.88 |
| Todos | 2,166 | 0.768 | −1.99 | 0.709 | −1.64 | +0.12 | +8 | −1.12 |

### Altitud media contra nivel del mar

| Tipo | Factor IVB | Factor HB_arm |
|---|---:|---:|
| Four-Seam | 0.836 | 0.790 |
| Sinker | 0.812 | 0.809 |
| Slider | 0.780 | 0.729 |
| Curveball | 0.840 | 0.763 |
| Changeup | 0.761 | 0.770 |

Los IC y los demás tipos están en el CSV.

### ¿Proporcional o constante?

**El modelo proporcional gana en las 16 combinaciones de tipo y altitud**, para IVB y para HB. Por ejemplo, para el IVB de la recta en altitud extrema el RMSE es 1.05 in con el proporcional y 1.22 in con el constante.

Además, el modelo constante da signos opuestos según el tipo: la curva *gana* +1.8 in de IVB porque el suyo es negativo. Eso solo se explica si el efecto es multiplicativo: **el aire reduce el movimiento en ambas direcciones**.

Para el simulador: `mov_altitud = factor[tipo, altitud] × mov_mar`.

### Comparación contra la física (~0.80)

- **La velocidad de salida y el spin no cambian:** ±0.4 mph, y la mayoría de los cambios de spin no son significativos. Es lo esperado, porque los genera el brazo y no el aire.
- **El arrastre sí baja:** `SpeedDrop` es −1.36 mph en la recta, es decir ~16% menos pérdida de velocidad. Es coherente con un aire menos denso.
- **El IVB de la recta (0.778) y del sinker (0.759) está un poco por debajo de 0.80.** El 0.80 es la razón de densidades de la atmósfera estándar, que asume 0.4 °C a 2,240 m. A la misma temperatura, la razón de presiones a 2,240 m es ~0.77, así que 0.78 es justo lo que predice el efecto Magnus para juegos en clima templado. A eso se suma que el vuelo es un poco más corto (menos arrastre), lo que reduce el movimiento acumulado otro 1–2%.
- **El HB (0.67–0.73) y las rompientes y el cambio (0.69–0.71) pierden más de lo que explica la densidad.** Hipótesis, en orden de plausibilidad:
  1. Parte del movimiento de esos pitches no es Magnus puro: efectos de costura y componente gyro, que no escalan igual.
  2. Cada estadio tiene su propia unidad Trackman con su propia calibración. Un sesgo horizontal por parque se confundiría con el efecto de altitud. No se puede separar sin un ID de estadio.
  3. Las categorías mezclan estadios. "No Altitude" incluye parques que no están al nivel del mar, y "Extreme" agrupa ~5 estadios. Esto empujaría los factores *hacia* 1, así que no explica que salgan menores a 0.80.
- **Medium** (IVB de la recta 0.84) es consistente con estadios de ~1,300–1,600 m.

## 5. Baselines

### Run value

Las particiones y métricas son las de `eval_utils.py`.

| Split | Baseline | RMSE pitch | **RMSE pitcher × tipo** | Corr. ponderada | Piso de ruido | % var. explicable |
|---|---|---:|---:|---:|---:|---:|
| season | nulo (conteo) | 0.19333 | **0.02118** | −0.106 | 0.02022 | 0% |
| season | **conteo × tipo** | 0.19333 | **0.02117** | 0.070 | 0.02022 | 0.2% |
| pitcher | nulo (conteo) | 0.19458 | **0.01898** | −0.132 | 0.01716 | 0% |
| pitcher | **conteo × tipo** | 0.19457 | **0.01886** | 0.122 | 0.01716 | 6.9% |
| park | nulo (conteo) | 0.20191 | **0.02351** | −0.035 | 0.02094 | 0% |
| park | **conteo × tipo** | 0.20188 | **0.02335** | 0.170 | 0.02094 | 6.5% |

**Lectura:**
- Conocer el tipo de pitch, además del conteo, captura apenas un 7% de la varianza explicable entre pitchers, y casi nada en la temporada nueva.
- Las diferencias de valor entre tipos de pitch son pequeñas comparadas con las diferencias *dentro* de cada tipo. Eso es justo lo que debe capturar Stuff+.
- La correlación negativa del baseline nulo es un artefacto. Su xRV por grupo solo varía con la mezcla de conteos, y los pitchers que trabajan en conteos de ventaja (xRV más bajo) no son necesariamente mejores.

### Clasificación (`outcome_class`)

La referencia es la frecuencia de cada clase por conteo, calculada solo con train y con suavizado de Laplace +1.

| Split | Log loss: frecuencia global | **Log loss: por conteo** | Brier multiclase: por conteo |
|---|---:|---:|---:|
| season | 1.7185 | **1.6561** | 0.7620 |
| pitcher | 1.7104 | **1.6442** | 0.7579 |
| park | 1.7174 | **1.6513** | 0.7571 |

**Brier por clase** (baseline por conteo, split season):

| Clase | Brier |
|---|---:|
| ball | 0.2298 |
| called_strike | 0.1254 |
| whiff | 0.0998 |
| foul | 0.1386 |
| hbp | 0.0038 |
| in_play_out | 0.1012 |
| single | 0.0431 |
| xbh | 0.0135 |
| hr | 0.0068 |

Los otros splits están en `reports/dia3/baselines_clasificacion.csv`.

El conteo mejora sobre todo `called_strike`: su Brier baja de 0.138 a 0.125. En 3-0, por ejemplo, el bateador casi nunca le tira.

## 6. Referencia de estabilidad: RV(t) → RV(t+1)

Pitchers con ≥ 200 pitches en t y en t+1.

| Predictor de RV(t+1) | Pares | Corr (juntos) | Ponderada | 2024→25 | 2025→26 |
|---|---:|---:|---:|---:|---:|
| **RV observado (t)** | 335 | **0.173** | 0.160 | 0.223 | 0.243 |
| xRV conteo × tipo (t) | 335 | −0.011 | −0.039 | −0.126 | 0.099 |

El run value observado de un pitcher es muy poco estable de un año a otro (r ≈ 0.17–0.24). Esa es la meta que Stuff+ debe superar. Un xRV basado en la física debería ser más estable, porque quita el ruido de los resultados (BABIP, secuencia y defensa).

## 7. Decisiones que tomé por mi cuenta

- **HAA se ajusta con PlateLocSide normalizado al brazo** (signo invertido para zurdos). Con `PlateLocSide` crudo, la pendiente cambia de signo entre derechos (+1.05) y zurdos (−1.06), y la correlación baja de 0.74 a 0.42.
- **VAA_adj y HAA_adj se expresan en grados** a la ubicación media del tipo, como residuo más la media del tipo, y no como residuo puro. Es equivalente para el modelo, porque `AutoPitchType` es una feature, y además se puede interpretar en grados.
- **El eje inferido por el movimiento** se calcula como (180° + atan2(HB_arm, IVB)) mod 360, en la misma convención que `SpinAxis` (180° = backspin puro). También se guarda como `axis_movement` en el parquet, aunque no es una feature.
- **Las referencias de la recta usan solo pitches con física válida.** La recta principal se elige con todos los pitches.
- **Los pitches de la recta principal tienen diferencias exactamente 0**, como pide el plan, aunque se desvíen de su propio promedio.
- **`pitch_usage_pct`** se calcula sobre todos los pitches del pitcher-temporada, en todas las altitudes.
- **La traducción usa promedios por par.** El factor es Σxy/Σx², con IC por bootstrap por pitcher (semilla 2026). Para elegir entre el modelo proporcional y el constante se usa validación dejando fuera un pitcher a la vez, para no favorecer a ninguno por sobreajuste.
- **Suavizado de Laplace (+1)** en el baseline de clasificación, para que ninguna clase tenga probabilidad 0 y el log loss sea finito.
- **Se agregó el baseline "frecuencia global"** (sin conteo) para mostrar cuánto aporta el conteo.
- **Estabilidad:** se reportan los pares juntos y por separado, porque el nivel de RV cambia entre temporadas. El protocolo exige que el xRV(t) de los modelos venga de predicciones fuera de fold por pitcher.
- **`eval_utils.py` como módulo compartido**, para que los Días 4–6 no reimplementen las métricas.
- **Features físicas.** No incluí `VertRelAngle`, `HorzRelAngle_arm` ni `SpeedDrop`, aunque `columns_final.csv` las recomendaba, porque el plan del Paso 1 no las lista. Son candidatas para una prueba de ablación en el Día 4.
