# Día 5b: mejoras a la proyección (sin reentrenar)

**Fecha:** 12 oct 2026 | **Rama:** `dia5b-mejoras` (sale de `dia5-ajustes`)

**Script:** `src/improve_projection.py`. Se corre con `python src/improve_projection.py` (~1 min) y requiere `preds_oof.parquet` con las columnas del Día 5.

**Salidas:**
- `data/processed/projection_coefs.json`: coeficientes de la proyección.
- `data/processed/pitcher_season_metrics.parquet`: métricas por pitcher-temporada + `proyeccion_plus` (no está en el repo).
- `reports/dia5b/*.csv`, `pesos_efectivos.png` y `reports/dia5b_log.json`.
- `src/stuff_model.py` agrega `project()`.

**Datos:** 626,379 pitches con física válida, run value y predicción fuera de fold del Día 5. Todas las métricas son fuera de fold por pitcher.

**Convención:** se correlaciona −plus para que "positivo = predice". Los IC 95% son por bootstrap sobre pitchers.

## 1. Prueba con más potencia: mitades por juego

**Diseño:**
- Pitcher-temporadas con ≥ 200 pitches y ≥ 4 juegos: **1,028**, contra 335 pares en la prueba de año siguiente.
- En cada repetición, los juegos completos de cada pitcher-temporada se reparten al azar entre la mitad A y la mitad B, con la mitad de los juegos en cada una.
- La métrica de la mitad A predice el RV de la mitad B. Se promedian 50 repeticiones.
- **"Ajustado por entorno"** = residuo del RV de B tras una regresión sobre su % de pitches en altitud extrema.

| Métrica (mitad A) | r con el RV de B | IC 95% | r con el RV de B ajustado | IC 95% |
|---|---:|---|---:|---|
| Stuff+ neutral | **0.157** | [0.104, 0.206] | **0.164** | [0.112, 0.214] |
| Stuff+ type_adj | 0.152 | [0.097, 0.204] | 0.159 | [0.105, 0.212] |
| **Pitching+ neutral** | **0.258** | [0.216, 0.302] | **0.254** | [0.212, 0.297] |
| RV observado | 0.173 | [0.132, 0.216] | 0.160 | [0.119, 0.201] |

**Lectura:**
- **Con más potencia, Stuff+ neutral empata con el RV observado** (0.157 contra 0.173), y **lo supera ligeramente con el RV ajustado por entorno** (0.164 contra 0.160).
- El 0.084 del año siguiente (Día 5) era sobre todo ruido de una muestra de 335 pares, más un cambio de nivel entre temporadas: los IC de esta prueba son la mitad de anchos.
- Al ajustar por entorno, el RV observado baja (0.173 → 0.160), porque parte de su "poder" era el estadio. Stuff+ neutral sube, porque ya no tiene ese componente.
- **Pitching+ neutral sigue siendo el mejor** (0.26) y gana con claridad: sus IC no se traslapan con los del RV.

## 2. Agregación por tipo de pitch: `stuff_plus_type_adj`

**Definición:** `stuff_plus_neutral − promedio de la liga de su tipo de pitch + 100`. El promedio se calcula en el train de temporada (2024–25). El promedio por pitcher es la media por pitch, que ya pondera por uso.

| Promedio de la liga en train | Four-Seam | Sinker | Cutter | Slider | Curveball | Changeup | Splitter |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stuff+ neutral | 101.1 | 98.2 | 100.7 | 102.9 | 98.6 | 95.3 | 94.7 |

| Prueba | Stuff+ neutral | Stuff+ type_adj |
|---|---:|---:|
| Mitades por juego, crudo | 0.157 [0.104, 0.206] | 0.152 [0.097, 0.204] |
| Mitades por juego, ajustado | 0.164 [0.112, 0.214] | 0.159 [0.105, 0.212] |
| Año siguiente (335 pares) | 0.084 [−0.034, 0.195] | 0.082 [−0.039, 0.199] |

**No mejora.** Es igual o ligeramente peor en las tres pruebas. Quitar el efecto de la mezcla de pitches también quita información útil: lanzar más sliders, que es el pitch con mejor Stuff+, sí ayuda a prevenir carreras. Se conserva como columna (`stuff_type_adj` en `pitcher_season_metrics.parquet`) para comparar pitches de distinto tipo, pero **no se usa para rankings ni para proyección**.

## 3. Proyección combinada

**Modelo lineal:**
- Objetivo: el RV de B.
- Términos: z(−Stuff+ neutral), z(−Pitching+ neutral) y z(RV de A), cada uno con su interacción con log(n de A), más log(n) como término principal.
- Las features se estandarizan con las medias y SD del train de cada ajuste.

**Datos para ajustar y evaluar:**
- *Dentro de la temporada:* pitcher-temporadas con ≥ 400 pitches. Se toman N = 50, 100, 200 o 300 pitches al azar (10 muestras por N) y el objetivo es el RV del resto de la temporada.
- *Temporada completa:* las métricas de toda la temporada t predicen el RV de t+1. Son los 335 pares del Día 5.

**Validación:**
- *Temporada:* se ajusta con 2024–2025 y se evalúa con 2026. En temporada completa, se ajusta con el par 2024→25 y se evalúa con 2025→26.
- *Pitcher:* GroupKFold de 5 particiones, con los mismos folds del Día 2.

**Correlación con el RV objetivo, fuera de muestra:**

| N | Validación | **Combinada** | Stuff+ neutral | Pitching+ neutral | RV observado | Ganancia sobre la mejor sola |
|---|---|---:|---:|---:|---:|---:|
| 50 | pitcher (622 pt) | **0.284** [0.220, 0.346] | 0.237 | 0.251 | 0.142 | **+0.033** |
| 100 | pitcher | **0.299** [0.243, 0.356] | 0.233 | 0.286 | 0.159 | +0.013 |
| 200 | pitcher | **0.311** [0.254, 0.365] | 0.216 | 0.305 | 0.196 | +0.006 |
| 300 | pitcher | **0.272** [0.222, 0.322] | 0.190 | 0.266 | 0.191 | +0.006 |
| temporada completa → t+1 | pitcher (335 pares) | 0.234 [0.113, 0.333] | 0.084 | 0.234 | 0.176 | 0.000 |
| 50 | temporada (99 pt de 2026) | **0.328** [0.184, 0.452] | 0.252 | 0.261 | 0.185 | +0.067 |
| 100 | temporada | **0.352** [0.199, 0.473] | 0.250 | 0.303 | 0.200 | +0.049 |
| 200 | temporada | **0.347** [0.211, 0.451] | 0.232 | 0.310 | 0.224 | +0.037 |
| 300 | temporada | **0.299** [0.180, 0.395] | 0.194 | 0.276 | 0.204 | +0.023 |
| temporada completa → t+1 | temporada (154 pares 2025→26) | 0.343 [0.207, 0.481] | 0.201 | 0.337 | 0.248 | +0.006 |

pt = pitcher-temporadas.

**¿Gana? Sí, según el criterio** (≥ la mejor métrica sola en todos los N y en ambas validaciones), **pero la ganancia es modesta:**
- La mejora real está en **muestras chicas**: +0.03 con 50 pitches en la validación por pitcher, y +0.07 en 2026.
- A partir de ~200 pitches, la combinada prácticamente **es Pitching+ neutral** (+0.006).
- Con la temporada completa empatan.
- Ninguna diferencia es significativa: los IC de la combinada y de Pitching+ se traslapan en todos los N.

**Pesos efectivos** (modelo final con todos los datos). El peso es el cambio en carreras por pitch proyectadas por 1 DE de la métrica, en milésimas; el % es la participación en valor absoluto.

| N | Stuff+ neutral | Pitching+ neutral | RV observado | Stuff+ % | Pitching+ % | RV % |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | **1.6** | 1.3 | 0.5 | **47%** | 38% | 15% |
| 100 | 1.2 | 2.1 | 1.1 | 27% | 48% | 25% |
| 200 | 0.8 | 2.8 | 1.7 | 15% | 53% | 32% |
| 300 | 0.5 | 3.3 | 2.0 | 9% | 57% | 35% |
| 500 | 0.2 | 3.8 | 2.5 | 3% | 59% | 39% |
| 1000 | −0.2 | 4.6 | 3.1 | 2% | 58% | 39% |
| 2000 | −0.6 | 5.4 | 3.7 | 6% | 56% | 38% |

![Pesos efectivos](dia5b/pesos_efectivos.png)

**Lectura:**
- Con 50 pitches, **Stuff+ es la métrica que más pesa**: el RV observado de 50 pitches es casi puro ruido.
- Conforme crece la muestra, el peso pasa a **Pitching+**, y el **RV observado** gana confianza.
- Con más de ~700 pitches, el peso de Stuff+ se vuelve ligeramente **negativo**. No significa que "más stuff es peor": Stuff+ y Pitching+ comparten las features físicas, y con muestras grandes el modelo usa Stuff+ para corregir el exceso de peso que Pitching+ le da a la física. Es un efecto de colinealidad, de magnitud pequeña. Para temporadas completas conviene leer la proyección como "Pitching+ + RV".

**Implementación:**
- `stuff_model.project(stuff, pitching, rv, n)` devuelve `(proyeccion_rv, proyeccion_plus)` y acepta escalares o arreglos.
- Los coeficientes están en `data/processed/projection_coefs.json`.
- **`proyeccion_plus`** = 100 − 10 × (proyección − media) / DE, con la media y DE de las pitcher-temporadas con ≥ 200 pitches (1,039; media 100, DE 10, rango 74–140).
- Se verificó que `project()` reproduce exactamente la columna (diferencia máxima ~1e-14).
- **Ejemplo:** un pitcher con Stuff+ 115, Pitching+ 100 y RV 0 proyecta **112.6 con 50 pitches** (la proyección confía en su stuff) y **97.8 con 1,000 pitches**, porque para entonces sus resultados y su Pitching+ dicen que es promedio.

**Top 5 de `proyeccion_plus` en 2026** (≥ 200 pitches; la temporada 2026 está incompleta):

| Pitcher | n | Stuff+ neutral | Pitching+ neutral | RV por pitch | proyeccion_plus |
|---|---:|---:|---:|---:|---:|
| pitcher_00465 | 357 | 112.7 | 104.8 | −0.028 | 137.6 |
| pitcher_00469 | 283 | 105.1 | 104.4 | −0.036 | 133.6 |
| pitcher_00456 | 220 | 107.3 | 103.9 | −0.014 | 124.9 |
| pitcher_00743 | 347 | 113.6 | 102.8 | −0.022 | 124.3 |
| pitcher_00626 | 354 | 109.8 | 103.6 | −0.007 | 124.2 |

El top 10 completo está en `reports/dia5b_log.json`.

## 4. Conclusión para el Día 7

1. **El "punto débil" del Día 5 era sobre todo falta de potencia.** Con 1,028 pitcher-temporadas, Stuff+ neutral predice tan bien como el RV observado (0.157 contra 0.173) y un poco mejor ajustando por entorno (0.164 contra 0.160).
2. **La métrica para proyectar es la combinada (`proyeccion_plus`),** que en la práctica es Stuff+ con muestras chicas y Pitching+ + RV con muestras grandes. Para rankings de talento puro sigue valiendo `stuff_plus_neutral`.
3. **`stuff_plus_type_adj` no aporta.** No se usa.

## 5. Decisiones que tomé por mi cuenta

- **Mitades por juego:** en cada pitcher-temporada, la mitad (redondeada hacia abajo) de sus juegos va a A y el resto a B. Se excluyen las pitcher-temporadas con < 4 juegos (11).
- **Ajuste por entorno del punto 1:** residuo de una regresión del RV de B sobre su % de pitches en altitud extrema, como pediste. En el Día 5 se usó la media por temporada y categoría; ambos ajustes dan conclusiones iguales.
- **"Temporada completa" = temporada t → RV de t+1**, porque dentro de una temporada completa no queda resto que predecir. Se incluye en el mismo modelo con su n real, y la interacción con log(n) le asigna sus propios pesos.
- **10 muestras de N pitches por pitcher-temporada** para ajustar y evaluar; el RV objetivo es el del resto de la temporada. Las semillas son fijas por pitcher-temporada y muestra (no se usa `hash()`, que cambia en cada ejecución).
- **Criterio de "gana":** correlación de la combinada ≥ la de la mejor métrica sola en cada N y en ambas validaciones. Por eso se agregó `project()`, aunque la ganancia sea modesta.
- **`projection_coefs.json` va en `data/processed/`** y no en `models/`: son 8 coeficientes agregados, sin datos de pitchers, y así la API funciona sin reentrenar.
- **`pitcher_season_metrics.parquet`** tiene IDs y métricas por pitcher, así que es `.parquet` y no se sube al repo; se regenera con el script.
- **Escala de `proyeccion_plus`:** la referencia son las pitcher-temporadas con ≥ 200 pitches, sin ponderar, para que 100 sea el pitcher promedio con carga regular.
