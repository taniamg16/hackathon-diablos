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

**RV ajustado por entorno:** run value − promedio de la liga en su temporada y categoría de altitud. Las 9 medias están en `projection_coefs.json`.

> **Versión 2 (después de tu revisión):**
> - (1) La proyección usa el **RV ajustado por entorno** como entrada y como objetivo, no el crudo.
> - (2) Los **pesos efectivos están restringidos a ≥ 0**.
> - El cambio (1) altera la comparación de la sección 3 con muestras grandes; ver la sección 3.

## 1. Prueba con más potencia: mitades por juego (evidencia principal de estabilidad)

**Diseño:**
- Pitcher-temporadas con ≥ 200 pitches y ≥ 4 juegos: **1,028**, contra 335 pares en la prueba de año siguiente.
- En cada repetición, los juegos completos de cada pitcher-temporada se reparten al azar entre la mitad A y la mitad B, con la mitad de los juegos en cada una.
- La métrica de la mitad A predice el RV de la mitad B. Se promedian 50 repeticiones.
- **"Ajustado"** = residuo del RV de B tras una regresión sobre su % de pitches en altitud extrema, como pediste para esta prueba.

| Métrica (mitad A) | r con el RV de B | IC 95% | r con el RV de B ajustado | IC 95% |
|---|---:|---|---:|---|
| Stuff+ neutral | **0.157** | [0.104, 0.206] | **0.164** | [0.112, 0.214] |
| Stuff+ type_adj | 0.152 | [0.097, 0.204] | 0.159 | [0.105, 0.212] |
| **Pitching+ neutral** | **0.258** | [0.216, 0.302] | **0.254** | [0.212, 0.297] |
| RV observado | 0.173 | [0.132, 0.216] | 0.160 | [0.119, 0.201] |
| RV ajustado por entorno | 0.124 | [0.083, 0.166] | 0.124 | [0.083, 0.166] |

**Lectura:**
- **Con más potencia, Stuff+ neutral predice el RV de la otra mitad al nivel del RV observado** (0.157 contra 0.173), y **lo supera ligeramente al ajustar por entorno** (0.164 contra 0.160).
- El 0.084 del año siguiente (Día 5) se explica sobre todo por la poca potencia de esa prueba: 335 pares e IC el doble de anchos.
- **Parte del poder del RV observado era el estadio.** Al ajustar el RV de B por entorno baja de 0.173 a 0.160. Si además el RV de la mitad A se ajusta pitch por pitch (temporada × categoría), baja a 0.124. Las mitades A y B de un mismo pitcher-temporada comparten el estadio de casa, y el RV crudo aprovecha esa coincidencia. Stuff+ neutral, por diseño, no.
- **Pitching+ neutral es el mejor** (0.26) y gana con claridad: sus IC no se traslapan con los del RV.

## 2. Agregación por tipo de pitch: `stuff_plus_type_adj`

**Definición:** `stuff_plus_neutral − promedio de la liga de su tipo de pitch + 100`. El promedio se calcula en el train de temporada (2024–25). El promedio por pitcher es la media por pitch, que ya pondera por uso.

| Prueba | Stuff+ neutral | Stuff+ type_adj |
|---|---:|---:|
| Mitades por juego, crudo | 0.157 [0.104, 0.206] | 0.152 [0.097, 0.204] |
| Mitades por juego, ajustado | 0.164 [0.112, 0.214] | 0.159 [0.105, 0.212] |
| Año siguiente (335 pares) | 0.084 [−0.034, 0.195] | 0.082 [−0.039, 0.199] |

**No mejora.** Es igual o ligeramente peor en las tres pruebas. Quitar el efecto de la mezcla de pitches también quita información útil: lanzar más sliders, que es el pitch con mejor Stuff+ (102.9 de media en la liga), sí ayuda a prevenir carreras. Queda como columna descriptiva (`stuff_type_adj`), pero **no se usa para rankings ni para proyección**.

## 3. Proyección combinada (versión 2: RV ajustado y pesos ≥ 0)

**Modelo:**
- Objetivo: el RV ajustado de B.
- Términos: z(−Stuff+ neutral), z(−Pitching+ neutral) y z(RV ajustado de A), cada uno con su interacción con log(n de A), más log(n).
- **Restricción:** el peso efectivo de cada métrica, a + c·log(n), es ≥ 0 en todo el rango observado de n (50 a 1,946). Como el peso es lineal en log(n), basta con que sea ≥ 0 en los dos extremos. Se reparametriza por el peso en cada extremo y se ajusta con mínimos cuadrados acotados (`scipy.optimize.lsq_linear`).
- `project()` acota n a ese rango, así que nunca extrapola pesos negativos.

**Datos para ajustar y evaluar:**
- *Dentro de la temporada:* pitcher-temporadas con ≥ 400 pitches. Se toman N = 50, 100, 200 o 300 pitches al azar (10 muestras por N) y el objetivo es el RV ajustado del resto de la temporada.
- *Temporada completa:* las métricas de toda la temporada t predicen el RV ajustado de t+1. Son 335 pares.

**Validación:**
- *Pitcher:* GroupKFold de 5 particiones, con los folds del Día 2.
- *Temporada:* se ajusta con 2024–25 y se evalúa con 2026.

### Correlación fuera de muestra con el RV ajustado objetivo

**Validación por pitcher** (622 pitcher-temporadas en N ≤ 300; 335 pares en temporada completa):

| N | **Combinada** [IC 95%] | Combinada sin restricción | Stuff+ neutral | Pitching+ neutral [IC 95%] | RV ajustado | Combinada − mejor sola |
|---|---|---:|---:|---|---:|---:|
| 50 | **0.298** [0.226, 0.363] | 0.301 | 0.268 | 0.259 [0.210, 0.310] | 0.107 | **+0.030** |
| 100 | **0.309** [0.241, 0.371] | 0.309 | 0.262 | 0.295 [0.238, 0.352] | 0.104 | **+0.014** |
| 200 | 0.307 [0.242, 0.366] | 0.305 | 0.239 | **0.310** [0.252, 0.363] | 0.125 | −0.003 |
| 300 | 0.262 [0.208, 0.317] | 0.260 | 0.207 | **0.267** [0.218, 0.319] | 0.118 | −0.005 |
| Temporada completa → t+1 | 0.235 [0.110, 0.339] | 0.233 | 0.103 | **0.255** [0.130, 0.358] | 0.230 | −0.020 |

**Validación por temporada** (99 pitcher-temporadas de 2026; 154 pares 2025→26):

| N | **Combinada** | Combinada sin restricción | Stuff+ neutral | Pitching+ neutral | RV ajustado | Combinada − mejor sola |
|---|---:|---:|---:|---:|---:|---:|
| 50 | **0.321** | 0.322 | 0.282 | 0.243 | 0.139 | +0.039 |
| 100 | **0.330** | 0.330 | 0.279 | 0.276 | 0.136 | +0.051 |
| 200 | **0.316** | 0.314 | 0.256 | 0.283 | 0.157 | +0.033 |
| 300 | **0.266** | 0.264 | 0.211 | 0.248 | 0.139 | +0.018 |
| Temporada completa → t+1 | 0.330 | 0.330 | 0.218 | **0.340** | 0.244 | −0.010 |

**Lectura:**
1. **La restricción de pesos ≥ 0 casi no cambia nada,** como esperabas: entre −0.003 y +0.002 de correlación en todos los N y en ambas validaciones.
2. **Con el RV ajustado, la combinada ya no gana con muestras grandes.**
   - Gana con claridad con **N ≤ 100** (+0.01 a +0.05).
   - Con **N ≥ 200** empata con Pitching+ neutral solo: −0.005 a +0.03 según la validación, siempre dentro del IC.
   - Con la **temporada completa** queda 0.01–0.02 debajo de Pitching+ solo, también dentro del IC.
3. **La pérdida en temporada completa no viene de la restricción:** sin restricción da lo mismo (0.233). Viene de que un solo modelo lineal sirve para dos objetivos distintos ("resto de la temporada", 24,880 filas, y "año siguiente", 335 filas), y se ajusta sobre todo al primero.
4. **El criterio "gana en todos los N" ya no se cumple** (`gana_validacion: false` en `projection_coefs.json`). Aun así, `proyeccion_plus` se sigue calculando, porque el plan del Día 7 la usa. **Decisión pendiente:** ver la sección 4.

### Pesos efectivos (modelo final con todos los datos, pesos ≥ 0)

El peso es el cambio en el RV ajustado proyectado por 1 DE de la métrica, en milésimas de carrera por pitch; el % es la participación.

| N | Stuff+ neutral | Pitching+ neutral | RV ajustado | Stuff+ % | Pitching+ % | RV % |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | **1.7** | 1.2 | 0.2 | **55%** | 39% | 6% |
| 100 | 1.4 | 2.0 | 0.3 | 38% | 54% | 8% |
| 200 | 1.1 | 2.8 | 0.5 | 25% | 64% | 11% |
| 300 | 0.9 | 3.3 | 0.5 | 19% | 70% | 11% |
| 500 | 0.6 | 3.8 | 0.6 | 12% | 76% | 12% |
| 1000 | 0.3 | 4.6 | 0.7 | 5% | 82% | 12% |
| 1946 (máximo observado) | 0.0 | 5.4 | 0.8 | 0% | 87% | 13% |

Sin restricción, el peso de Stuff+ solo se vuelve negativo (−0.2) a partir de ~1,500 pitches; los demás pesos son prácticamente iguales.

![Pesos efectivos](dia5b/pesos_efectivos.png)

**Lectura:**
- **Con < 100 pitches, Stuff+ pesa más de la mitad** de la proyección (55% con 50 pitches).
- Desde ~100 pitches manda **Pitching+**, y con una temporada completa es casi todo (87%).
- El RV ajustado pesa poco en todo el rango (6–13%): una vez quitado el entorno, el resultado observado aporta poca información que no esté ya en Pitching+.

**Implementación:**
- `stuff_model.project(stuff, pitching, rv_adj, n)` devuelve `(proyeccion_rv, proyeccion_plus)`. Espera el **RV ajustado por entorno**, cuyas medias están en `projection_coefs.json`.
- **`proyeccion_plus`** = 100 − 10 × (proyección − media) / DE, con la media y DE de las pitcher-temporadas con ≥ 200 pitches (1,039; rango 75–137).
- Se verificó que `project()` reproduce exactamente la columna (diferencia máxima ~1e-14).
- **Ejemplo:** un pitcher con Stuff+ 115, Pitching+ 100 y RV ajustado 0 proyecta **114.2 con 50 pitches, 111.3 con 100, 106.7 con 300 y 101.7 con 1,000.**
- Las 198 pitcher-temporadas con < 50 pitches se proyectan con los pesos de n = 50, por el acotado; conviene no ranquearlas.

**Top 5 de `proyeccion_plus` en 2026** (≥ 200 pitches; la temporada está incompleta):

| Pitcher | n | Stuff+ neutral | Pitching+ neutral | RV ajustado por pitch | proyeccion_plus |
|---|---:|---:|---:|---:|---:|
| pitcher_00465 | 357 | 112.7 | 104.8 | −0.023 | 136.5 |
| pitcher_00469 | 283 | 105.1 | 104.4 | −0.031 | 129.8 |
| pitcher_00626 | 354 | 109.8 | 103.6 | −0.001 | 126.0 |
| pitcher_00456 | 220 | 107.3 | 103.9 | −0.010 | 125.0 |
| pitcher_00743 | 347 | 113.6 | 102.8 | −0.018 | 123.8 |

## 4. Conclusiones y decisión pendiente

1. **La estabilidad de Stuff+ neutral está demostrada con la prueba principal** (mitades de juegos, 1,028 pitcher-temporadas). Predice al nivel del RV observado, y por encima una vez quitado el efecto del estadio.
2. **`stuff_plus_type_adj` no aporta** y no se usa.
3. **La proyección combinada aporta en muestras chicas (< 200 pitches);** con muestras grandes es equivalente a Pitching+ neutral, dentro del IC. **Decisión para ti antes del Día 7.** Opciones:
   - (a) usar `proyeccion_plus` para todos, como está, sabiendo que con temporada completa queda 0.01–0.02 debajo de Pitching+ solo, dentro del IC;
   - (b) usar `proyeccion_plus` para pitcher-temporadas con < 200 pitches y Pitching+ neutral con ≥ 200;
   - (c) mejorar la proyección dándole pesos propios al caso "temporada completa → año siguiente". Es un cambio pequeño en el script y probablemente cierra la diferencia.

## 5. Decisiones que tomé por mi cuenta

- **Mitades por juego:** en cada pitcher-temporada, la mitad (redondeada hacia abajo) de sus juegos va a A y el resto a B. Se excluyen las pitcher-temporadas con < 4 juegos (11).
- **Dos ajustes por entorno:** en la prueba de la sección 1 se usa el residuo sobre el % de pitches en altitud extrema, como pediste. En la proyección se usa el ajuste pitch por pitch (temporada × categoría), que funciona para cualquier submuestra de N pitches y se puede reproducir en la API con `medias_entorno`.
- **El objetivo de la proyección también está ajustado por entorno,** para que la proyección sea "neutral" de punta a punta.
- **Las medias de entorno se calculan con todas las temporadas.** Son constantes del ambiente, no información del pitcher; usarlas también en la validación de temporada filtra solo el nivel de cada categoría en 2026.
- **"Temporada completa" = temporada t → RV ajustado de t+1,** porque dentro de una temporada completa no queda resto que predecir.
- **10 muestras de N pitches por pitcher-temporada,** con semillas fijas (sin `hash()`, que cambia en cada ejecución).
- **Pesos ≥ 0** reparametrizando el peso por su valor en los extremos del rango de n y resolviendo con `lsq_linear`. Los parámetros acotados se recortan a 0 para quitar la tolerancia numérica (~1e-5). La gráfica y `project()` se limitan al rango observado de n.
- **`proyeccion_plus` se calcula siempre,** aunque el criterio "gana" no se cumpla, para no bloquear el Día 7. La bandera `gana_validacion` queda en el JSON.
- **`projection_coefs.json` va en `data/processed/`:** son coeficientes y medias agregadas, sin datos de pitchers.
- **`pitcher_season_metrics.parquet`** tiene IDs y métricas por pitcher, así que no se sube al repo; se regenera con el script.
