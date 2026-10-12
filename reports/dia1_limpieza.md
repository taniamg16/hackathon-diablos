# Día 1 — Limpieza del dataset Stuff+ (Hackathon ISAC 2026, Diablos Rojos)

**Fecha:** 12 oct 2026  
**Script:** `src/clean_data.py`; se corre con `python src/clean_data.py` desde la carpeta del proyecto (~15 s).  
**Entrada:** `modelo/stuff_model_df.parquet`, el único formato que se abrió (el `.pkl` y el `.rds` no se tocaron).  
**Salidas:**

- `data/processed/stuff_clean.parquet`
- `data/processed/columns_final.csv`
- `reports/limpieza_log.json` (todos los conteos)
- `reports/perfil/` (tarea 1)
- `reports/evidencia/` (tareas 3 y 4)
- `reports/eda_muestra/` y `reports/eda_completo/` (tarea 5)

---

## 1. Tamaño antes y después

| | Filas | Columnas | Juegos | Pitchers | Bateadores |
|---|---:|---:|---:|---:|---:|
| Crudo | 635,002 | 84 | 2,127 | 1,134 | 864 |
| Limpio | **631,147** | 84 | 2,117 | 1,044 | 767 |

El limpio tiene 84 columnas: se quitaron 11 (9 `PitchTrajectory*`, `y0` y `Tilt`) y se agregaron 11 (`is_hbp`, `bb_type`, 6 `*_arm`, `in_zone_rb`, `valid_physics` y `valid_outcome`).

**Filas eliminadas por regla**, aplicadas en este orden:

| Regla | Eliminadas | Restantes |
|---|---:|---:|
| a. `PitchUID` duplicado | 0 | 635,002 |
| c. `altitude_category` no recuperable | 3,020 | 631,982 |
| e. `AutoPitchType` Other (61) / OneSeamFastBall (1) / Knuckleball (1) / Undefined (0) | 63 | 631,919 |
| d. `PitcherThrows` no recuperable | 541 | 631,378 |
| d. `BatterSide` no recuperable | 231 | 631,147 |
| **Total** | **3,855 (0.61%)** | |

**Banderas (no se borra nada):**

- `valid_physics = False`: **1,929 filas (0.31%)**.
- `valid_outcome = False` (`PitchCall == "Undefined"`): **729**.
- Solo 2 filas tienen ambas banderas en False; 2,656 tienen al menos una.

| Regla de `valid_physics` (conteos independientes, se traslapan) | Filas |
|---|---:|
| Falta alguna variable clave (total) | 1,553 |
|  – falta `Extension` | 772 |
|  – falta `InducedVertBreak` / `HorzBreak` (siempre juntas) | 701 |
|  – falta `SpinRate` | 80 |
|  – falta `RelSpeed` / `RelHeight` / `RelSide` | 0 |
| `RelSpeed` < 50 o > 105 mph | 30 |
| `SpinRate` < 300 o > 3,800 rpm | 0 |
| `Extension` < 3 o > 9 ft (en crudo va de −0.6 a 14.4) | 318 |
| `RelHeight` < 2 o > 8 ft | 39 |

**Otros resultados de la limpieza:**

- `EffectiveVelo` pasó de texto a número; los 635,002 valores convirtieron sin pérdida.
- Ningún juego tiene más de una `altitude_category` (`reports/evidencia/juegos_multi_altitud.csv` quedó vacío).
- No se pudo rellenar ninguna altitud: los 3,020 vacíos son **10 juegos completos sin categoría**.
- `PitcherThrows`: no se pudo rellenar ninguna de las 541 inválidas. 410 no tienen `pitcher_anon_id` y 131 son de 6 pitchers que nunca aparecen con mano válida.
- `BatterSide`: de 241 inválidas se rellenaron 10. Las demás no tienen `batter_anon_id`.
- Los 54 "Switch" ya habían salido en la regla del pitcher: todos coinciden con filas sin mano del pitcher.
- `is_hbp` suma 2,252 en el limpio (2,280 en crudo).
- `bb_type` tiene 108,767 valores no vacíos (GB 48,786 / LD 24,458 / FB 23,804 / PU 9,443 / Bunt 2,276).
- `in_zone_rb` marca **46.7%** de los pitches en zona; `in_strike_zone` marca 35.1%.

## 2. Perfil del dataset completo (tarea 1)

- 635,002 filas × 84 columnas: 65 float64, 17 texto y 2 int32. Ocupa 0.49 GB en memoria, así que no hizo falta bajar a float32.
- **Temporadas 2024–2026**: 243,254 / 256,144 / 135,604 pitches. 2026 parece **incompleta**: 448 juegos limpios contra ~835 en 2024 y 2025.
- 0 `PitchUID` duplicados y 0 vacíos.
- Faltantes (%) en el crudo:

  | Columna | % faltante |
  |---|---:|
  | `Distance` | 77.7 |
  | `ExitSpeed` / `Angle` / `Direction` | 71.2 |
  | `hit_type` | 71.0 |
  | `pitcher_anon_id` | 0.52 |
  | `altitude_category` | 0.48 |
  | `catcher_anon_id` | 0.37 |
  | `batter_anon_id` | 0.32 |
  | `PitcherThrows` | 0.18 |
  | `BatterSide` | 0.16 |
  | `Extension` | 0.12 |
  | `SpinAxis` / `Tilt` / `VertBreak` / `InducedVertBreak` / `HorzBreak` | 0.11 |
  | `SpinRate` | 0.01 |

  El resto de las columnas está completo. Detalle en `reports/perfil/columnas_crudo.csv`.
- Año × categoría (`reports/perfil/anio_x_*.csv`):

  | `altitude_category` | 2024 | 2025 | 2026 |
  |---|---:|---:|---:|
  | No Altitude | 115,701 | 116,496 | 61,678 |
  | Medium Altitude | 60,934 | 65,981 | 27,925 |
  | Extreme Altitude | 66,619 | 72,720 | 43,928 |
  | vacío | 0 | 947 | 2,073 |

- Conteos totales por variable categórica:
  - **`AutoPitchType`**: Four-Seam 217,618 · Slider 139,129 · Sinker 110,897 · Changeup 78,925 · Curveball 54,024 · Cutter 26,468 · Splitter 7,289 · Sweeper 588 · Other 61 · OneSeam / TwoSeam / Knuckle 1 c/u.
  - **`PitchCall`**: BallCalled 226,061 · InPlay 115,946 · FoulBallNotFieldable 104,081 · StrikeCalled 97,810 · StrikeSwinging 71,914 · BallinDirt 11,353 · FoulBall 2,799 · HitByPitch 2,280 · FoulBallFieldable 1,917 · Undefined 841.
  - **`play_result`**: BallCalled 210,743 · NeutralPlay 199,209 · Out 66,922 · StrikeSwinging 47,593 · Strikeout 30,648 · Single 28,579 · Walk 15,829 · BallinDirt 10,864 · Double 7,800 · HomeRun 4,616 · FieldersChoice 3,640 · HitByPitch 2,258 · Sacrifice 1,932 · FoulBallFieldable 1,917 · Error 1,747 · Triple 705.

## 3. Problemas confirmados y nuevos

### Confirmados en el dataset completo (los 9 de la muestra)

| # | Problema | Dataset completo |
|---|---|---|
| 1 | No hay columna de estadio | Confirmado. `altitude_category` tiene 0.48% vacíos, que son 10 juegos completos |
| 2 | `is_hit_by_pitch` siempre 0 | Confirmado: suma 0 contra 2,280 `HitByPitch` → se creó `is_hbp` |
| 3 | `in_strike_zone` estrecha | Confirmado: lado ±0.708 ft, alto 1.62–3.21 ft, 35.1% en zona → se creó `in_zone_rb` (46.7%) |
| 4 | `hit_type` en fouls | Confirmado y **peor** (ver nuevo #3) → se creó `bb_type` |
| 5 | `EffectiveVelo` como texto | Confirmado; convierte sin pérdidas |
| 6 | `PitchTrajectory*` mal etiquetadas | Confirmado: Xc0 ≈ 54.6 ft es distancia (y), Yc0 ≈ 5.77 ft es altura (z, igual a `z0`), Zc0 ≈ −0.91 ft es lateral (x). `y0` va de 50.0000 a 50.0003. Se eliminaron |
| 7 | Manos con Undefined / Switch / vacío | Confirmado (`PitcherThrows` 0.22%, `BatterSide` 0.20%) |
| 8 | Sin run value ni corredores | Confirmado (ver tarea 4a) |
| 9 | `AutoPitchType` raros | Confirmado: Sweeper 588 → Slider; TwoSeam 1 → Sinker; se eliminaron 63 |

### Nuevos

1. **Los 10 juegos sin altitud parecen ajenos a la LMB regular.** Son 3,020 pitches de 2025–2026, y la mayoría de sus pitchers no aparece en ningún otro juego: en `game_000901` y `game_001276`, 0 de 19 y 0 de 15. Por eso el limpio pierde 90 pitchers y 97 bateadores aunque solo pierde 0.6% de filas. Puede tratarse de exhibición, otra liga o un parque sin mapear. Vale preguntar a los organizadores.
2. **Faltan IDs de jugador.** `pitcher_anon_id` falta en 0.52% del crudo; en el limpio quedan 2,546 filas sin pitcher (0.40%), 1,475 sin bateador y 1,774 sin cátcher. Se conservaron porque sirven a nivel pitch, pero no entran en agregados por pitcher.
3. **`hit_type`, `ExitSpeed`, `Angle` y `Direction` se llenan en 74,639 pitches que no son InPlay**: fouls (72,818), BallCalled 463, StrikeSwinging 449, StrikeCalled 403, Undefined 231, HitByPitch 230 y BallinDirt 45. Además, **6,548 InPlay (5.6%) no tienen `hit_type`**. Al calcular EV o hard-hit hay que filtrar por `PitchCall == "InPlay"`.
4. **`is_swing = 1` en pitches sin swing**: BallCalled 463, StrikeCalled 403, Undefined 231, HitByPitch 230 y BallinDirt 45. Son exactamente las mismas filas con `hit_type` lleno fuera de juego, así que `is_swing` parece derivarse de la detección de contacto y no de `PitchCall`. Recomiendo recalcular swing a partir de `PitchCall` cuando se armen los targets.
5. 22 pitches `HitByPitch` tienen `play_result = "Walk"`.
6. **Convenciones de signo mezcladas.** En la recta de un derecho, `HorzBreak` vale +8.4 y `RelSide` +1.6, pero `pfxx` vale −5.0, `HorzApprAngle` −1.0 y `HorzRelAngle` −2.5. Las versiones `_arm` conservan esa diferencia: `pfxx_arm` es negativo hacia el lado del brazo.
7. `x0`, `vx0` y `ax0` también dependen de la mano y no se normalizaron. Son redundantes con `RelSide`, `HorzRelAngle` y `HB` (ver tarea 3), así que no se recomiendan.
8. Los Undefined y vacíos de mano se concentran en 16 juegos. Hay 6 pitchers que nunca tienen mano válida.
9. 80 bateadores aparecen de ambos lados (switch hitters reales, con ≥10% de sus pitches del lado minoritario).
10. `PitchCall` tiene tres variantes de foul (FoulBall, FoulBallFieldable y FoulBallNotFieldable). Las categorías BallIntentional, AutomaticBall y AutomaticStrike, y en `play_result` StrikeCalled e InPlay, existen como niveles pero con 0 casos.
11. El diccionario dice que `AutoPitchType` incluye "Other", pero no menciona Sweeper, OneSeam, TwoSeam ni Knuckleball.
12. Riesgo de confidencialidad: la carpeta está dentro de un repositorio git cuya raíz es `C:\Users\tania`. No hice ningún commit, pero conviene agregar un `.gitignore` con `modelo/`, `data/`, `*.parquet`, `*.pkl`, `*.rds` y `muestra_stuff.parquet` para no subir los datos por accidente.

## 4. Evidencia para preguntas a los organizadores (tarea 4)

### a. ¿Hay corredores en base?

**No.** Ninguna de las 84 columnas describe corredores ni estado de bases; se buscaron runner, on_1b/2b/3b, base_state y similares. El contexto disponible se reduce a `Inning`, `Top/Bottom`, `Outs`, `Balls`, `Strikes` y `count`. Por eso un run value con la matriz de 24 estados base-out no se puede construir directamente. Las alternativas son pesos lineales por evento combinados con run value por cuenta, o pedir la columna.

### b. Juegos únicos por altitud y estadios estimados

Fuente: `reports/evidencia/juegos_por_altitud.csv`.

| Temporada | No Alt. | Medium | Extreme | Total | Estadios (juegos/45): No / Med / Ext | Estadios (proporción × 20 equipos): No / Med / Ext |
|---|---:|---:|---:|---:|---|---|
| 2024 | 406 | 204 | 223 | 833 | 9.0 / 4.5 / 5.0 | 9.7 / 4.9 / 5.4 |
| 2025 | 386 | 213 | 237 | 836 | 8.6 / 4.7 / 5.3 | 9.2 / 5.1 / 5.7 |
| 2026 | 212 | 92 | 144 | 448 | 4.7 / 2.0 / 3.2 (temporada incompleta) | 9.5 / 4.1 / 6.4 |

**Lectura:**

- **Extreme Altitude agrupa ~5 estadios, no solo el Harp Helú.** Medium agrupa ~5 y No Altitude ~9–10, lo que suma los 20 equipos.
- Con estos datos **no se puede aislar el efecto del Harp Helú** de los demás parques de gran altitud.
- La cobertura en 2024–25 es de ~93% de los ~900 juegos esperados.
- En 2026 la proporción de juegos en Extreme sube (6.4 equivalentes). Puede deberse al calendario parcial o a algún cambio de sede.

**Preguntas para los organizadores:**

1. ¿Qué estadios hay en cada categoría y con qué umbrales de altitud?
2. ¿Pueden darnos un ID de estadio, aunque sea anónimo?
3. ¿Qué son los 10 juegos sin categoría?
4. ¿2026 está completo?
5. ¿Existe información de corredores en base?

### c. Recta (Four-Seam) por altitud y temporada

Solo filas con `valid_physics`. Fuente: `reports/evidencia/recta_por_altitud_anio.csv`.

| Altitud | Año | n | Velo | Spin | IVB | HB_arm |
|---|---|---:|---:|---:|---:|---:|
| No | 2024 | 40,402 | 91.33 | 2314 | 17.15 | 9.26 |
| No | 2025 | 39,517 | 91.62 | 2317 | 17.13 | 9.51 |
| No | 2026 | 19,223 | 92.08 | 2340 | 16.94 | 9.42 |
| Medium | 2024 | 21,546 | 91.62 | 2331 | 14.15 | 7.61 |
| Medium | 2025 | 24,106 | 92.01 | 2342 | 14.21 | 7.39 |
| Medium | 2026 | 9,441 | 91.85 | 2336 | 14.38 | 7.62 |
| Extreme | 2024 | 22,627 | 91.91 | 2339 | 13.33 | 7.28 |
| Extreme | 2025 | 25,068 | 92.04 | 2304 | 13.00 | 7.15 |
| Extreme | 2026 | 13,916 | 92.00 | 2321 | 12.75 | 6.97 |

Como control, comparé al mismo pitcher en la misma categoría de un año al siguiente (≥30 rectas en ambos años). El resultado está en `recta_mismo_pitcher_anio_vs_anio.csv`; todos los cambios son pequeños:

- velocidad ≤ 0.38 mph;
- spin ≤ 14 rpm;
- IVB ≤ 0.32 in;
- HB ≤ 0.16 in.

**No hay saltos que indiquen recalibración del Trackman.** La brecha de IVB por altitud (≈ −3 in en Medium y −4 in en Extreme) es estable las tres temporadas. Hay una deriva leve de IVB en Extreme: −0.24 ± 0.12 in en 2024→25 y −0.18 ± 0.15 in en 2025→26. Conviene vigilarla, pero no tiene escala de recalibración.

## 5. EDA: muestra vs. dataset completo (tarea 5)

`eda_stuff.py` **no se modificó**: funciona tal cual con las columnas limpias. Las categóricas convierten bien a texto, las manos ya vienen limpias y los `*_arm` que recalcula son idénticos a los del limpio. Ajustes de ejecución, sin tocar código:

- Se corrió desde `reports/eda_completo/` y `reports/eda_muestra/` para que `eda_resultados.json` no quede en la raíz.
- Se usó `PYTHONUTF8=1`, porque la consola de Windows (cp1252) truena con el carácter "−" al redirigir la salida.
- Se volvió a correr sobre la muestra con el mismo entorno, y reproduce exactamente los números originales.

| Métrica | Muestra (100k): mar → extrema | Completo limpio (631k): mar → extrema | ¿Se sostiene? |
|---|---|---|---|
| IVB recta, mismo pitcher, extrema − mar | −3.77 in (278 pares) | **−3.69 in [−3.78, −3.59]** (623 pares) | Sí, casi idéntico |
| (Medium − mar) | −2.72 in | −2.68 in | Sí |
| HR / fly ball | 10.7% → 16.5% | **12.4% → 16.3%** (χ² p = 2e-13) | Sí, pero la brecha baja de +5.8 a +3.9 pts |
| Whiff / swing | 25.2% → 22.8% | **24.8% → 23.1%** | Sí, brecha menor (−1.7 vs −2.4 pts) |
| Carreras / 100 pitches | 2.97 → 4.74 | **3.09 → 4.50** | Sí, brecha menor (+1.4 vs +1.8) |
| GB% en juego | 40.8% → 43.6% | 40.5% → 44.8% | Sí (menos IVB lleva a más rodados) |
| Distancia del fly ball | 291 → 323 ft | 292 → 323 ft | Sí |

**Conclusión:**

- **El efecto físico de la altitud se sostiene completo.** La recta pierde ~3.7 in de IVB y ~2.7 in de HB con el mismo pitcher. Las rompientes pierden menos (slider −0.65 in de IVB).
- Los efectos en resultados van en la misma dirección, pero son **más moderados** que en la muestra, cuyo HR/FB a nivel del mar salió bajo por azar.
- Las diferencias de resultados mezclan altitud con dimensiones de parque y rosters, porque Extreme incluye ~5 estadios.
- La redundancia del EDA (Four-Seam, |ρ| ≥ 0.85) da los mismos 7 pares que en la muestra.
- Ojo: el `chase` del EDA usa la zona estrecha original, así que sobreestima el chase. Para targets conviene usar `in_zone_rb`.

## 6. Columnas recomendadas

El detalle completo, con tipo, descripción, rol y grupo de redundancia, está en `data/processed/columns_final.csv`. Los pares redundantes en Four-Seam están en `reports/evidencia/pares_redundantes.csv`.

**Grupos redundantes** (|Spearman| ≥ 0.85, Four-Seam con física válida; la primera es la que se conserva):

| Grupo | Conservar | Descartar |
|---|---|---|
| G1 velocidad | `RelSpeed` | `EffectiveVelo` (ρ = −1.00 con `ZoneTime`), `ZoneSpeed`, `ZoneTime`, `vy0` |
| G2 desaceleración | `SpeedDrop` | `ay0` |
| G3 vertical | `InducedVertBreak` (+ `VertBreak` opcional: no pasa el umbral directo con IVB) | `pfxz` (ρ = 0.985), `az0` |
| G4 horizontal | `HB_arm` | `pfxx_arm` (ρ = −0.986), `ax0` |
| G5 altura | `RelHeight` | `z0` |
| G6 lado | `RelSide_arm` | `x0` |
| G7 ángulo vertical de salida | `VertRelAngle` | `vz0` |
| G8 ángulo horizontal | `HorzApprAngle_arm` y `HorzRelAngle_arm` (entre sí no pasan el umbral; se unen solo vía `vx0`) | `vx0` |

**Stuff+:**

- Numéricas: `RelSpeed`, `SpinRate`, `SpinAxis_arm`, `InducedVertBreak`, `HB_arm`, `RelHeight`, `RelSide_arm`, `Extension`, `VertApprAngle`, `HorzApprAngle_arm`, `VertRelAngle`, `HorzRelAngle_arm`, `SpeedDrop`.
- Categóricas: `AutoPitchType`, `PitcherThrows`, `BatterSide`.
- Opcional: `VertBreak`.
- Ajuste: `altitude_category`, como variable de ajuste y no de calidad.
- Filtro: `valid_physics == True`.
- Nota: `VertApprAngle` depende en parte de la altura en el plato. Vale considerar una versión ajustada por `PlateLocHeight` para no meter ubicación en Stuff+.
- Nunca entran: los `*_anon_id`, `PlateLoc*`, `in_*zone*`, resultados ni las columnas originales con signo por mano (`HorzBreak`, `RelSide`, `SpinAxis`, `pfxx`, `HorzApprAngle`, `HorzRelAngle`).

**Location+:** `PlateLocSide`, `PlateLocHeight` (+ `in_zone_rb` opcional), con `count`/`Balls`/`Strikes`, `AutoPitchType`, `PitcherThrows` y `BatterSide`.

**Targets** (filtrar `valid_outcome == True`):

- swing (recalcular desde `PitchCall`), `is_whiff`, `is_called_strike`, CSW;
- `bb_type`, y `ExitSpeed` / `Angle` solo cuando `PitchCall == "InPlay"`;
- `is_hbp`, `play_result`, `KorBB`, `RunsScored`, `OutsOnPlay`.
- Un run value por pitch habría que construirlo (no viene en los datos).
- No usar `is_hit_by_pitch` (siempre 0) ni `hit_type` (lleno fuera de juego).

**Agrupación y validación:** `game_anon_id` y `pitcher_anon_id` (splits por juego o pitcher), y `year`.

## 7. Decisiones que tomé por mi cuenta

- **Rutas:** los datos están en `modelo/` y `eda_stuff.py` en la raíz, así que `src/`, `data/processed/` y `reports/` se crearon en la raíz para que ambos comandos corran desde ahí.
- **Entorno:** el entorno virtual `.venv/` (pandas 3.0.6, pyarrow 26, numpy 2.5, scipy 1.18, Python 3.14) se creó en la raíz porque scipy no estaba instalado.
- **Orden de reglas:** los tipos de pitch se filtran antes de imputar las manos, para no imputar con pitches que se van a eliminar. Eso solo mueve conteos marginales entre reglas.
- **Empates de mano:** un empate en la mano más frecuente se resuelve como "Right", la mayoritaria en la liga. No ocurrió en la práctica.
- **Switch hitters:** si un bateador con "Switch" o vacío batea de ambos lados (≥10% del lado minoritario), se le asigna el lado contrario a la mano del pitcher, que es como batea un ambidiestro. Al final afectó 0 filas.
- **Mano desde la física:** no inferí la mano a partir del signo de `RelSide` o `HB`, aunque sería confiable. Seguí la regla de eliminar; son 541 filas (0.09%).
- **Filas sin ID de jugador:** se conservaron si su mano y su altitud son válidas (2,546 sin `pitcher_anon_id`).
- **`is_hit_by_pitch` y `hit_type`:** se conservan porque no estaban en la lista de eliminación, pero `columns_final.csv` los marca como "no usar".
- **Spearman:** se calculó en Four-Seam con `valid_physics == True`, invirtiendo el signo de `x0`/`vx0`/`ax0` para zurdos solo dentro del cálculo, para que la comparación con `RelSide_arm`/`HB_arm` fuera justa.
- **Grupos de redundancia:** se forman por cadena (componentes conexas). Se conserva la variable más interpretable y cualquier otra del grupo que no tenga |ρ| ≥ 0.85 directo con una ya conservada.
- **Precisión:** se mantuvo float64 porque la memoria no fue problema (0.5 GB). Las categóricas se guardan como `category`.
- **Física inválida:** los conteos de `valid_physics` por regla son independientes y se traslapan; el total sin duplicar es 1,929.
