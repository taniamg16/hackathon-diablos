# Verificación del pipeline `stuff-plus`

**Fecha:** 20 oct 2026.

**Qué versión se revisó:** la de `CAMBIOS.md` (pesos de la LMB y escala por parque), que incluye todo el código original. Cada hallazgo indica si también aplica a la versión original.

**Cómo se revisó:** cada chequeo se corrió sobre los datos y los modelos ya generados. No se tocó nada del pipeline.

## Veredicto

**El pipeline es correcto y se puede seguir con él.** No hay fugas de información ni errores que cambien las conclusiones. Hay tres correcciones menores, que conviene hacer antes de regenerar los resultados finales, y dos pendientes de presentación que ya se conocían.

## Lo que está bien (verificado)

| Paso | Chequeo | Resultado |
|---|---|---|
| Limpieza | Qué quita `quitar_outliers` | Quita 1,903 pitches (0.3%) por valores imposibles o faltantes. Solo 262 se quitan únicamente por ubicación (pitches que botan antes del plato). Razonable. |
| Turnos al bat | Reconstrucción de `pa_id` | 164,336 PAs. El 98.8% tiene exactamente un evento final, y en el 100% de esos el evento es el último pitch. El 98.7% empieza en 0-0. Las filas están en orden cronológico (verificado en el crudo). |
| Run value | Construcción | E[rv \| conteo] ≈ 0 en los 12 conteos (máximo 0.0014). Los fouls con 2 strikes valen exactamente 0. Bolas y strikes tienen el signo correcto. |
| Modelo de contacto | Sesgo | El xLW promedio de las bolas en juego es igual al valor real: 0.0416 contra 0.0416 en total, y también en cada bucket de altitud (0.018/0.059/0.062 contra 0.018/0.060/0.062). |
| Fugas | Variables de cada capa | Ninguna capa ve el resultado, IDs ni el año. Stuff+ no ve ubicación, conteo, bateador ni pitch type. Los modelos guardados usan exactamente las variables de `config.py`. Ninguna variable correlaciona sospechosamente con el target (máximo \|r\| = 0.04). |
| Validación | Particiones | GroupKFold por pitcher, con early stopping en pitchers apartados del train (el test nunca se usa). Temporada: 2024–25 → 2026. Parque: entrena sin `alt` en dos buckets y prueba en el tercero. Correcto. |
| Escala | Contra la especificación del reto | Por pitch: media 100, SD 10. **El 120 cae en el percentil 96.6** (el reto pide "percentil ~97"). La SD de las predicciones dentro de muestra (0.00848) es casi igual a la fuera de muestra (0.00834), así que la escala no está inflada por sobreajuste. |
| Sentido | ¿Stuff+ ordena resultados reales? (predicciones fuera de muestra, por deciles) | Es monótono. Del peor al mejor decil: RV real **+1.23 → −1.39** carreras/100, whiff por swing **15% → 36%**, contacto duro **27% → 18%**. |
| Altitud | Simulación `mover_a_altitud` | Proyectar un pitch a su propio parque no cambia nada (diferencia 0.0). La ida y vuelta CDMX → mar coincide con la proyección directa. Los factores coinciden con los de `src/` (Día 3) dentro de su IC al 95%: recta IVB 0.777 contra 0.778 [0.773, 0.783]. `src/` además verificó que el ajuste proporcional gana al desplazamiento constante. |
| Dashboard | ¿Da lo mismo que el pipeline? | La recta mediana sale 94.0 contra 94.5 a nivel del mar y 105.1 contra 105.2 en Harp Helú (diferencia de redondeo de los sliders). Abre sin errores. |

## Correcciones recomendadas antes de los resultados finales

Las tres también aplican a la versión original. Se corrigen juntas con una sola corrida (~35 min).

1. **`is_swing` del dataset marca 1,113 swings que no lo son**: 456 BallCalled, 386 StrikeCalled, 226 HitByPitch y 45 BallinDirt. Ya lo había detectado el reporte del Día 2 de `src/`.
   - **Afecta**: los modelos de whiff (condicionado a swing), strike cantado (condicionado a no swing) y chase. Son las probabilidades que muestra el dashboard. **No afecta al Stuff+ principal.**
   - **Arreglo** en `02_features.py`: calcular `swing` desde `PitchCall` (StrikeSwinging, Foul*, InPlay) y `chase` = swing & fuera de zona.
2. **Rolling (`groundball`) cuenta como "no rolling" 6,492 bolas en juego sin `hit_type`.** La tasa baja de 44.8% a 42.3%.
   - **Arreglo** en `03_modelos.py`: condicionar el target a `bip == 1 & hit_type no nulo`. Opcionalmente, excluir los toques (2,272).
3. **La recta de referencia mezcla parques.** `arsenal_por_pitcher` promedia la recta de toda la temporada, y el 84% de los pitcher-temporadas lanzó en 2 o más buckets de altitud. Por eso `ivb_diff_fb` y `hb_diff_fb` comparan un pitch medido en CDMX contra una recta medida en parte a nivel del mar. Además, `mover_a_altitud` escala `fb_ivb` como si se hubiera medido en el parque del pitch.
   - **Arreglo**: calcular la referencia por pitcher-temporada-bucket, con 15+ rectas, y usar la de la temporada si no alcanza. Es lo que hace `src/build_features.py`.

## Pendientes ya conocidos (de presentación, no de cálculo)

4. **Perfil ideal**: casi todos los óptimos caen en el borde de la búsqueda. La velocidad de los 7 tipos queda en el p95, y el cambio "ideal" salta de 80.6 a 88.4 mph según los pesos. Hay que presentarlo como direcciones y restringirlo a formas reales.
5. **El README de `stuff-plus` tiene cifras viejas**: −14 puntos, pesos de MLB y "Extreme = CDMX y Puebla" (el Día 1 estima ~5 estadios).

## Notas para el documento técnico (no son errores)

- **La escala es por pitch, como en FanGraphs.** Al promediar por pitcher se comprime: SD 4.5 por pitcher-temporada (p3–p97: 93–109) y 7.4 por pitcher × tipo. Un "120+ elite" es raro a nivel pitcher. Hay que explicarlo, o reportar percentiles a nivel pitcher (`stuff_plus_pitchers.csv` ya los trae).
- **Rolling y Stuff+**: el rolling baja ligeramente con Stuff+ (46.8% → 42.4% del peor al mejor decil). El modelo premia más el swing and miss que el contacto en el suelo, lo cual es coherente con la conclusión sobre H3.
- **Las 7,703 bolas en juego sin velocidad de salida o ángulo** usan el resultado real en vez del esperado (7% de las bolas en juego). Es aceptable; conviene mencionarlo.
- **El target se construye con todos los datos**: la RE por conteo, el modelo de contacto y los factores de altitud se estimaron antes de partir en train y test. Es la práctica estándar y el efecto es mínimo. Conviene mencionarlo en "alcance y fronteras".
