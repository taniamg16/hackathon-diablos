# Resumen de resultados

Pitches: 625,087. Pitcher-temporadas con 100+ pitches: 1277.

Todos los scores de pitchers reales son fuera de muestra: cada pitcher se califica con el modelo del fold de validacion que no lo vio (03_modelos.py). El modelo final solo se usa para simular pitches nuevos.

## Stuff+ promedio observado por parque

| alt                         |   stuff_plus |   location_plus |   pitching_plus |
|:----------------------------|-------------:|----------------:|----------------:|
| Nivel del mar               |          100 |             100 |             100 |
| Altitud media               |          100 |             100 |             100 |
| Harp Helú (altitud extrema) |          100 |             100 |             100 |

Escala: 100 = promedio de la liga en ese parque y esa temporada. Por construccion, el promedio observado por parque es ~100; el efecto de la altitud se reporta en carreras por 100 pitches.

## Mismo pitch, nivel del mar vs Harp Helu (por tipo)

Efecto promedio de la liga: +1.167 carreras del bateador por 100 pitches. `rv100_*` positivo = el pitch empeora en CDMX; `rv100_vs_liga` y `delta_rel_puntos` dicen si pierde mas (rv100 > 0, puntos < 0) o menos que el pitch promedio.

| AutoPitchType   |   pitches |   stuff_plus_mar |   stuff_plus_hh |   delta_rel_puntos |   rv100_entorno |   rv100_forma |   rv100_total |   rv100_vs_liga |   whiff_mar |   whiff_hh |   gb_mar |   gb_hh |   hard_mar |   hard_hh |
|:----------------|----------:|-----------------:|----------------:|-------------------:|----------------:|--------------:|--------------:|----------------:|------------:|-----------:|---------:|--------:|-----------:|----------:|
| Four-Seam       |    214650 |            98.85 |           97.13 |              -1.72 |            0.83 |          0.45 |          1.29 |            0.12 |        0.21 |       0.17 |     0.35 |    0.43 |       0.24 |      0.28 |
| Sinker          |    109065 |            96.07 |           94.89 |              -1.18 |            0.96 |          0.3  |          1.26 |            0.09 |        0.16 |       0.14 |     0.5  |    0.56 |       0.25 |      0.29 |
| Cutter          |     26029 |            96.75 |          102.12 |               5.37 |            0.72 |          0.1  |          0.82 |           -0.35 |        0.22 |       0.21 |     0.43 |    0.47 |       0.22 |      0.24 |
| Slider          |    137726 |           105.27 |          107.98 |               2.7  |            0.74 |          0.23 |          0.97 |           -0.2  |        0.33 |       0.31 |     0.44 |    0.45 |       0.2  |      0.23 |
| Curveball       |     53068 |           101.85 |          102.76 |               0.91 |            0.9  |          0.2  |          1.1  |           -0.07 |        0.34 |       0.31 |     0.49 |    0.46 |       0.19 |      0.22 |
| Changeup        |     77363 |            99.21 |           98.17 |              -1.03 |            0.96 |          0.27 |          1.24 |            0.07 |        0.3  |       0.27 |     0.48 |    0.5  |       0.2  |      0.24 |
| Splitter        |      7186 |            99.53 |          101.82 |               2.28 |            0.86 |          0.15 |          1.02 |           -0.15 |        0.32 |       0.3  |     0.51 |    0.52 |       0.21 |      0.23 |

## Arsenales proyectados en Harp Helu

| arsenal   |   pitchers |   pitches |   stuff_plus_hh |   stuff_plus_mar |   pitching_plus |   whiff_hh |   groundball_hh |   hard_hit_hh |   rv100_altitud |   delta_hh_vs_mar |   stuff_plus_obs_extrema |
|:----------|-----------:|----------:|----------------:|-----------------:|----------------:|-----------:|----------------:|--------------:|----------------:|------------------:|-------------------------:|
| SL-SI-FF  |         21 |     11689 |          104.64 |           102.65 |          100.83 |       0.25 |            0.49 |          0.26 |            1.02 |              2    |                   103.46 |
| SI-SL     |         34 |     15312 |          103.98 |           102.86 |          100.55 |       0.22 |            0.54 |          0.27 |            1.08 |              1.12 |                   102.48 |
| SL-FF     |         15 |      6346 |          103.78 |           101.92 |          100.25 |       0.25 |            0.46 |          0.25 |            1.03 |              1.86 |                   103.4  |
| SL-FF-SI  |         24 |     10282 |          103.4  |           101.01 |           99.92 |       0.23 |            0.5  |          0.26 |            1    |              2.38 |                   102.78 |
| FF-SL     |        119 |     52104 |          103.18 |           102.98 |          100.16 |       0.24 |            0.45 |          0.26 |            1.14 |              0.2  |                   102.63 |
| FF-CT-SL  |         14 |      5927 |          102.65 |           100.84 |          100.88 |       0.23 |            0.47 |          0.25 |            1.04 |              1.81 |                   104.07 |
| FF-CU     |         27 |     11568 |          102.4  |           102.62 |          100.75 |       0.24 |            0.45 |          0.26 |            1.17 |             -0.22 |                   103.29 |
| FF-SL-CT  |         14 |      7481 |          102.1  |           100.53 |          100.13 |       0.23 |            0.45 |          0.25 |            1.06 |              1.56 |                    99.91 |
| SI-SL-FF  |         34 |     16891 |          101.84 |           100.05 |          100.09 |       0.22 |            0.52 |          0.26 |            1.05 |              1.79 |                   100.77 |
| SL-FF-CH  |         10 |      3781 |          101.2  |            98.38 |           99.42 |       0.23 |            0.46 |          0.25 |            0.99 |              2.82 |                   104.07 |
| FF-SL-SI  |         44 |     19967 |          100.9  |           101    |           99.88 |       0.23 |            0.48 |          0.26 |            1.17 |             -0.11 |                   102.07 |
| SI-SL-CH  |         22 |      7470 |          100.24 |           100.13 |           99.89 |       0.22 |            0.53 |          0.26 |            1.16 |              0.11 |                    99.51 |
| FF-CU-SI  |          9 |      4185 |          100.12 |           100.99 |          100.05 |       0.21 |            0.47 |          0.26 |            1.21 |             -0.88 |                    99.77 |
| FF-CU-SL  |         21 |      7988 |          100.03 |           100.83 |           99.56 |       0.24 |            0.47 |          0.26 |            1.21 |             -0.81 |                    99.92 |
| FF-SI-SL  |         22 |     10245 |           99.94 |           100.07 |           99.72 |       0.21 |            0.51 |          0.27 |            1.17 |             -0.13 |                    98.74 |

## Perfil ideal

Ver outputs/perfil_ideal.md (07_perfil_ideal.py).

## Estabilidad año a año

Ver outputs/evaluacion_protocolo.md y evaluacion_estabilidad.csv (06_evaluacion.py).
