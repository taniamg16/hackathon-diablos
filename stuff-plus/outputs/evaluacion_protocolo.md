# Evaluacion con el protocolo del equipo (src/eval_utils.py)

Metrica principal: RMSE del promedio por pitcher x tipo (grupos con 50+ pitches en el test) contra el baseline nulo del reto (xRV promedio por conteo). `pct_varianza_explicable` = 0% es el nulo, 100% es el piso de ruido (lo mejor posible con ese tamaño de muestra).

## Contra RV real (resultado observado)

| capa     | esquema                        |   pitches_test |   grupos_n50 |   rmse_pitcher_tipo |   rmse_nulo_pitcher_tipo |   piso_ruido |   pct_varianza_explicable |   corr_ponderada_pitcher_tipo |   rmse_pitch |
|:---------|:-------------------------------|---------------:|-------------:|--------------------:|-------------------------:|-------------:|--------------------------:|------------------------------:|-------------:|
| pitching | park holdout (altitud extrema) |         180174 |         1035 |              0.0214 |                   0.0235 |       0.0209 |                   81.679  |                        0.3131 |       0.1991 |
| stuff    | park holdout (altitud extrema) |         180174 |         1035 |              0.0222 |                   0.0235 |       0.0209 |                   54.6392 |                        0.2149 |       0.2016 |
| pitching | park holdout (nivel del mar)   |         291259 |         1512 |              0.0192 |                   0.0217 |       0.0183 |                   75.9067 |                        0.3422 |       0.1843 |
| stuff    | park holdout (nivel del mar)   |         291259 |         1512 |              0.0199 |                   0.0217 |       0.0183 |                   55.4307 |                        0.2589 |       0.1872 |
| location | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0182 |                   0.0189 |       0.0171 |                   39.047  |                        0.2801 |       0.1916 |
| pitching | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0175 |                   0.0189 |       0.0171 |                   79.9045 |                        0.4207 |       0.1914 |
| stuff    | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0181 |                   0.0189 |       0.0171 |                   42.9582 |                        0.3266 |       0.1943 |
| location | season holdout (2026)          |         128309 |          877 |              0.0207 |                   0.0212 |       0.0202 |                   52.2072 |                        0.251  |       0.1904 |
| pitching | season holdout (2026)          |         128309 |          877 |              0.0196 |                   0.0212 |       0.0202 |                  161.971  |                        0.4034 |       0.1901 |
| stuff    | season holdout (2026)          |         128309 |          877 |              0.0202 |                   0.0212 |       0.0202 |                  107.943  |                        0.3114 |       0.1932 |

## Contra xRV (target del modelo)

| capa     | esquema                        |   pitches_test |   grupos_n50 |   rmse_pitcher_tipo |   rmse_nulo_pitcher_tipo |   piso_ruido |   pct_varianza_explicable |   corr_ponderada_pitcher_tipo |   rmse_pitch |
|:---------|:-------------------------------|---------------:|-------------:|--------------------:|-------------------------:|-------------:|--------------------------:|------------------------------:|-------------:|
| pitching | park holdout (altitud extrema) |         180174 |         1035 |              0.0155 |                   0.0184 |       0.015  |                   85.8543 |                        0.4363 |       0.1409 |
| stuff    | park holdout (altitud extrema) |         180174 |         1035 |              0.0165 |                   0.0184 |       0.015  |                   58.6125 |                        0.3299 |       0.1444 |
| pitching | park holdout (nivel del mar)   |         291259 |         1512 |              0.0149 |                   0.018  |       0.0128 |                   64.0723 |                        0.4242 |       0.1264 |
| stuff    | park holdout (nivel del mar)   |         291259 |         1512 |              0.0157 |                   0.018  |       0.0128 |                   48.1188 |                        0.3409 |       0.1306 |
| location | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0133 |                   0.0141 |       0.012  |                   40.4439 |                        0.3544 |       0.1332 |
| pitching | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0125 |                   0.0141 |       0.012  |                   78.8566 |                        0.5101 |       0.1328 |
| stuff    | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0132 |                   0.0141 |       0.012  |                   44.7553 |                        0.4125 |       0.137  |
| location | season holdout (2026)          |         128309 |          877 |              0.0156 |                   0.0164 |       0.0144 |                   41.805  |                        0.335  |       0.1342 |
| pitching | season holdout (2026)          |         128309 |          877 |              0.0144 |                   0.0164 |       0.0144 |                   97.8258 |                        0.5015 |       0.1338 |
| stuff    | season holdout (2026)          |         128309 |          877 |              0.0152 |                   0.0164 |       0.0144 |                   60.8323 |                        0.3904 |       0.138  |

## Estabilidad: promedio del pitcher en t contra su RV real en t+1 (200+ pitches en ambos años)

| predictor_en_t                 |   pares |   corr |   corr_ponderada |   corr_2024->2025 |   pares_2024->2025 |   corr_2025->2026 |   pares_2025->2026 |
|:-------------------------------|--------:|-------:|-----------------:|------------------:|-------------------:|------------------:|-------------------:|
| Stuff+                         |     332 |  0.195 |            0.175 |             0.137 |                181 |             0.243 |                151 |
| Location+                      |     332 |  0.075 |            0.075 |             0.06  |                181 |             0.077 |                151 |
| Pitching+                      |     332 |  0.257 |            0.251 |             0.195 |                181 |             0.299 |                151 |
| xRV observado (referencia)     |     332 |  0.124 |            0.104 |             0.159 |                181 |             0.27  |                151 |
| RV real observado (referencia) |     332 |  0.16  |            0.151 |             0.216 |                181 |             0.235 |                151 |
