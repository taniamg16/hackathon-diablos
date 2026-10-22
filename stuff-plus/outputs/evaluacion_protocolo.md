# Evaluacion con el protocolo del equipo (src/eval_utils.py)

Metrica principal: RMSE del promedio por pitcher x tipo (grupos con 50+ pitches en el test) contra el baseline nulo del reto (xRV promedio por conteo). `pct_varianza_explicable` = 0% es el nulo, 100% es el piso de ruido (lo mejor posible con ese tamaño de muestra).

## Contra RV real (resultado observado)

| capa     | esquema                        |   pitches_test |   grupos_n50 |   rmse_pitcher_tipo |   rmse_nulo_pitcher_tipo |   piso_ruido |   pct_varianza_explicable |   corr_ponderada_pitcher_tipo |   rmse_pitch |
|:---------|:-------------------------------|---------------:|-------------:|--------------------:|-------------------------:|-------------:|--------------------------:|------------------------------:|-------------:|
| pitching | park holdout (altitud extrema) |         180174 |         1035 |              0.0214 |                   0.0235 |       0.0209 |                   82.5229 |                        0.3146 |       0.1991 |
| stuff    | park holdout (altitud extrema) |         180174 |         1035 |              0.0222 |                   0.0235 |       0.0209 |                   54.3696 |                        0.2143 |       0.2016 |
| pitching | park holdout (nivel del mar)   |         291259 |         1512 |              0.0191 |                   0.0217 |       0.0183 |                   78.0202 |                        0.3473 |       0.1843 |
| stuff    | park holdout (nivel del mar)   |         291259 |         1512 |              0.02   |                   0.0217 |       0.0183 |                   52.8926 |                        0.2539 |       0.1872 |
| location | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0182 |                   0.0189 |       0.0171 |                   39.047  |                        0.2801 |       0.1916 |
| pitching | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0175 |                   0.0189 |       0.0171 |                   80.8028 |                        0.4232 |       0.1914 |
| stuff    | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0181 |                   0.0189 |       0.0171 |                   42.3784 |                        0.3263 |       0.1943 |
| location | season holdout (2026)          |         128309 |          877 |              0.0207 |                   0.0212 |       0.0202 |                   52.2072 |                        0.251  |       0.1904 |
| pitching | season holdout (2026)          |         128309 |          877 |              0.0196 |                   0.0212 |       0.0202 |                  163.131  |                        0.4028 |       0.1901 |
| stuff    | season holdout (2026)          |         128309 |          877 |              0.0202 |                   0.0212 |       0.0202 |                  106.081  |                        0.3098 |       0.1932 |

## Contra xRV (target del modelo)

| capa     | esquema                        |   pitches_test |   grupos_n50 |   rmse_pitcher_tipo |   rmse_nulo_pitcher_tipo |   piso_ruido |   pct_varianza_explicable |   corr_ponderada_pitcher_tipo |   rmse_pitch |
|:---------|:-------------------------------|---------------:|-------------:|--------------------:|-------------------------:|-------------:|--------------------------:|------------------------------:|-------------:|
| pitching | park holdout (altitud extrema) |         180174 |         1035 |              0.0155 |                   0.0184 |       0.015  |                   86.4723 |                        0.4363 |       0.1409 |
| stuff    | park holdout (altitud extrema) |         180174 |         1035 |              0.0165 |                   0.0184 |       0.015  |                   58.3891 |                        0.3287 |       0.1444 |
| pitching | park holdout (nivel del mar)   |         291259 |         1512 |              0.0148 |                   0.018  |       0.0128 |                   65.6929 |                        0.4283 |       0.1264 |
| stuff    | park holdout (nivel del mar)   |         291259 |         1512 |              0.0158 |                   0.018  |       0.0128 |                   46.5934 |                        0.3418 |       0.1306 |
| location | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0133 |                   0.0141 |       0.012  |                   40.4439 |                        0.3544 |       0.1332 |
| pitching | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0125 |                   0.0141 |       0.012  |                   79.619  |                        0.5125 |       0.1328 |
| stuff    | pitcher holdout (5 folds)      |         625087 |         2545 |              0.0132 |                   0.0141 |       0.012  |                   44.6668 |                        0.4114 |       0.137  |
| location | season holdout (2026)          |         128309 |          877 |              0.0156 |                   0.0164 |       0.0144 |                   41.805  |                        0.335  |       0.1342 |
| pitching | season holdout (2026)          |         128309 |          877 |              0.0144 |                   0.0164 |       0.0144 |                   97.6749 |                        0.5    |       0.1338 |
| stuff    | season holdout (2026)          |         128309 |          877 |              0.0152 |                   0.0164 |       0.0144 |                   61.0506 |                        0.3895 |       0.138  |

## Estabilidad: promedio del pitcher en t contra su RV real en t+1 (200+ pitches en ambos años)

| predictor_en_t                 |   pares |   corr |   corr_ponderada |   corr_2024->2025 |   pares_2024->2025 |   corr_2025->2026 |   pares_2025->2026 |
|:-------------------------------|--------:|-------:|-----------------:|------------------:|-------------------:|------------------:|-------------------:|
| Stuff+                         |     332 |  0.195 |            0.173 |             0.133 |                181 |             0.249 |                151 |
| Location+                      |     332 |  0.075 |            0.075 |             0.06  |                181 |             0.077 |                151 |
| Pitching+                      |     332 |  0.259 |            0.25  |             0.198 |                181 |             0.305 |                151 |
| xRV observado (referencia)     |     332 |  0.124 |            0.104 |             0.159 |                181 |             0.27  |                151 |
| RV real observado (referencia) |     332 |  0.16  |            0.151 |             0.216 |                181 |             0.235 |                151 |
