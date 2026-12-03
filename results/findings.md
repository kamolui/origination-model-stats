# Resultados generados · Detección de drift en modelos de crédito

Documento generado automáticamente por `src/evaluation/run_analysis.py`.
Semilla 2026 · 300 remuestreos bootstrap/nulos · 100 escenarios por efecto y variable.

## 1. Ventanas de datos

| split | n_loans | n_defaults | tasa_incumplimiento_pct | desde | hasta |
| --- | --- | --- | --- | --- | --- |
| train | 92095 | 14136 | 15.3494 | 2008-06-01 | 2012-12-01 |
| test | 32125 | 4914 | 15.2965 | 2013-01-01 | 2013-04-01 |
| validation | 10350 | 1720 | 16.6184 | 2013-05-01 | 2013-05-01 |

## 2. PSI y KS frente a train

Valores puntuales para las variables núcleo. En la tabla completa (`drift_point_estimates.csv`) están todas las variables.

| comparison | feature | psi | ks_statistic | ks_pvalue | ref_count | target_count |
| --- | --- | --- | --- | --- | --- | --- |
| train_vs_test | annual_inc | 0.0462 | 0.0766 | 0.0000 | 92095 | 32125 |
| train_vs_test | delinq_2yrs | 0.0020 | 0.0153 | 0.0000 | 92095 | 32125 |
| train_vs_test | dti | 0.1068 | 0.0990 | 0.0000 | 92095 | 32125 |
| train_vs_test | emp_length | 0.0421 | 0.0910 | 0.0000 | 89092 | 30951 |
| train_vs_test | int_rate | 0.1544 | 0.1665 | 0.0000 | 92095 | 32125 |
| train_vs_test | loan_amnt | 0.1526 | 0.1589 | 0.0000 | 92095 | 32125 |
| train_vs_test | term | 0.0005 | 0.0088 | 0.0503 | 92095 | 32125 |
| train_vs_validation | annual_inc | 0.0096 | 0.0341 | 0.0000 | 92095 | 10350 |
| train_vs_validation | delinq_2yrs | 0.0054 | 0.0252 | 0.0000 | 92095 | 10350 |
| train_vs_validation | dti | 0.0775 | 0.0894 | 0.0000 | 92095 | 10350 |
| train_vs_validation | emp_length | 0.0631 | 0.1135 | 0.0000 | 89092 | 9853 |
| train_vs_validation | int_rate | 0.2651 | 0.2260 | 0.0000 | 92095 | 10350 |
| train_vs_validation | loan_amnt | 0.0771 | 0.1103 | 0.0000 | 92095 | 10350 |
| train_vs_validation | term | 0.0036 | 0.0256 | 0.0000 | 92095 | 10350 |

Variables con PSI > 0.25 en algún periodo: **1** de 14 contrastes.

## 3. Intervalos bootstrap e incertidumbre (Tarea 5)

| comparison | feature | psi | psi_lower | psi_upper | psi_bias | ks_statistic | ks_lower | ks_upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_vs_test | loan_amnt | 0.1526 | 0.1418 | 0.1630 | 0.0002 | 0.1589 | 0.1526 | 0.1657 |
| train_vs_test | int_rate | 0.1544 | 0.1408 | 0.1617 | -0.0025 | 0.1665 | 0.1607 | 0.1728 |
| train_vs_test | dti | 0.1068 | 0.0988 | 0.1150 | 0.0002 | 0.0990 | 0.0955 | 0.1052 |
| train_vs_test | annual_inc | 0.0462 | 0.0407 | 0.0523 | 0.0005 | 0.0766 | 0.0726 | 0.0835 |
| train_vs_test | delinq_2yrs | 0.0020 | 0.0011 | 0.0033 | 0.0000 | 0.0153 | 0.0111 | 0.0194 |
| train_vs_test | term | 0.0005 | 0.0001 | 0.0012 | 0.0001 | 0.0088 | 0.0041 | 0.0140 |
| train_vs_test | emp_length | 0.0421 | 0.0365 | 0.0471 | 0.0000 | 0.0910 | 0.0850 | 0.0972 |
| train_vs_validation | loan_amnt | 0.0771 | 0.0662 | 0.0894 | 0.0005 | 0.1103 | 0.1022 | 0.1189 |
| train_vs_validation | int_rate | 0.2651 | 0.2454 | 0.2841 | -0.0010 | 0.2260 | 0.2161 | 0.2357 |
| train_vs_validation | dti | 0.0775 | 0.0659 | 0.0926 | 0.0016 | 0.0894 | 0.0811 | 0.1002 |
| train_vs_validation | annual_inc | 0.0096 | 0.0066 | 0.0153 | 0.0009 | 0.0341 | 0.0281 | 0.0425 |
| train_vs_validation | delinq_2yrs | 0.0054 | 0.0030 | 0.0088 | 0.0000 | 0.0252 | 0.0186 | 0.0324 |
| train_vs_validation | term | 0.0036 | 0.0016 | 0.0064 | 0.0001 | 0.0256 | 0.0168 | 0.0341 |
| train_vs_validation | emp_length | 0.0631 | 0.0543 | 0.0750 | 0.0008 | 0.1135 | 0.1047 | 0.1254 |

## 3b. Bootstrap por bloques y jackknife para series de tiempo

Los préstamos llegan en cohortes mensuales autocorrelacionadas. Siguiendo el bootstrap por bloques de Hyndman & Athanasopoulos (FPP3, §12.5), se remuestrean bloques contiguos de préstamos ordenados por fecha, con una longitud igual a la mediana de la cohorte mensual, en lugar de préstamos individuales. El jackknife elimina esos mismos bloques consecutivos (delete-a-block).

| comparison | feature | statistic | point_estimate | lower | upper | bias | standard_error | reference_periods | target_periods | reference_rows | target_rows | block_length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_vs_test | loan_amnt | psi | 0.1526 | 0.1219 | 0.1910 | 0.0013 | 0.0187 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | loan_amnt | ks | 0.1589 | 0.1396 | 0.1781 | -0.0004 | 0.0104 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | int_rate | psi | 0.1544 | 0.1197 | 0.1773 | -0.0074 | 0.0150 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | int_rate | ks | 0.1665 | 0.1368 | 0.1918 | -0.0025 | 0.0142 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | dti | psi | 0.1068 | 0.0685 | 0.1477 | 0.0004 | 0.0217 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | dti | ks | 0.0990 | 0.0792 | 0.1215 | 0.0015 | 0.0114 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | annual_inc | psi | 0.0462 | 0.0353 | 0.0601 | 0.0017 | 0.0061 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | annual_inc | ks | 0.0766 | 0.0676 | 0.0900 | 0.0024 | 0.0056 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | delinq_2yrs | psi | 0.0020 | 0.0001 | 0.0060 | 0.0005 | 0.0016 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | delinq_2yrs | ks | 0.0153 | 0.0045 | 0.0262 | 0.0008 | 0.0057 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | term | psi | 0.0005 | 0.0000 | 0.0067 | 0.0011 | 0.0019 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | term | ks | 0.0088 | 0.0004 | 0.0340 | 0.0045 | 0.0095 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | emp_length | psi | 0.0421 | 0.0322 | 0.0552 | 0.0005 | 0.0061 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_test | emp_length | ks | 0.0910 | 0.0794 | 0.1085 | 0.0013 | 0.0075 | 55.0000 | 4.0000 | 92095.0000 | 32125.0000 | 1119.0000 |
| train_vs_validation | loan_amnt | psi | 0.0771 | 0.0537 | 0.1054 | -0.0010 | 0.0127 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | loan_amnt | ks | 0.1103 | 0.0901 | 0.1323 | -0.0002 | 0.0106 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | int_rate | psi | 0.2651 | 0.1997 | 0.3336 | -0.0013 | 0.0355 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | int_rate | ks | 0.2260 | 0.1938 | 0.2581 | 0.0004 | 0.0170 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | dti | psi | 0.0775 | 0.0428 | 0.1183 | 0.0004 | 0.0195 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | dti | ks | 0.0894 | 0.0705 | 0.1139 | 0.0012 | 0.0118 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | annual_inc | psi | 0.0096 | 0.0075 | 0.0198 | 0.0030 | 0.0032 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | annual_inc | ks | 0.0341 | 0.0270 | 0.0531 | 0.0044 | 0.0067 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | delinq_2yrs | psi | 0.0054 | 0.0018 | 0.0108 | 0.0003 | 0.0024 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | delinq_2yrs | ks | 0.0252 | 0.0145 | 0.0356 | 0.0002 | 0.0053 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | term | psi | 0.0036 | 0.0000 | 0.0153 | 0.0004 | 0.0040 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | term | ks | 0.0256 | 0.0017 | 0.0515 | -0.0023 | 0.0132 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | emp_length | psi | 0.0631 | 0.0469 | 0.0774 | -0.0012 | 0.0077 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |
| train_vs_validation | emp_length | ks | 0.1135 | 0.0979 | 0.1276 | -0.0000 | 0.0079 | 55.0000 | 1.0000 | 92095.0000 | 10350.0000 | 1119.0000 |

Jackknife por bloques del PSI (validation aporta menos grupos porque tiene menos filas):

| comparison | feature | psi | bias | standard_error | n_groups | block_length | reference_rows | target_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_vs_test | loan_amnt | 0.1526 | -0.0607 | 0.0121 | 28.0000 | 1119.0000 | 92095.0000 | 32125.0000 |
| train_vs_test | int_rate | 0.1544 | -0.0358 | 0.0144 | 28.0000 | 1119.0000 | 92095.0000 | 32125.0000 |
| train_vs_test | dti | 0.1068 | -0.0615 | 0.0090 | 28.0000 | 1119.0000 | 92095.0000 | 32125.0000 |
| train_vs_test | annual_inc | 0.0462 | -0.0134 | 0.0046 | 28.0000 | 1119.0000 | 92095.0000 | 32125.0000 |
| train_vs_test | delinq_2yrs | 0.0020 | -0.0011 | 0.0011 | 28.0000 | 1119.0000 | 92095.0000 | 32125.0000 |
| train_vs_test | term | 0.0005 | -0.0007 | 0.0009 | 28.0000 | 1119.0000 | 92095.0000 | 32125.0000 |
| train_vs_test | emp_length | 0.0421 | -0.0187 | 0.0037 | 28.0000 | 1119.0000 | 92095.0000 | 32125.0000 |
| train_vs_validation | loan_amnt | 0.0771 | -0.0132 | 0.0043 | 9.0000 | 1119.0000 | 92095.0000 | 10350.0000 |
| train_vs_validation | int_rate | 0.2651 | -0.0154 | 0.0382 | 9.0000 | 1119.0000 | 92095.0000 | 10350.0000 |
| train_vs_validation | dti | 0.0775 | -0.0148 | 0.0065 | 9.0000 | 1119.0000 | 92095.0000 | 10350.0000 |
| train_vs_validation | annual_inc | 0.0096 | -0.0029 | 0.0020 | 9.0000 | 1119.0000 | 92095.0000 | 10350.0000 |
| train_vs_validation | delinq_2yrs | 0.0054 | -0.0005 | 0.0010 | 9.0000 | 1119.0000 | 92095.0000 | 10350.0000 |
| train_vs_validation | term | 0.0036 | -0.0048 | 0.0011 | 9.0000 | 1119.0000 | 92095.0000 | 10350.0000 |
| train_vs_validation | emp_length | 0.0631 | -0.0098 | 0.0055 | 9.0000 | 1119.0000 | 92095.0000 | 10350.0000 |

Umbrales nulos con bootstrap por bloques:

| comparison | feature | target_periods | psi_q95 | psi_q99 | ks_q95 |
| --- | --- | --- | --- | --- | --- |
| train_vs_test | loan_amnt | 4 | 0.0069 | 0.0112 | 0.0332 |
| train_vs_test | int_rate | 4 | 0.0210 | 0.0334 | 0.0542 |
| train_vs_test | dti | 4 | 0.0157 | 0.0261 | 0.0408 |
| train_vs_test | annual_inc | 4 | 0.0026 | 0.0037 | 0.0199 |
| train_vs_test | delinq_2yrs | 4 | 0.0030 | 0.0039 | 0.0179 |
| train_vs_test | term | 4 | 0.0103 | 0.0206 | 0.0429 |
| train_vs_test | emp_length | 4 | 0.0044 | 0.0065 | 0.0298 |
| train_vs_validation | loan_amnt | 1 | 0.0172 | 0.0263 | 0.0548 |
| train_vs_validation | int_rate | 1 | 0.0518 | 0.0753 | 0.0891 |
| train_vs_validation | dti | 1 | 0.0436 | 0.0613 | 0.0632 |
| train_vs_validation | annual_inc | 1 | 0.0055 | 0.0104 | 0.0296 |
| train_vs_validation | delinq_2yrs | 1 | 0.0070 | 0.0134 | 0.0283 |
| train_vs_validation | term | 1 | 0.0312 | 0.0446 | 0.0736 |
| train_vs_validation | emp_length | 1 | 0.0121 | 0.0210 | 0.0505 |

## 4. Umbrales empíricos frente a la regla fija (Tarea 8)

La regla convencional usa PSI > 0.25. Los umbrales empíricos son el cuantil 95 de la distribución nula de cada variable, con el tamaño de la ventana de monitoreo. ¿Todos los umbrales PSI son inferiores a 0.25? **sí**.

| context | feature | n_target | psi_q95 | psi_q99 | ks_q95 | ks_q99 |
| --- | --- | --- | --- | --- | --- | --- |
| test | annual_inc | 32125 | 0.0007 | 0.0009 | 0.0089 | 0.0103 |
| test | delinq_2yrs | 32125 | 0.0002 | 0.0002 | 0.0041 | 0.0051 |
| test | dti | 32125 | 0.0007 | 0.0008 | 0.0093 | 0.0100 |
| test | emp_length | 32125 | 0.0006 | 0.0008 | 0.0077 | 0.0099 |
| test | int_rate | 32125 | 0.0007 | 0.0010 | 0.0083 | 0.0094 |
| test | loan_amnt | 32125 | 0.0007 | 0.0009 | 0.0085 | 0.0107 |
| test | term | 32125 | 0.0002 | 0.0002 | 0.0052 | 0.0064 |
| validation | annual_inc | 10350 | 0.0019 | 0.0024 | 0.0146 | 0.0176 |
| validation | delinq_2yrs | 10350 | 0.0004 | 0.0010 | 0.0067 | 0.0105 |
| validation | dti | 10350 | 0.0018 | 0.0022 | 0.0138 | 0.0169 |
| validation | emp_length | 10350 | 0.0016 | 0.0019 | 0.0125 | 0.0152 |
| validation | int_rate | 10350 | 0.0019 | 0.0023 | 0.0133 | 0.0154 |
| validation | loan_amnt | 10350 | 0.0018 | 0.0023 | 0.0135 | 0.0159 |
| validation | term | 10350 | 0.0004 | 0.0009 | 0.0085 | 0.0127 |

## 5. Jackknife del PSI (Tarea 6)

Sesgo y error estándar del PSI para `int_rate` según tamaño de muestra y número de bins (tabla completa en `jackknife_bias_variance.csv`).

| feature | sample_size | n_bins | psi | bias | standard_error |
| --- | --- | --- | --- | --- | --- |
| int_rate | 2000 | 10.0000 | 0.1499 | 0.0547 | 0.0291 |
| int_rate | 5000 | 10.0000 | 0.1593 | -0.0475 | 0.0161 |
| int_rate | 10000 | 10.0000 | 0.1468 | 0.0221 | 0.0135 |

## 6. Comparación de detectores (Tareas 10 y 12)

Tasa de falsas alarmas (efecto 0) y poder de detección para desplazamientos en desviaciones estándar de la referencia.

| rule | false_alarm_rate | false_alarm_lower | false_alarm_upper | power_0.05 | power_0.1 | power_0.2 | power_0.5 | power_1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PSI > 0.25 (fija) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1286 | 0.5357 | 0.5714 |
| PSI > q95 nulo (empírica) | 0.0614 | 0.0443 | 0.0800 | 0.5200 | 0.6971 | 0.8343 | 0.8686 | 0.8714 |
| KS p < 0.05 (fija) | 0.0243 | 0.0129 | 0.0357 | 0.6571 | 0.7743 | 0.9757 | 1.0000 | 1.0000 |
| KS > q95 nulo (empírica) | 0.0586 | 0.0429 | 0.0757 | 0.7129 | 0.8571 | 0.9914 | 1.0000 | 1.0000 |

## 7. Desempeño del modelo fijo (Tarea 13)

| split | n_loans | n_defaults | default_rate_pct | auc |
| --- | --- | --- | --- | --- |
| train | 92095 | 14136 | 15.3494 | 0.6821 |
| test | 32125 | 4914 | 15.2965 | 0.6803 |
| validation | 10350 | 1720 | 16.6184 | 0.6879 |

AUC fijo: train = 0.6821, test = 0.6803, validation = 0.6879. Caída test = -0.18 puntos de AUC; caída validation = 0.58 puntos.

Rolling-origin (ventanas trimestrales):

| window | n_train | n_test | auc | status |
| --- | --- | --- | --- | --- |
| 2012-01-01 | 38728 | 8076 | 0.6770 | ok |
| 2012-04-01 | 46804 | 10447 | 0.6772 | ok |
| 2012-07-01 | 57251 | 16133 | 0.6805 | ok |
| 2012-10-01 | 73384 | 18711 | 0.6638 | ok |
| 2013-01-01 | 92095 | 22706 | 0.6776 | ok |
| 2013-04-01 | 114801 | 19769 | 0.6892 | ok |

## 8. Probabilidad bayesiana de aumento del incumplimiento (Tarea 7)

| window | n_loans | default_rate_pct | posterior_mean_pct | prob_increase | difference_pp | lower_95_pp | upper_95_pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test | 32125 | 15.2965 | 15.2987 | 0.4127 | -0.0515 | -0.5064 | 0.4086 |
| validation | 10350 | 16.6184 | 16.6248 | 0.9996 | 1.2747 | 0.5329 | 2.0329 |

## 9. Cruce de señales (Tarea 14)

| issue_d | mean_psi | max_psi | n_psi_fixed_alerts | min_ks_pvalue | prob_increase | difference_pp | lower_95_pp | upper_95_pp | auc | n_loans | default_rate_pct | share_excluding_zero | n_excluding_zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2013-01-01 | 0.0741 | 0.1679 | 0 | 0.0000 | 0.4407 | -0.0606 | -0.9348 | 0.8360 | 0.6759 | 6872 | 15.2794 | 0.1064 | 5 |
| 2013-02-01 | 0.0844 | 0.2124 | 0 | 0.0000 | 0.5007 | 0.0009 | -0.8411 | 0.8566 | 0.6789 | 7561 | 15.3419 | 0.2128 | 10 |
| 2013-03-01 | 0.0704 | 0.1511 | 0 | 0.0000 | 0.0208 | -0.8365 | -1.6231 | -0.0347 | 0.6784 | 8273 | 14.5050 | 0.1702 | 8 |
| 2013-04-01 | 0.0723 | 0.2281 | 0 | 0.0000 | 0.9439 | 0.6248 | -0.1503 | 1.4024 | 0.6864 | 9419 | 15.9677 | 0.1915 | 9 |
| 2013-05-01 | 0.0716 | 0.2651 | 1 | 0.0000 | 0.9996 | 1.2747 | 0.5278 | 2.0363 | 0.6879 | 10350 | 16.6184 | 0.0638 | 3 |

Correlación de Spearman entre el PSI mensual y el AUC del modelo fijo, con el AUC adelantado respecto a la alerta:

| lag_months | n_pairs | mean_psi_vs_future_auc_rho | mean_psi_p_value | max_psi_vs_future_auc_rho | max_psi_p_value |
| --- | --- | --- | --- | --- | --- |
| 0 | 5 | -0.2000 | 0.7471 | 0.9000 | 0.0374 |
| 1 | 4 | -0.8000 | 0.2000 | 0.2000 | 0.8000 |
| 2 | 3 | -0.5000 | 0.6667 | -0.5000 | 0.6667 |
| 3 | 2 | nan | nan | nan | nan |

## 10. Lectura de resultados

- El PSI supera 0.25 en 1 de 14 contrastes con la regla fija.
- El umbral empírico PSI es menor que 0.25 en todos los casos: la regla fija es conservadora para el tamaño de muestra de este estudio.
- Los umbrales empíricos miden si el cambio es distinguible del ruido de muestreo, no si es grande en términos prácticos. Con muestras de decenas de miles, un PSI estadísticamente significativo puede seguir siendo pequeño.
- Falsas alarmas: regla fija PSI = 0.000, regla empírica PSI = 0.061.
- Poder ante un desplazamiento de 0.5 DE: regla fija PSI = 0.536, regla empírica PSI = 0.869.
- AUC del modelo fijo: train 0.6821, test 0.6803, validation 0.6879.
- Probabilidad bayesiana de mayor incumplimiento: test 0.413, validation 1.000.
- Correlación PSI-AUC contemporánea (lag 0): PSI medio rho = -0.200 (p = 0.747, n = 5); PSI máximo rho = 0.900 (p = 0.037).
- Con cinco meses de monitoreo no se observa que las alertas de drift anticipen caídas del AUC; de hecho el AUC de validation es mayor que el de train, aunque el PSI de int_rate también aumenta.
- Bootstrap por bloques (Hyndman §12.5): el PSI de int_rate en test es 0.154 [0.120, 0.177].

## 11. El drift mueve las probabilidades predichas

El modelo fijo se puntúa en cada ventana y se compara la distribución de la probabilidad de incumplimiento predicha contra `train` (PSI y KS del score). Es el eslabón entre el drift de covariables (sección 2) y el desempeño (sección 7): los insumos se mueven, el score se mueve.

| split | n_loans | default_rate_pct | mean_predicted_pct | score_psi | score_ks | delta_mean_predicted_pp | auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 92095 | 15.3494 | 15.3494 | 0.0000 | 0.0000 | 0.0000 | 0.6821 |
| test | 32125 | 15.2965 | 17.1757 | 0.0546 | 0.0970 | 1.8263 | 0.6803 |
| validation | 10350 | 16.6184 | 18.9139 | 0.1426 | 0.1592 | 3.5646 | 0.6879 |

El gráfico `score_distribution_by_window.png` superpone las densidades. Con drift simulado sobre `validation_B` (media por `kind` y `k`):

| kind | k | n_scenarios | mean_mean_predicted_pct | mean_score_psi | mean_score_ks | mean_auc |
| --- | --- | --- | --- | --- | --- | --- |
| label_flip | 0.0000 | 3 | 18.8827 | 0.1343 | 0.1536 | 0.7004 |
| label_flip | 0.2500 | 3 | 18.8827 | 0.1343 | 0.1536 | 0.6585 |
| label_flip | 0.5000 | 3 | 18.8827 | 0.1343 | 0.1536 | 0.6350 |
| label_flip | 1.0000 | 3 | 18.8827 | 0.1343 | 0.1536 | 0.6000 |
| label_flip | 2.0000 | 3 | 18.8827 | 0.1343 | 0.1536 | 0.5670 |
| mean_shift | 0.0000 | 3 | 18.8827 | 0.1343 | 0.1536 | 0.7004 |
| mean_shift | 0.2500 | 3 | 19.4322 | 0.1813 | 0.1751 | 0.7010 |
| mean_shift | 0.5000 | 3 | 20.3324 | 0.2668 | 0.2091 | 0.7007 |
| mean_shift | 1.0000 | 3 | 22.8493 | 0.5950 | 0.2979 | 0.6997 |
| mean_shift | 2.0000 | 3 | 30.0353 | 2.1448 | 0.5100 | 0.6980 |
| noise | 0.0000 | 3 | 18.8827 | 0.1343 | 0.1536 | 0.7004 |
| noise | 0.2500 | 3 | 19.4721 | 0.1525 | 0.1628 | 0.6908 |
| noise | 0.5000 | 3 | 21.9936 | 0.2220 | 0.1834 | 0.6685 |
| noise | 1.0000 | 3 | 29.5185 | 0.5153 | 0.2419 | 0.6190 |
| noise | 2.0000 | 3 | 40.5318 | 1.2226 | 0.3602 | 0.5699 |

`mean_shift` y `noise` desplazan el score con `k`; `label_flip` deja el score inmóvil (solo cambia la etiqueta) aunque el AUC cae: drift de concepto que ni el PSI de covariables ni el PSI del score ven.

## 12. Alerta anticipada: detección secuencial y tiempo de ventaja

La señal de covariables está disponible en el momento de originación, mientras que el desempeño (AUC) requiere que los incumplimientos maduren a lo largo del plazo del crédito. Ese plazo es la ventaja estructural del monitor:

| term_months | n_loans | share_pct | median_term_months |
| --- | --- | --- | --- |
| 36 | 104505 | 77.6585 | 36.0000 |
| 60 | 30065 | 22.3415 | 36.0000 |

Además, sobre una serie trimestral con un drift rampante de inicio conocido, un monitor secuencial de PSI (umbral nulo por bloques) escanea cada cohorte que llega. La tabla reporta, en cohortes desde el inicio del drift, el retraso de detección (primera alarma), el retraso de confirmación (primer AUC bajo el umbral) y la ventaja. Las falsas alarmas previas al inicio se reportan aparte.

| kind | median_detection_lag | median_confirmation_lag | median_lead_time_periods | n_detected | n_degraded | n_alerted_before_degradation | n_false_alarm_pre | n_replicates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| label_flip | 4.0000 | 0.0000 | -3.5000 | 12 | 30 | 0 | 17 | 30 |
| mean_shift | 0.0000 | 2.0000 | 1.5000 | 30 | 6 | 5 | 17 | 30 |
| noise | 3.0000 | 3.0000 | -1.0000 | 30 | 30 | 2 | 17 | 30 |

El drift de covariables (`mean_shift`) se detecta en el mismo trimestre del inicio y nunca degrada el AUC: alarma sin pérdida que prevenir. `noise` (degradación de calidad de datos) se detecta y degrada de forma casi contemporánea, pero su señal de covariables precede a la confirmación del desempeño en el horizonte de maduración del crédito. `label_flip` (drift de concepto) no mueve las covariables y el monitor no lo ve: ese hueco lo cubre el monitoreo de desempeño. El detalle por réplica está en `early_warning_replicates.csv`.

## 13. Árbol de decisión bayesiano: monitorear o no, y la pérdida esperada

La pérdida por degradación se estima contando los préstamos que otorgamos: la diferencia de tasa de incumplimiento del posterior Beta-Binomial (`difference_pp`) por el `total_principal` originado (`sum(loan_amnt)`), multiplicada por la pérdida dado el incumplimiento (*loss given default*, supuesto `lgd_fraction = 0.5`). `loss_per_dollar_lent` es la fracción de cada dólar prestado que el drift destruiría, y escala el número a cualquier volumen futuro de originación.

| window | n_loans | total_principal | default_rate_pct | difference_pp | extra_defaults | loss_degradation | loss_lower | loss_upper | loss_per_dollar_lent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | 32125 | 493015025.0000 | 15.2965 | -0.0515 | 0.0000 | 0.0000 | 0.0000 | 1007307.8122 | 0.0000 |
| validation | 10350 | 148036475.0000 | 16.6184 | 1.2747 | 131.9301 | 943500.7166 | 394429.1976 | 1504686.4172 | 0.0064 |

Con la pérdida anclada en el capital prestado, el árbol enfrenta *monitorear* contra *no monitorear*. Sin monitoreo no hay señal y se mantiene el modelo desplegado: la pérdida esperada es `P(drift) * pérdida`. Con monitoreo se paga un costo fijo de monitoreo (`monitor_cost_fraction = 0.01` de la pérdida) y se responde solo si hay alarma, con un costo de respuesta (`retrain_cost_fraction = 0.3`) y una pérdida residual (`residual_fraction = 0.15`). La tabla compara ambas pérdidas esperadas y el valor, en dólares, de monitorear:

| window | expected_loss_not_monitor | expected_loss_monitor | expected_value_monitoring | expected_value_perfect_information | efficiency | breakeven_prior | recommend_monitor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test | 0.0000 | 0.0000 | 0.0000 | 0.0000 | nan | inf | False |
| validation | 943151.6214 | 502036.0587 | 441115.5626 | 518733.3918 | 0.8504 | 0.3529 | True |
| neutral | 471750.3583 | 264517.1652 | 207233.1931 | 259462.6971 | 0.7987 | 0.3529 | True |

La lectura operativa de cuándo reentrenar, dado el posterior P(drift):

| window | p_drift | loss_keep | loss_retrain | recommend_retrain | expected_saving |
| --- | --- | --- | --- | --- | --- |
| test | 0.4127 | 0.0000 | 0.0000 | False | 0.0000 |
| validation | 0.9996 | 943151.6214 | 283050.2150 | True | 660101.4064 |
| neutral | 0.5000 | 471750.3583 | 283050.2150 | True | 188700.1433 |

La sensibilidad del valor de monitorear al costo de respuesta y de monitoreo está en `decision_cost_sensitivity.csv`, y la curva de decisión completa en `decision_curve.csv`.

## Limitaciones

- El monitoreo fuera de tiempo contiene solo cinco meses (enero a mayo de 2013), por lo que las correlaciones con el AUC tienen poca potencia y no deben interpretarse como evidencia causal.
- Los escenarios de potencia usan desplazamientos de localización en variables continuas y de masa categórica en `term` y `emp_length`; no representan cambios multivariados ni cambios de concepto (la relación entre X e y).
- El modelo fijo se entrena una vez en 2008-2012. El rolling-origin refitea con datos anteriores a cada trimestre, pero no corrige el drift de concepto.
- El bootstrap por bloques usa la mediana de la cohorte mensual como longitud de bloque. Validation contiene un solo mes, por lo que la variación entre meses no queda identificada y su incertidumbre temporal puede subestimarse.
