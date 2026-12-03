# Simulación de drift · resultados

Generado por `src/evaluation/run_scenarios.py`.
Semilla base 2026 · 5 semillas por celda.

## Diseño

- Modelo base: 82,095 préstamos de train.
- Control limpio: 10,000 préstamos de train reservados para escenarios (no vistos por el modelo).
- validation_A: 5,175 filas (un mes; se conserva como referencia de la partición, pero los umbrales usan `model_train` porque un solo mes no identifica la dependencia temporal).
- validation_B: 5,175 filas para escenarios con drift natural.

## Umbrales nulos

El bootstrap por bloques se aplica sobre la población de entrenamiento (serie temporal), no sobre validation_A: un solo mes no permite estimar la dependencia temporal de las cohortes.

| source | feature | n_reference | n_target | psi_q95 | ks_q95 |
| --- | --- | --- | --- | --- | --- |
| train_holdout | addr_state_CA | 82095 | 10000 | 0.0018 | 0.0166 |
| train_holdout | addr_state_NY | 82095 | 10000 | 0.0012 | 0.0102 |
| train_holdout | addr_state_TX | 82095 | 10000 | 0.0013 | 0.0093 |
| train_holdout | annual_inc | 82095 | 10000 | 0.0071 | 0.0340 |
| train_holdout | dti | 82095 | 10000 | 0.0484 | 0.0642 |
| train_holdout | emp_length | 82095 | 10000 | 0.0094 | 0.0429 |
| train_holdout | int_rate | 82095 | 10000 | 0.0495 | 0.0877 |
| train_holdout | loan_amnt | 82095 | 10000 | 0.0169 | 0.0544 |
| train_holdout | term | 82095 | 10000 | 0.0336 | 0.0717 |
| validation | addr_state_CA | 82095 | 5175 | 0.0032 | 0.0213 |
| validation | addr_state_NY | 82095 | 5175 | 0.0026 | 0.0148 |
| validation | addr_state_TX | 82095 | 5175 | 0.0027 | 0.0140 |
| validation | annual_inc | 82095 | 5175 | 0.0113 | 0.0455 |
| validation | dti | 82095 | 5175 | 0.0765 | 0.0876 |
| validation | emp_length | 82095 | 5175 | 0.0182 | 0.0601 |
| validation | int_rate | 82095 | 5175 | 0.0962 | 0.1189 |
| validation | loan_amnt | 82095 | 5175 | 0.0311 | 0.0715 |
| validation | term | 82095 | 5175 | 0.0485 | 0.0920 |

## Control limpio: falsas alarmas y poder

En `train_holdout` el `k=0` es un control sin drift: sus tasas de detección son las falsas alarmas. Para `k>0` las tasas son el poder.

| kind | k | n_scenarios | mean_max_psi | mean_delta_psi | mean_auc | mean_delta_auc | psi_fixed_rate | psi_empirical_rate | ks_fixed_rate | ks_empirical_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| category_mix | 0.0000 | 5 | 0.0011 | 0.0000 | 0.6776 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| category_mix | 0.1000 | 5 | 0.0025 | 0.0015 | 0.6716 | -0.0060 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| category_mix | 0.2500 | 5 | 0.0087 | 0.0076 | 0.6774 | -0.0002 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| category_mix | 0.5000 | 5 | 0.0201 | 0.0191 | 0.6772 | -0.0004 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| category_mix | 1.0000 | 5 | 0.0510 | 0.0500 | 0.6737 | -0.0039 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| category_mix | 2.0000 | 5 | 0.0938 | 0.0927 | 0.6684 | -0.0092 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| label_flip | 0.0000 | 5 | 0.0011 | 0.0000 | 0.6776 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| label_flip | 0.1000 | 5 | 0.0011 | 0.0000 | 0.6623 | -0.0153 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| label_flip | 0.2500 | 5 | 0.0011 | 0.0000 | 0.6418 | -0.0358 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| label_flip | 0.5000 | 5 | 0.0011 | 0.0000 | 0.6199 | -0.0577 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| label_flip | 1.0000 | 5 | 0.0011 | 0.0000 | 0.5917 | -0.0859 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| label_flip | 2.0000 | 5 | 0.0011 | 0.0000 | 0.5599 | -0.1177 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| mean_shift | 0.0000 | 5 | 0.0011 | 0.0000 | 0.6776 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| mean_shift | 0.1000 | 5 | 0.0979 | 0.0968 | 0.6771 | -0.0005 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| mean_shift | 0.2500 | 5 | 0.3127 | 0.3116 | 0.6762 | -0.0014 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| mean_shift | 0.5000 | 5 | 1.4077 | 1.4066 | 0.6747 | -0.0029 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| mean_shift | 1.0000 | 5 | 4.2908 | 4.2898 | 0.6721 | -0.0055 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| mean_shift | 2.0000 | 5 | 7.7895 | 7.7884 | 0.6686 | -0.0090 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| noise | 0.0000 | 5 | 0.0011 | 0.0000 | 0.6776 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| noise | 0.1000 | 5 | 0.0293 | 0.0282 | 0.6773 | -0.0003 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| noise | 0.2500 | 5 | 0.0511 | 0.0500 | 0.6718 | -0.0058 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| noise | 0.5000 | 5 | 0.1341 | 0.1331 | 0.6519 | -0.0257 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| noise | 1.0000 | 5 | 0.5058 | 0.5048 | 0.6125 | -0.0651 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| noise | 2.0000 | 5 | 1.2117 | 1.2106 | 0.5700 | -0.1076 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| scale | 0.0000 | 5 | 0.0011 | 0.0000 | 0.6776 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| scale | 0.1000 | 5 | 0.1030 | 0.1019 | 0.6774 | -0.0002 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| scale | 0.2500 | 5 | 0.2028 | 0.2017 | 0.6763 | -0.0013 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| scale | 0.5000 | 5 | 0.3944 | 0.3933 | 0.6692 | -0.0084 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| scale | 1.0000 | 5 | 0.8506 | 0.8495 | 0.6525 | -0.0251 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| scale | 2.0000 | 5 | 1.3894 | 1.3883 | 0.6285 | -0.0491 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Escenarios sobre validation (drift natural incluido)

Aquí `k=0` ya no es cero: validation difiere de train. Por eso las conclusiones usan `mean_delta_psi` y `mean_delta_auc` respecto a su propio `k=0`.

| kind | k | mean_max_psi | mean_delta_psi | mean_auc | mean_delta_auc | psi_fixed_rate | psi_empirical_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| category_mix | 0.0000 | 0.2551 | 0.0000 | 0.7006 | 0.0000 | 1.0000 | 1.0000 |
| category_mix | 0.1000 | 0.2466 | -0.0085 | 0.7083 | 0.0077 | 0.6000 | 1.0000 |
| category_mix | 0.2500 | 0.2300 | -0.0252 | 0.6935 | -0.0071 | 0.0000 | 1.0000 |
| category_mix | 0.5000 | 0.1990 | -0.0561 | 0.6995 | -0.0011 | 0.0000 | 1.0000 |
| category_mix | 1.0000 | 0.1720 | -0.0831 | 0.6930 | -0.0076 | 0.0000 | 1.0000 |
| category_mix | 2.0000 | 0.1530 | -0.1022 | 0.6957 | -0.0049 | 0.0000 | 1.0000 |
| label_flip | 0.0000 | 0.2551 | 0.0000 | 0.7006 | 0.0000 | 1.0000 | 1.0000 |
| label_flip | 0.1000 | 0.2551 | 0.0000 | 0.6824 | -0.0182 | 1.0000 | 1.0000 |
| label_flip | 0.2500 | 0.2551 | 0.0000 | 0.6583 | -0.0423 | 1.0000 | 1.0000 |
| label_flip | 0.5000 | 0.2551 | 0.0000 | 0.6367 | -0.0639 | 1.0000 | 1.0000 |
| label_flip | 1.0000 | 0.2551 | 0.0000 | 0.5991 | -0.1015 | 1.0000 | 1.0000 |
| label_flip | 2.0000 | 0.2551 | 0.0000 | 0.5648 | -0.1358 | 1.0000 | 1.0000 |
| mean_shift | 0.0000 | 0.2551 | 0.0000 | 0.7006 | 0.0000 | 1.0000 | 1.0000 |
| mean_shift | 0.1000 | 0.2831 | 0.0279 | 0.7009 | 0.0003 | 1.0000 | 1.0000 |
| mean_shift | 0.2500 | 0.5714 | 0.3163 | 0.7012 | 0.0006 | 1.0000 | 1.0000 |
| mean_shift | 0.5000 | 1.4293 | 1.1742 | 0.7008 | 0.0002 | 1.0000 | 1.0000 |
| mean_shift | 1.0000 | 4.0997 | 3.8446 | 0.6999 | -0.0007 | 1.0000 | 1.0000 |
| mean_shift | 2.0000 | 7.5716 | 7.3165 | 0.6982 | -0.0024 | 1.0000 | 1.0000 |
| noise | 0.0000 | 0.2551 | 0.0000 | 0.7006 | 0.0000 | 1.0000 | 1.0000 |
| noise | 0.1000 | 0.2014 | -0.0537 | 0.6991 | -0.0015 | 0.0000 | 1.0000 |
| noise | 0.2500 | 0.2085 | -0.0466 | 0.6921 | -0.0085 | 0.0000 | 1.0000 |
| noise | 0.5000 | 0.2113 | -0.0438 | 0.6704 | -0.0302 | 0.0000 | 1.0000 |
| noise | 1.0000 | 0.4387 | 0.1835 | 0.6234 | -0.0772 | 1.0000 | 1.0000 |
| noise | 2.0000 | 1.1130 | 0.8578 | 0.5731 | -0.1275 | 1.0000 | 1.0000 |
| scale | 0.0000 | 0.2551 | 0.0000 | 0.7006 | 0.0000 | 1.0000 | 1.0000 |
| scale | 0.1000 | 0.9030 | 0.6479 | 0.6999 | -0.0007 | 1.0000 | 1.0000 |
| scale | 0.2500 | 0.8903 | 0.6352 | 0.6975 | -0.0031 | 1.0000 | 1.0000 |
| scale | 0.5000 | 0.3412 | 0.0861 | 0.6895 | -0.0112 | 1.0000 | 1.0000 |
| scale | 1.0000 | 2.5750 | 2.3199 | 0.6612 | -0.0394 | 1.0000 | 1.0000 |
| scale | 2.0000 | 3.4531 | 3.1980 | 0.6362 | -0.0644 | 1.0000 | 1.0000 |

## Asociación entre drift y AUC

| source | scope | drift_statistic | n_scenarios | spearman_rho | p_value |
| --- | --- | --- | --- | --- | --- |
| train_holdout | all | max_psi | 150 | -0.2264 | 0.0053 |
| train_holdout | all | max_ks | 150 | -0.2213 | 0.0065 |
| train_holdout | mean_shift | max_psi | 30 | -1.0000 | 0.0000 |
| train_holdout | mean_shift | max_ks | 30 | -1.0000 | 0.0000 |
| train_holdout | scale | max_psi | 30 | -1.0000 | 0.0000 |
| train_holdout | scale | max_ks | 30 | -1.0000 | 0.0000 |
| train_holdout | noise | max_psi | 30 | -0.9544 | 0.0000 |
| train_holdout | noise | max_ks | 30 | -0.9505 | 0.0000 |
| train_holdout | category_mix | max_psi | 30 | -0.3783 | 0.0393 |
| train_holdout | category_mix | max_ks | 30 | -0.3868 | 0.0347 |
| train_holdout | label_flip | max_psi | 30 | nan | nan |
| train_holdout | label_flip | max_ks | 30 | nan | nan |
| validation | all | max_psi | 150 | -0.0906 | 0.2704 |
| validation | all | max_ks | 150 | 0.0342 | 0.6775 |
| validation | mean_shift | max_psi | 30 | -0.6000 | 0.0005 |
| validation | mean_shift | max_ks | 30 | -0.6000 | 0.0005 |
| validation | scale | max_psi | 30 | -0.7714 | 0.0000 |
| validation | scale | max_ks | 30 | -0.9856 | 0.0000 |
| validation | noise | max_psi | 30 | -0.6188 | 0.0003 |
| validation | noise | max_ks | 30 | -0.1569 | 0.4077 |
| validation | category_mix | max_psi | 30 | 0.3073 | 0.0986 |
| validation | category_mix | max_ks | 30 | 0.3039 | 0.1025 |
| validation | label_flip | max_psi | 30 | nan | nan |
| validation | label_flip | max_ks | 30 | nan | nan |

## Lectura de resultados

- En el control limpio (`train_holdout`, k=0), la regla fija PSI alcanza una tasa de detección de 0.000 y la empírica 0.000. Esas son las falsas alarmas.
- Mayor caída media de AUC en el control limpio: `label_flip`, k=2, delta AUC = -0.1177.
- Mayor poder PSI empírico en el control limpio: `category_mix`, k=0.25, tasa = 1.000.
- `label_flip` cambia la tasa de incumplimiento sin mover covariables: el PSI no lo detecta, pero el AUC cae. Un detector de covariables no sustituye al monitoreo de desempeño.
- `mean_shift` es un desplazamiento monótono: dispara el PSI pero casi no cambia el AUC, porque trasladar una variable no altera el orden de los scores. Es drift de covariables sin degradación de ranking.
- `noise` sí cambia el orden de los scores: eleva el PSI y degrada el AUC. `category_mix` mueve el PSI y apenas el AUC.
- Con pocas semillas por celda los intervalos bootstrap son anchos; las conclusiones son direccionales.

## Limitaciones

- El control limpio usa un holdout de 10k de train; el modelo se reajusta sin esas filas para evitar fuga de información.
- validation ya difiere de train; sus resultados se interpretan como incrementos sobre su propio `k=0`.
- Los escenarios perturban una familia de variables a la vez; no cubren cambios de concepto complejos salvo `label_flip`.
