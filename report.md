# Informe: ¿vale la pena monitorear el drift en un modelo de originación de crédito?

*Detección de Drift en Modelos de Crédito — informe final.*
*Generado a partir de `results/findings.md` y `results/scenario_findings.md` (semilla 2026, pipeline reproducible con `uv run origination-model-stats`).*

## Resumen ejecutivo

Un modelo de originación de crédito se entrena una vez sobre una población histórica y luego decide, mes tras mes, sobre solicitantes que ya no son exactamente esa población. Este proyecto responde tres preguntas con el conjunto público Lending Club (2008-2013):

1. **¿Hace falta monitorear?** Sí: el solicitante promedio de `validation` (mayo 2013) ya paga 1.27 puntos porcentuales más de incumplimiento que el de `train`, con una probabilidad bayesiana posterior de que ese aumento sea real de **99.96%**, y la tasa de interés (`int_rate`) de la cartera se movió lo suficiente (PSI = 0.265) como para violar la única regla convencional (`PSI > 0.25`) que el proyecto evaluó.
2. **¿Es válida (y mejor) la caja de herramientas estadística frente al PSI/KS de libro de texto?** Sí, en el sentido de que cuantifica la incertidumbre que el PSI/KS puntual ignora, y muestra que la regla fija `PSI > 0.25` es conservadora en este tamaño de muestra (1 de 14 contrastes la dispara, con poder de solo 0.536 ante un desplazamiento de 0.5 desviaciones estándar, frente a 0.869 del umbral empírico). Pero **no basta por sí sola**: en escenarios controlados, el drift de concepto (`label_flip`) degrada el AUC sin mover ni el PSI de covariables ni el PSI del score, y con solo cinco meses de datos fuera de tiempo la correlación entre el PSI mensual y el AUC futuro no es un hallazgo confiable (cambia de signo según cómo se agregue y nunca alcanza una n útil).
3. **¿Cuánto cuesta no monitorear, en dinero?** Sobre la cartera de `validation` ($148.0M en capital originado), la pérdida esperada de degradación es de **≈$943,500** (IC 95%: $394k–$1.50M) si el modelo se deja sin vigilancia. Monitorear con el detector empírico baja esa pérdida esperada a **≈$502,000**: un valor de monitorear de **≈$441,000 por cohorte** (eficiencia 0.85 frente al valor de la información perfecta). Por cada dólar prestado, el drift no corregido destruye **0.64 centavos**.

**Conclusión operativa:** con un detector cuya sensibilidad (0.87) supera a su falsa alarma (0.061), monitorear tiene valor esperado positivo para prácticamente cualquier prior `P(drift)` — en el caso neutral (`P(drift) = 0.5`) ya vale **$207,233**; la decisión que sí tiene un punto de equilibrio nítido es *reentrenar vs. mantener*, que conviene en cuanto el posterior de drift supere **0.35**. El drift de covariables es una alarma barata y temprana, pero no sustituye al monitoreo de desempeño: ambos son necesarios.

---

## 1. Motivación: por qué un modelo de originación necesita monitoreo

Un modelo de riesgo de crédito aprende una relación entre las características de un solicitante y su probabilidad de incumplimiento usando datos históricos. Esa relación se usa después, mes tras mes, para decidir a quién prestar y a qué tasa, sobre una población que el modelo nunca ha visto. Dos cosas pueden romper esa relación con el tiempo:

- **Drift de covariables:** cambia la distribución de las variables de entrada (quién solicita, con qué ingreso, a qué tasa, por cuánto plazo), aunque la relación `X -> incumplimiento` siga siendo la misma.
- **Drift de concepto:** cambia la relación misma entre las variables y el resultado (el mismo perfil de solicitante incumple más o menos que antes), por ejemplo por un choque macroeconómico.

La industria vigila el primero con estadísticos de distribución (PSI, KS) porque el segundo solo se observa cuando el préstamo madura y se sabe si pagó o no — en este conjunto de datos, 36 o 60 meses después de originado (sección 5.9). Ese rezago estructural es exactamente la razón de ser del monitoreo: para cuando el AUC confirma que el modelo se degradó, ya se originaron meses de crédito bajo el modelo viejo. La pregunta de este proyecto es si esa vigilancia temprana realmente funciona, y si conviene pagarla.

## 2. Pregunta de investigación y alcance

**Pregunta:** ¿las señales estadísticas de drift (PSI, KS) predicen la degradación de un modelo de crédito, y qué tan confiables son los umbrales que se usan comúnmente?

El proyecto se limita a un solo conjunto de datos (Lending Club), un modelo de incumplimiento (regresión logística) y dos detectores de drift de covariables (PSI, KS). Quedan fuera modelos de boosting/redes neuronales y cualquier sistema de monitoreo en producción: las conclusiones son evidencia sobre este conjunto de datos, no reglas universales.

## 3. Datos y diseño del estudio

Partición cronológica por `issue_d`, con `train` siempre como población de referencia:

| split | préstamos | tasa de incumplimiento | ventana |
| --- | --- | --- | --- |
| `train` (referencia) | 92,095 | 15.35% | 2008-06 — 2012-12 |
| `test` (monitoreo 1) | 32,125 | 15.30% | 2013-01 — 2013-04 |
| `validation` (monitoreo 2) | 10,350 | 16.62% | 2013-05 |

Toda comparación de drift se hace contra `train`; comparar solo `test` vs `validation` ocultaría el drift acumulado (`int_rate` tiene PSI = 0.265 frente a `train`, pero solo 0.038 entre `test` y `validation`).

Para medir el poder de detección sin depender del drift natural (pequeño y no controlado) de `test`/`validation`, se construyó un **control limpio**: 10,000 préstamos de `train` apartados del modelo base (`train_holdout`), sobre el que se simulan cinco tipos de perturbación (`mean_shift`, `scale`, `noise`, `category_mix`, `label_flip`) en seis magnitudes (`k` de 0 a 2, en desviaciones estándar de cada variable). `k = 0` mide la tasa de falsas alarmas; `k > 0` mide el poder. El mismo estudio se repite sobre la mitad de `validation` reservada para escenarios (`validation_B`), donde el drift natural ya presente se reporta como incremento sobre su propio `k = 0`.

## 4. Metodología: qué responde cada técnica

| Técnica | Qué responde | Módulo |
| --- | --- | --- |
| Bootstrap (iid y por bloques) | Intervalos de confianza y sesgo del PSI/KS; distribución nula para umbrales basados en datos | `evaluation/resampling.py`, `evaluation/timeseries.py` |
| Jackknife (delete-a-group / delete-a-block) | Sesgo y varianza del PSI según tamaño de muestra, número de bins y dependencia temporal | `evaluation/resampling.py`, `evaluation/timeseries.py` |
| MLE (regresión logística) | Modelo de incumplimiento por ventana y pruebas de Wald para comparar coeficientes | `training/logistic_regression.py` |
| Beta-Binomial bayesiano | Probabilidad posterior de que la tasa de incumplimiento de un periodo supere a la de referencia | `training/beta_binomial.py` |
| Validación cruzada rolling-origin | AUC del modelo fijo a través del tiempo, respetando el orden cronológico | `evaluation/performance.py` |
| Comparación de detectores | Falsas alarmas y poder de PSI/KS, regla fija vs umbral empírico, con IC bootstrap | `evaluation/detectors.py` |
| Simulación de drift controlado | Aísla cada tipo de cambio (covariable, concepto, ruido, mezcla) para saber qué detecta cada estadístico | `drift/simulate.py`, `evaluation/scenario_pipeline.py` |
| Desplazamiento de probabilidad, alerta anticipada, árbol de decisión | Cierre: cómo el drift mueve el score, con cuánta anticipación, y si monitorear es rentable | `evaluation/probability_shift.py`, `early_warning.py`, `decision.py` |

Los préstamos no son observaciones independientes — llegan en cohortes mensuales autocorrelacionadas — así que, siguiendo a Hyndman & Athanasopoulos (FPP3, §12.5), todo el bootstrap y jackknife de series de tiempo usa bloques contiguos de préstamos (longitud por defecto: la mediana de la cohorte mensual, ~1,119 préstamos) en vez de remuestrear filas sueltas.

## 5. Resultados

### 5.1 Drift de covariables frente a `train`: PSI y KS

Tabla completa de las 14 variables núcleo evaluadas (`results/drift_point_estimates.csv`):

| comparación | variable | PSI | KS | p-valor KS | alerta |
| --- | --- | --- | --- | --- | --- |
| train vs test | loan_amnt | 0.153 | 0.159 | <0.0001 | Moderate Drift |
| train vs test | int_rate | 0.154 | 0.167 | <0.0001 | Moderate Drift |
| train vs test | dti | 0.107 | 0.099 | <0.0001 | Moderate Drift |
| train vs test | annual_inc | 0.046 | 0.077 | <0.0001 | No Drift |
| train vs test | emp_length | 0.042 | 0.091 | <0.0001 | No Drift |
| train vs test | delinq_2yrs | 0.002 | 0.015 | <0.0001 | No Drift |
| train vs test | term | 0.0005 | 0.009 | 0.050 | No Drift |
| train vs validation | **int_rate** | **0.265** | 0.226 | <0.0001 | **Significant Drift** |
| train vs validation | emp_length | 0.063 | 0.114 | <0.0001 | No Drift |
| train vs validation | loan_amnt | 0.077 | 0.110 | <0.0001 | No Drift |
| train vs validation | dti | 0.077 | 0.089 | <0.0001 | No Drift |
| train vs validation | delinq_2yrs | 0.005 | 0.025 | <0.0001 | No Drift |
| train vs validation | term | 0.004 | 0.026 | <0.0001 | No Drift |
| train vs validation | annual_inc | 0.010 | 0.034 | <0.0001 | No Drift |

Solo **1 de 14 contrastes** (`int_rate`, train vs validation) supera `PSI > 0.25`. El KS, en cambio, es significativo (`p < 0.05`) en prácticamente todas las variables — incluidas las de PSI pequeño — porque es más sensible a diferencias de forma que el PSI no resume bien con 10 bins. La etiqueta de alerta (`drift_point_estimates.csv`) coincide con la lectura de la sección 5.3: con la regla convencional, 13 de 14 contrastes se clasifican como "sin drift" pese a que el KS los marca como significativos.

### 5.1b Comparación de coeficientes MLE por ventana

Más allá del AUC agregado, se reajusta el modelo logístico por MLE en cada ventana de monitoreo y se compara, coeficiente por coeficiente (47 en total), contra `train` con pruebas de Wald (`results/coefficient_summary.csv`):

| ventana | split | coeficientes distintos de train | % distintos | diferencia absoluta media |
| --- | --- | --- | --- | --- |
| 2013-01 | test | 5 / 47 | 10.6% | 0.211 |
| 2013-02 | test | 10 / 47 | 21.3% | 0.225 |
| 2013-03 | test | 8 / 47 | 17.0% | 0.196 |
| 2013-04 | test | 9 / 47 | 19.1% | 0.238 |
| 2013-05 | validation | 3 / 47 | 6.4% | 0.186 |

El porcentaje de coeficientes que difieren de train no crece monótonamente mes a mes (sube a 21.3% en febrero y vuelve a bajar a 6.4% en mayo): el drift de covariables no se traduce en un reajuste ordenado del modelo, sino en cambios puntuales de algunos coeficientes — consistente con que el AUC agregado (sección 5.6) tampoco cae de forma monótona.

### 5.2 Cuantificando la incertidumbre: bootstrap y jackknife

El PSI puntual no dice si una diferencia es ruido de muestreo o señal. El bootstrap iid da intervalos de confianza razonablemente ajustados (p. ej. `int_rate` train vs validation: PSI = 0.265, IC95% [0.245, 0.284]), pero **subestima la incertidumbre** porque ignora que los préstamos llegan en cohortes mensuales correlacionadas. El bootstrap por bloques (bloques de ~1,119 préstamos) da intervalos más anchos para el mismo estadístico (`int_rate`, train vs validation: [0.200, 0.334] frente a [0.245, 0.284] con iid) — la diferencia es la varianza temporal que el iid no ve.

El jackknife confirma que el PSI tiene **sesgo dependiente del tamaño de muestra y del número de bins**: para `int_rate` con 10 bins, el sesgo pasa de +0.055 con 2,000 observaciones a +0.022 con 10,000. Un PSI calculado sobre una ventana de monitoreo pequeña está sistemáticamente inflado respecto al valor poblacional, algo que la regla de libro de texto no corrige.

### 5.3 Umbrales empíricos vs la regla fija PSI > 0.25

Usando la distribución nula del PSI y el KS (remuestreo dentro de `train`, sin drift real) se construyen umbrales del percentil 95 específicos por variable y por tamaño de la ventana de monitoreo. **Todos son menores que 0.25** — entre 0.002 y 0.052 para PSI, y entre 0.018 y 0.089 para KS. La regla fija `PSI > 0.25` nació como convención de la industria y no se ajusta al tamaño de muestra: en ventanas de 10,000+ préstamos es demasiado permisiva, dejando pasar cambios que sí son distinguibles del ruido.

### 5.4 Comparación de detectores: falsas alarmas y poder

| regla | falsas alarmas | poder @0.05σ | poder @0.1σ | poder @0.2σ | poder @0.5σ | poder @1σ |
| --- | --- | --- | --- | --- | --- | --- |
| PSI > 0.25 (fija) | 0.000 | 0.000 | 0.000 | 0.129 | 0.536 | 0.571 |
| PSI > q95 nulo (empírica) | 0.061 | 0.520 | 0.697 | 0.834 | 0.869 | 0.871 |
| KS p < 0.05 (fija) | 0.024 | 0.657 | 0.774 | 0.976 | 1.000 | 1.000 |
| KS > q95 nulo (empírica) | 0.059 | 0.713 | 0.857 | 0.991 | 1.000 | 1.000 |

La regla fija de PSI tiene cero falsas alarmas porque casi nunca dispara — el precio es perder la mitad de los desplazamientos pequeños. KS, con cualquiera de las dos reglas, domina a PSI en poder para todo tamaño de efecto, al costo de una tasa de falsas alarmas ligeramente mayor que cero.

La tabla anterior agrupa todas las variables; el poder real depende mucho de cuál se mueva (`results/detector_evaluation_by_feature.csv`). El PSI empírico sobre `int_rate` ya detecta el 93% de las réplicas con un desplazamiento de apenas 0.05σ, mientras que sobre `term` (categórica, dominada por un solo valor) necesita 0.2σ para llegar al 100% de poder:

| variable | efecto 0.00σ (falsa alarma) | efecto 0.05σ | efecto 0.10σ | efecto 0.20σ |
| --- | --- | --- | --- | --- |
| int_rate | 0.02 | **0.93** | 1.00 | 1.00 |
| term | 0.06 | 0.32 | 0.59 | 1.00 |

Una sola tasa de poder "promedio" por detector (como la sección 6) esconde esta heterogeneidad: las variables continuas y de alta cardinalidad se detectan antes que las categóricas de pocos valores.

### 5.5 Simulación de drift controlado: qué detecta cada tipo de cambio

Sobre el control limpio (`train_holdout`, sin drift real en `k=0`):

- **`mean_shift`** (desplazamiento de covariables, p. ej. tasas al alza): dispara el PSI de inmediato (`k=0.25` ya cruza la regla fija) pero casi no mueve el AUC (Δ AUC = -0.003 incluso en `k=2`). Es drift de covariables puro, sin cambio de ranking.
- **`noise`** (degradación de calidad de datos): mueve PSI y AUC juntos — a `k=1`, PSI dispara y el AUC cae 6.5 puntos.
- **`label_flip`** (drift de concepto — sube la tasa de incumplimiento sin tocar las covariables): el PSI **nunca se mueve** (se mantiene en el nivel de ruido, 0.001), pero el AUC cae monotónicamente hasta -11.8 puntos en `k=2`. Un detector de covariables es ciego a este tipo de drift por construcción.
- **`category_mix`** (cambio de mezcla poblacional, p. ej. más préstamos a 60 meses): dispara los umbrales empíricos con cambios pequeños de AUC.

La correlación entre el drift máximo (`max_psi`) y el AUC es casi perfecta (ρ = -1.0) para `mean_shift` y `scale` — por construcción, ambos escalan con el mismo `k` — pero **no se puede calcular** para `label_flip` (el PSI no varía), que es justo el caso donde el AUC sí cae. Esa `NaN` en la tabla de correlaciones (`scenario_auc_correlations.csv`) es, en sí misma, el hallazgo: el drift de concepto es invisible para las métricas de covariables sin importar cuánto se busque la correlación.

![PSI máximo medio por intensidad k, fuente y tipo de escenario](results/scenario_mean_max_psi_by_k.png)

![AUC medio por intensidad k, fuente y tipo de escenario](results/scenario_mean_auc_by_k.png)

Las dos gráficas anteriores muestran el mismo eje `k` con ejes `y` distintos: `mean_shift` y `scale` disparan el PSI casi en línea recta (arriba) mientras el AUC (abajo) apenas se mueve; `label_flip` es la curva plana en la gráfica de PSI y la que más cae en la de AUC — el cruce visual de las dos gráficas es el hallazgo de la sección 5.5.

![AUC frente a PSI máximo por escenario](results/scenario_auc_vs_max_psi.png)

![AUC frente a KS máximo por escenario](results/scenario_auc_vs_max_ks.png)

En ambos dispersogramas, los puntos morados/cian de `label_flip` forman una columna casi vertical pegada a `max_psi ≈ 0` / `max_ks` bajo — se mueven mucho en el eje vertical (AUC, de 0.55 a 0.68) sin moverse en el horizontal (el estadístico de drift). Es la versión gráfica de la correlación `NaN`: no hay variación horizontal con la cual correlacionar.

### 5.6 Desempeño del modelo: AUC fijo y rolling-origin

| split | AUC |
| --- | --- |
| train | 0.6821 |
| test | 0.6803 |
| validation | 0.6879 |

La caída de AUC en `test` es de apenas -0.18 puntos; en `validation` el AUC en realidad **sube** 0.58 puntos respecto a `train`, pese a que `int_rate` tiene el PSI más alto del estudio. El rolling-origin (ventanas trimestrales, 2012-2013) confirma que el AUC oscila entre 0.664 y 0.689 sin una tendencia clara de deterioro en el horizonte de cinco meses observado.

### 5.7 Señal bayesiana de incumplimiento (Beta-Binomial)

| ventana | diferencia vs train (pp) | P(incumplimiento mayor) |
| --- | --- | --- |
| test | -0.05 | 41.3% |
| validation | **+1.27** | **99.96%** |

A diferencia del AUC (que mide si el modelo sigue ordenando bien a los solicitantes), el Beta-Binomial mide directamente si la tasa de incumplimiento cambió — y aquí la señal es inequívoca para `validation`: casi con certeza el nivel de riesgo de la cartera subió, aunque el modelo siga discriminando igual de bien en términos relativos.

### 5.8 El drift mueve el score: desplazamiento de probabilidad

| ventana | prob. predicha media | PSI del score | KS del score |
| --- | --- | --- | --- |
| train | 15.35% | — | — |
| test | 17.18% | 0.055 | 0.097 |
| validation | 18.91% | 0.143 | 0.159 |

Este es el eslabón que conecta la sección 5.1 (el drift de entradas) con la 5.6 (el desempeño): el modelo fijo, puntuado sobre poblaciones que ya cambiaron, produce probabilidades sistemáticamente más altas aunque su AUC no se mueva — está recalibrado hacia arriba, no descalibrado en su ordenamiento.

![Distribución de la probabilidad predicha por ventana](results/score_distribution_by_window.png)

La cola derecha de `test` y `validation` es visiblemente más gruesa que la de `train`: el modelo fijo empieza a predecir probabilidades altas (>0.3) con más frecuencia sobre poblaciones que ya cambiaron, aun cuando el ranking relativo (AUC) apenas se mueve.

![Desplazamiento del score con la intensidad de drift simulado](results/scenario_score_shift_by_k.png)

Sobre los escenarios simulados, `mean_shift` y `noise` mueven tanto la probabilidad media predicha como el PSI del score de forma creciente con `k`; `label_flip` deja ambas curvas completamente planas (cambia la etiqueta, no las covariables que alimentan el score), reforzando el punto de 5.5: el PSI del score tampoco ve el drift de concepto.

### 5.9 ¿Las alertas anticipan la caída de desempeño? Cruce de señales y alerta temprana

El cruce completo, mes a mes, de drift (PSI), señal bayesiana, AUC y desempeño del modelo de coeficientes (`results/cross_reference.csv`):

| mes | PSI medio | PSI máximo | alertas PSI fijo | P(incumplimiento mayor) | AUC | % coeficientes distintos |
| --- | --- | --- | --- | --- | --- | --- |
| 2013-01 | 0.074 | 0.168 | 0 | 44.1% | 0.676 | 10.6% |
| 2013-02 | 0.084 | 0.212 | 0 | 50.1% | 0.679 | 21.3% |
| 2013-03 | 0.070 | 0.151 | 0 | 2.1% | 0.678 | 17.0% |
| 2013-04 | 0.072 | 0.228 | 0 | 94.4% | 0.686 | 19.1% |
| 2013-05 | 0.072 | 0.265 | 1 | 99.96% | 0.688 | 6.4% |

Ninguna columna se mueve en el mismo sentido que las demás de forma consistente: el PSI máximo sube casi monótonamente, la probabilidad bayesiana salta de 2% a 94% entre marzo y abril sin que el PSI lo anticipe, y el AUC sube ligeramente en el mes de mayor PSI. Es la misma conclusión de la sección 5.5 vista en los datos reales en vez de en los escenarios simulados: las columnas de drift de covariables y las de desempeño no se mueven juntas con una antelación limpia.

La correlación de Spearman entre el PSI mensual y el AUC futuro (sección 9 de `findings.md`) **no es un hallazgo confiable**: en el mismo rezago (0 meses), el PSI medio tiene ρ = -0.20 (p = 0.75, no significativo) mientras que el PSI máximo tiene ρ = +0.90 (p = 0.037, "significativo" pero en la **dirección contraria** a la hipótesis — más drift asociado a mayor AUC futuro, no menor). Con n = 5 meses esto no es evidencia de nada salvo que, en esta muestra, el AUC de `validation` resultó más alto que el de `train` al mismo tiempo que `int_rate` se movía más: una coincidencia de un periodo corto, no una relación causal.

El monitor de covariables sí tiene una ventaja estructural, documentada por separado: el 77.7% de los préstamos tiene plazo de 36 meses y el 22.3% de 60 — el resultado (incumplimiento) tarda ese horizonte en madurar, mientras que la señal de covariables está disponible desde el momento de originación. En una secuencia simulada con drift rampante, el monitor secuencial detecta `mean_shift` en el mismo trimestre de inicio (mediana de rezago = 0) sin que el AUC llegue a degradarse en la mayoría de las réplicas; detecta `noise` casi al mismo tiempo que se confirma la caída de AUC; y **no detecta `label_flip`** en absoluto (el "rezago" negativo de -3.5 en la tabla es un artefacto: el AUC cae antes de que el monitor de covariables dispare una alarma real, porque no hay nada que lo haga disparar). También hay una tasa de falsas alarmas apreciable antes del inicio del drift (17 de 30 réplicas), recordatorio de que vigilar continuamente con un umbral fijo infla las falsas alarmas frente a una sola prueba puntual.

## 6. ¿Es válida (y mejor) esta caja de herramientas frente al PSI/KS convencional?

**Sí, es mejor para lo que el PSI/KS convencional no puede responder por sí solo — pero no es un sustituto del monitoreo de desempeño.**

A favor de la caja de herramientas estadística:

- Cuantifica la incertidumbre del PSI/KS (bootstrap, jackknife) que un número puntual oculta, y corrige por la dependencia temporal de los préstamos (bloques en vez de remuestreo iid), que de otro modo subestima la varianza.
- Reemplaza una convención sin sustento estadístico (`PSI > 0.25`) por umbrales calibrados al tamaño de muestra real, con control explícito de la tasa de falsas alarmas.
- Deja ver, con escenarios controlados, **qué tipo de cambio detecta cada estadístico** — algo que un solo número de PSI en producción nunca revela: KS dominó a PSI en poder en todas las magnitudes de efecto probadas.

Los límites de la caja de herramientas, también evidenciados por el propio estudio:

- Ningún detector de covariables (ni el fijo ni el empírico, ni PSI ni KS, ni siquiera sobre el score) ve el drift de concepto (`label_flip`): la métrica se queda plana mientras el AUC cae hasta 11.8 puntos. Esto no es un defecto de calibración — es estructural, porque el drift de concepto no mueve la distribución de entradas.
- Con solo cinco meses de datos fuera de tiempo, cualquier intento de correlacionar la alerta de drift con el AUC futuro tiene potencia estadística insuficiente y es sensible a cómo se agregue el PSI (media vs máximo cambia hasta el signo de la correlación).
- El umbral empírico, al ser más sensible, también tiene una tasa de falsas alarmas distinta de cero (6.1%) — hay que decidir ese costo explícitamente, no asumir que "más estadístico" es gratis.

**Conclusión de esta sección:** el PSI/KS con inferencia (bootstrap + jackknife + umbrales empíricos) es una mejora real sobre el PSI/KS puntual con regla fija — más poder, mejor calibrado, con incertidumbre explícita — pero el proyecto demuestra con sus propios datos que ningún estadístico de covariables, por sofisticado que sea su umbral, sustituye al monitoreo directo del desempeño (AUC) y de la tasa de incumplimiento (Beta-Binomial). Se necesitan los tres a la vez.

## 7. El costo de no monitorear

La pérdida de degradación se ancla en el capital realmente originado (`sum(loan_amnt)`), no en una cifra de negocio arbitraria: la diferencia de tasa de incumplimiento del posterior Beta-Binomial (sección 5.7) se traduce en incumplimientos adicionales, y estos en dólares con una pérdida dado el incumplimiento (LGD) supuesta del 50% (el dato no trae tasa de recuperación).

| ventana | capital originado | incumplimientos extra | pérdida de degradación | pérdida por dólar prestado |
| --- | --- | --- | --- | --- |
| test | $493.0M | 0 | $0 | $0.000 |
| **validation** | **$148.0M** | **132** | **$943,501** (IC95%: $394k–$1.50M) | **$0.0064** |

Con esa pérdida y la sensibilidad (0.87) / falsa alarma (0.061) del detector empírico de la sección 5.4, el árbol de decisión bayesiano compara *monitorear* contra *no monitorear*:

| política | pérdida esperada |
| --- | --- |
| No monitorear (mantener el modelo sin vigilancia) | $943,152 |
| Monitorear (alarma con detector empírico, cuesta 1% de la pérdida; responder cuesta 30%, con 15% de pérdida residual) | $502,036 |
| **Valor de monitorear** | **$441,116** |
| Valor de la información perfecta (techo teórico) | $518,733 |
| Eficiencia del monitor | **85%** |

El monitor captura el 85% del valor que tendría un oráculo perfecto en `validation`. Esto no depende de que el posterior ya esté cerca de 1: en el caso neutral (`P(drift) = 0.5`, fila "neutral" de `decision_evaluation.csv`), monitorear sigue valiendo **$207,233** (eficiencia 0.80) frente a decidir solo con la tasa base — porque un detector con sensibilidad (0.87) por encima de su falsa alarma (0.061) actualiza el prior de forma útil en ambas direcciones: una alarma lo sube de 50% a **93.4%**, y el silencio lo baja a **12.3%** (`posterior_given_alarm`/`posterior_given_no_alarm`). Con el posterior observado en `validation` (`P(drift) ≈ 100%`), reentrenar ahorra **$660,101** frente a mantener el modelo sin cambios.

La curva de decisión completa (`results/decision_curve.csv`) barre el posterior de 0 a 1 y muestra que el punto de cruce donde reentrenar empieza a convenir está cerca de `P(drift) = 0.35`:

| P(drift) | pérdida de mantener | pérdida de reentrenar | conviene reentrenar | ahorro esperado |
| --- | --- | --- | --- | --- |
| 0.02 | $18,870 | $283,050 | No | -$264,180 |
| 0.35 | ≈$330,225 | $283,050 | punto de equilibrio | ≈$0 |
| 0.50 | $471,750 | $283,050 | Sí | $188,700 |
| 1.00 | $943,501 | $283,050 | Sí | $660,451 |

El valor de monitorear tampoco es sensible solo al prior: `results/decision_cost_sensitivity.csv` lo recalcula variando el costo de respuesta (0% a 5% de la pérdida) y el costo fijo de monitoreo (0% a 5%). En el peor caso simulado (respuesta 5%, monitoreo 5%) el valor de monitorear sigue siendo positivo (≈$649,140, eficiencia 0.81); en el mejor caso (ambos costos en 0%) sube a ≈$696,315 (eficiencia 0.87). La recomendación de monitorear no depende de afinar estos supuestos — es robusta en todo el rango razonable de costos operativos.

**Por qué esto importa más allá de este conjunto de datos:** `loss_per_dollar_lent = $0.0064` es la cifra que escala — por cada $100M que una institución origine bajo un modelo con un drift de esta magnitud y sin monitoreo, la exposición esperada es de **~$640,000** en incumplimientos no anticipados. El costo de construir y correr el monitoreo (el 1% de la pérdida en este modelo, y el tiempo de cómputo de este pipeline: segundos) es órdenes de magnitud menor que el costo de no tenerlo.

## 8. Limitaciones

- Solo cinco meses de monitoreo fuera de tiempo (enero-mayo 2013): las correlaciones con el AUC tienen poca potencia y no deben leerse como evidencia causal.
- Los escenarios de poder usan desplazamientos de localización/escala y mezcla categórica; no cubren cambios multivariados ni todas las formas posibles de drift de concepto (`label_flip` es una sola de muchas).
- El modelo fijo se entrena una sola vez (2008-2012); el rolling-origin reentrena con más historia pero no corrige drift de concepto.
- El bootstrap por bloques usa la mediana de la cohorte mensual como longitud de bloque; `validation` es un solo mes, así que su incertidumbre temporal entre meses no está identificada y puede estar subestimada.
- Los costos del árbol de decisión (LGD 50%, costo de monitoreo 1%, costo de respuesta 30%, pérdida residual 15%) son supuestos razonables pero no calibrados contra datos reales de recuperación o de costo operativo; `decision_cost_sensitivity.csv` cuantifica la sensibilidad del valor de monitorear a estos supuestos.

## 9. Conclusiones

1. **Los modelos de originación sí necesitan monitoreo:** la cartera de `validation` ya muestra un incumplimiento mayor con probabilidad bayesiana de 99.96%, y el capital expuesto a ese cambio no detectado se valora en ~$943,500.
2. **La caja de herramientas estadística (bootstrap, jackknife, MLE, Bayesiano) es una mejora genuina sobre el PSI/KS de libro de texto:** corrige el sesgo del PSI, cuantifica su incertidumbre, corrige por dependencia temporal, y reemplaza una regla fija sin sustento por umbrales calibrados — con una ganancia de poder medible (0.869 vs 0.536 a 0.5σ).
3. **Pero ningún estadístico de covariables ve el drift de concepto:** la combinación de PSI/KS con AUC y Beta-Binomial no es redundante, es necesaria — cada uno cubre un hueco que el otro no ve.
4. **El dinero habla:** monitorear vale ~$441,000 por cohorte en el posterior observado de esta cartera (85% de eficiencia frente al óptimo teórico), y sigue valiendo ~$207,000 incluso partiendo de un prior neutral de 50% — el detector no necesita un escenario extremo para justificar su costo. Lo que sí tiene un punto de equilibrio nítido es reentrenar: conviene en cuanto el posterior supere 35%.

## 10. Reproducibilidad

Todo el pipeline corre localmente con un solo comando (ver `readme.md` para el detalle):

```bash
uv sync
uv run origination-model-stats   # pytest + run_analysis + run_scenarios, en ese orden
```

Semilla fija 2026; los remuestreos de escenarios son independientes de los remuestreos de umbrales. Los CSV y gráficas completos quedan en `results/`; los hallazgos narrativos generados automáticamente están en `results/findings.md` y `results/scenario_findings.md`.

## Referencias

- Lending Club, conjunto de datos de préstamos (Kaggle).
- Efron, B. y Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley.
- Gama, J. et al. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4).
- Rabanser, S., Günnemann, S. y Lipton, Z. (2019). Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift. *NeurIPS*.
- Hyndman, R. J. y Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. §12.5, bootstrap por bloques.
