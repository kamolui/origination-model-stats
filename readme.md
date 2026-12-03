# Propuesta de Proyecto Final: Detección de Drift en Modelos de Crédito

*Nov 11, 2026 · @Luis Enrique Patiño @Jesus Armando Rufino* 

---

## Estado actual y resultados principales

> **Actualizado: 2 de diciembre de 2026.** El código de las tareas 3, 5, 6, 7, 8, 9, 10, 12, 13 y 14 está implementado y los resultados se regeneran de forma reproducible. Se incorporaron tres análisis de cierre: el **desplazamiento de las probabilidades predichas**, la **alerta anticipada (detección secuencial)** y el **árbol de decisión bayesiano** (pérdida esperada). El informe final está en [`report.md`](report.md) y la estructura de la presentación en [`slides.md`](slides.md) (tareas 15 y 16); queda el ensayo y la entrega (tareas 17 y 18).

### Punto de entrada único

Todo el pipeline (pruebas + análisis + escenarios) corre local con un solo comando:

```bash
uv sync
uv run origination-model-stats
```

Esto ejecuta, en orden, `uv run pytest`, `src/evaluation/run_analysis.py` y
`src/evaluation/run_scenarios.py`, y se detiene (código de salida distinto de
cero) si alguna etapa falla. Es el comando recomendado para verificar que el
repositorio está en verde antes de regenerar el informe. Para correr cada
etapa por separado, con sus propios parámetros (`--bootstrap`, `--seeds`,
etc.), usa los comandos individuales:

```bash
uv run pytest                                    # suite de pruebas
uv run python src/evaluation/run_analysis.py     # inferencia, detectores y AUC
uv run python src/evaluation/run_scenarios.py    # escenarios de drift controlado
```

**Hallazgos iniciales** (detalle completo en [`results/findings.md`](results/findings.md) y [`results/scenario_findings.md`](results/scenario_findings.md)):

* La regla fija `PSI > 0.25` solo alerta en **1 de 14** contrastes `train` vs `test`/`validation`. En este tamaño de muestra es conservadora: los umbrales nulos empíricos (q95) son menores que 0.25 para todas las variables.
* Tasa de falsas alarmas: PSI fijo = **0.000**, PSI empírico = **0.061**. Poder ante un desplazamiento de 0.5 desviaciones estándar: PSI fijo = **0.536**, PSI empírico = **0.869**.
* AUC del modelo logístico fijo: `train` = **0.682**, `test` = **0.680**, `validation` = **0.688**. Con cinco meses de monitoreo no se observa que las alertas de drift anticipen caídas del AUC.
* Probabilidad bayesiana de aumento del incumplimiento: `test` = **0.413**, `validation` = **0.9996**.
* En escenarios controlados, `label_flip` reduce el AUC sin mover el PSI (drift de concepto que un detector de covariables no ve), `mean_shift` dispara el PSI sin casi afectar el AUC, y `noise` mueve ambos. Un detector de covariables no sustituye al monitoreo de desempeño.
* **El drift mueve las probabilidades predichas:** la probabilidad media predicha del modelo fijo pasa de 15.3% (train) a 17.2% (test) y 18.9% (validation), con un PSI del score de 0.14 en validation; el drift simulado (`noise`, `mean_shift`) desplaza el score con `k`, mientras `label_flip` lo deja inmóvil.
* **Alerta anticipada:** la señal de covariables está disponible al originarse el crédito, pero el resultado (incumplimiento) madura a lo largo del plazo (`term`, 36-60 meses), por lo que la alerta antecede a la confirmación del desempeño por el horizonte de maduración. En una secuencia con drift rampante, el monitor detecta `mean_shift` en el mismo trimestre del inicio sin degradación de AUC; `label_flip` (drift de concepto) no es visible para un monitor de covariables.
* **Árbol de decisión bayesiano:** con la sensibilidad (0.87) y la falsa alarma (0.061) del detector empírico y la pérdida anclada en el capital prestado (`total_principal = sum(loan_amnt)` ≈ **$148M** en validation), monitorear baja la pérdida esperada de ≈ **$943k** a ≈ **$502k** (un valor de monitorear de ≈ **$441k** por cohorte, eficiencia 0.85); reentrenar conviene si `P(drift) > 0.35`.

---

## Guía de Inicio Rápido y Uso del Repositorio

Este proyecto utiliza [`uv`](https://docs.astral.sh/uv/) como gestor ultrarrápido de paquetes y entornos virtuales de Python (Python 3.12+).

### 1. Instalar `uv`

Si aún no cuentas con `uv` en tu sistema:

* **macOS / Linux:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # O mediante Homebrew en macOS:
  brew install uv
  ```
* **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

Verifica la instalación:
```bash
uv --version
```

### 2. Clonar y configurar el entorno

Para inicializar el entorno virtual e instalar todas las dependencias bloqueadas en `uv.lock`:

```bash
# Clonar el repositorio y entrar a la carpeta
cd origination-model-stats

# Sincronizar e instalar dependencias automáticamente en .venv
uv sync
```

*(Si se inicia un proyecto nuevo desde cero, se ejecuta `uv init`, pero en este repositorio ya está configurado con `pyproject.toml` y `uv.lock`).*

### 3. Estructura de Datos

Los datos limpios y particionados ya se encuentran listos en `src/data/`:
* `src/data/credito_2008_2013_train.csv` (Referencia histórica / Baseline, 92,095 créditos)
* `src/data/credito_2008_2013_test.csv` (Monitoreo OOT 1, 32,125 créditos)
* `src/data/credito_2008_2013_validation.csv` (Monitoreo OOT 2, 10,350 créditos)

*(La rutina de descarga de Lending Club, curado y división cronológica se encuentra documentada en [Curado_Data.ipynb](notebooks/research/Curado_Data.ipynb)).*

### 4. Ejecutar las pruebas unitarias

Verifica que el entorno y las funciones estadísticas de drift (PSI y KS) funcionen correctamente:

```bash
uv run pytest
```

### 5. Ejemplo de uso del módulo de Drift con Polars

Puedes invocar scripts o módulos dentro del entorno gestionado con `uv run`:

```python
import polars as pl
from drift.metrics_computation import compare_datasets_drift

# 1. Cargar datos
train = pl.read_csv("src/data/credito_2008_2013_train.csv")
test = pl.read_csv("src/data/credito_2008_2013_test.csv")
val = pl.read_csv("src/data/credito_2008_2013_validation.csv")

# 2. Comparar la base de Train contra Test y Validation
drift_results = compare_datasets_drift(
    reference=train,
    targets={"test": test, "validation": val},
    columns=["loan_amnt", "int_rate", "dti", "annual_inc"],
    n_bins=10,
)

print(drift_results)
```

### 5.1 Ejecutar el análisis completo (tareas 5, 6, 8, 10, 12, 13 y 14)

El módulo `evaluation` integra bootstrap, jackknife, umbrales empíricos,
escenarios controlados, comparación de detectores, AUC por ventana y el cruce
de señales. Para regenerar todas las tablas y el resumen:

```bash
uv run python src/evaluation/run_analysis.py
# o con más remuestreos (más lento, intervalos más estables):
uv run python src/evaluation/run_analysis.py --bootstrap 500 --null 500 --scenarios 200

# Parámetros disponibles:
#   --bootstrap N   remuestreos bootstrap (default 300)
#   --null N        remuestreos de la distribución nula (default 300)
#   --scenarios N   réplicas por tamaño de efecto (default 100)
#   --seed N        semilla base (default 2026)
#   --features ...  variables núcleo a evaluar
```

Los resultados se escriben en `results/`:

* `findings.md`: resumen reproducible con tablas y conclusiones.
* `drift_point_estimates.csv`, `monthly_drift.csv`: PSI/KS frente a `train`.
* `bootstrap_intervals.csv`: intervalos de confianza bootstrap (tarea 5).
* `jackknife_bias_variance.csv`: sesgo y varianza del PSI (tarea 6).
* `ts_bootstrap_intervals.csv`, `ts_jackknife.csv`, `ts_empirical_thresholds.csv`:
  versiones con bootstrap por bloques y jackknife por bloques para datos de
  series de tiempo (Hyndman & Athanasopoulos, FPP3 §12.5).
* `empirical_thresholds.csv`: cuantiles nulos por variable y ventana (tarea 8).
* `detector_scenarios.csv`, `detector_operating_points.csv`,
  `detector_evaluation_by_feature.csv`, `detector_evaluation_pooled.csv`:
  escenarios con cambio conocido y tasas de falsas alarmas/poder (tareas 10 y 12).
* `auc_by_month.csv`, `auc_by_split.csv`, `rolling_origin_auc.csv`: desempeño
  del modelo fijo y validación con origen móvil (tarea 13).
* `coefficient_summary.csv`: resumen de coeficientes logísticos por ventana (tarea 9).
* `beta_binomial.csv`, `cross_reference.csv`, `lag_correlations.csv`: cruce de
  alertas con tasa de incumplimiento, coeficientes y AUC (tareas 7 y 14).
* `score_shift_by_split.csv`, `score_shift_scenarios.csv`,
  `score_shift_scenario_summary.csv`: desplazamiento de la probabilidad predicha
  por ventana y por escenario de drift simulado (gráficas
  `score_distribution_by_window.png` y `scenario_score_shift_by_k.png`).
* `maturity_horizon.csv`, `early_warning_summary.csv`,
  `early_warning_replicates.csv`: horizonte de maduración del crédito y
  detección secuencial (retraso de detección, confirmación y ventaja).
* `decision_portfolio_loss.csv`: pérdida de degradación anclada en el capital
  prestado (`total_principal = sum(loan_amnt)`), por ventana.
* `decision_retrain.csv`: árbol *reentrenar vs mantener* con pérdida esperada.
* `decision_evaluation.csv`: árbol *monitorear vs no monitorear* (pérdida esperada
  de ambas políticas, valor de monitorear, valor de la información perfecta y
  eficiencia).
* `decision_cost_sensitivity.csv`: sensibilidad del valor de monitorear al costo
  de respuesta y de monitoreo.
* `decision_curve.csv`: curva de decisión barriendo el posterior `P(drift)`.

### 5.1b Análisis de cierre (probabilidades, alerta anticipada y decisión)

Tres módulos nuevos cierran la pregunta de investigación:

* `src/evaluation/probability_shift.py` muestra cómo el drift mueve las
  probabilidades predichas del modelo fijo entre ventanas y con drift simulado.
* `src/evaluation/early_warning.py` cuantifica la ventaja temporal del monitor de
  covariables (señal en originación vs resultado en maduración) y el retraso de
  detección sobre una secuencia con drift rampante.
* `src/evaluation/decision.py` convierte sensibilidad, falsa alarma y prior
  bayesiana en una pérdida esperada de monitorear vs no monitorear, anclando la
  pérdida en el capital prestado (`sum(loan_amnt)`).

Todos corren dentro de `run_analysis.py` (etapas 9 y 10) y escriben los CSV
anteriores, o pueden invocarse directamente desde `evaluation.analysis`.

### 5.2 Simulación de drift (tarea 10)

Los escenarios con cambio conocido se generan con `src/drift/simulate.py`. Cada
perturbación se escala por la desviación estándar de la columna, de modo que
`k` tiene la misma interpretación entre variables. `k = 0` devuelve una copia
exacta de la población de origen (control sin cambio).

| `kind` | Operación | Modela |
|---|---|---|
| `mean_shift` | `x + k * std(x)` | drift de covariables (p. ej. tasas al alza) |
| `scale` | `mean + (x - mean) * (1 + k)` | cambio de varianza |
| `noise` | `x + N(0, (k * std)^2)` | degradación de calidad de datos |
| `category_mix` | remuestreo de filas con peso hacia `term` y estados prevalentes | cambio de mezcla poblacional |
| `label_flip` | eleva la tasa de incumplimiento en `k * tasa_base` | drift de concepto / prior |

El estudio de escenarios se evalúa sobre **dos orígenes**:

* **`train_holdout`** (`src/data/scenarios/train_holdout/`): 10,000 préstamos
  de `train` reservados y excluidos del modelo base. Es el **control limpio**:
  `k = 0` mide falsas alarmas y `k > 0` mide poder.
* **`validation`** (`src/data/scenarios/validation/`): la mitad `validation_B`
  (50%), que ya difiere de `train`. Sus resultados se reportan como incrementos
  sobre su propio `k = 0`.

`validation_A` (50%) se conserva como referencia de la partición, pero los
umbrales nulos se estiman con bootstrap por bloques sobre la población de
entrenamiento (`model_train`), porque un solo mes no identifica la dependencia
temporal de las cohortes.

```bash
# Regenerar escenarios y ejecutar el estudio completo (k en {0, 0.1, 0.25, 0.5, 1, 2})
uv run python src/evaluation/run_scenarios.py

# Reutilizar escenarios ya generados (sin regenerar CSVs)
uv run python src/evaluation/run_scenarios.py --skip-generate

# Parámetros: --seeds N (default 5), --null N (default 300),
#             --holdout N (default 10000), --single-feature
```

El generador también puede ejecutarse por separado. En ese caso escribe
únicamente los escenarios de `validation_B` en el directorio indicado:

```bash
uv run python -m drift.simulate --output-dir src/data/scenarios/validation --seeds 5
```

Salidas en `results/`: `scenario_thresholds.csv`,
`scenario_detector_summary.csv`, `scenario_summary.csv`, `scenario_detections.csv`,
`scenario_auc_correlations.csv`, `scenario_findings.md` y las gráficas
`scenario_*.png`. Los CSV de escenarios se regeneran y están ignorados por git.

### 5.3 Bootstrap y jackknife para series de tiempo

Los préstamos no son observaciones independientes: llegan en cohortes
mensuales cuyas distribuciones están autocorrelacionadas. El bootstrap iid
subestima la incertidumbre. Siguiendo el *blocked bootstrap* de Hyndman &
Athanasopoulos (FPP3, §12.5), `src/evaluation/timeseries.py` implementa:

* **Moving-block bootstrap**: remuestrea bloques contiguos de préstamos
  ordenados por fecha. La longitud por defecto es la mediana de la cohorte
  mensual (~1,119 préstamos en train).
* **Stationary bootstrap**: longitudes de bloque geométricas (Politis & Romano).
* **Delete-a-block jackknife**: elimina bloques consecutivos de préstamos para
  estimar sesgo y varianza del PSI preservando la dependencia temporal.
* **Umbrales nulos por bloques**: cuantiles de la distribución nula de PSI/KS
  con el tamaño de muestra de la ventana de monitoreo.

Estos resultados aparecen en `ts_bootstrap_intervals.csv`, `ts_jackknife.csv`
y `ts_empirical_thresholds.csv`. En validation (un solo mes) la variación entre
meses no está identificada, por lo que su incertidumbre temporal puede quedar
subestimada.

### 5.4 Modelo de incumplimiento y comparación de coeficientes

`src/training/` contiene las rutinas de inferencia que usan el análisis y los
notebooks:

* `logistic_regression.py`: regresión logística por MLE con `scipy`, detección
  de separación completa/cuasi-completa, covarianza basada en información,
  tabla de coeficientes y pruebas de Wald por bloques.
* `beta_binomial.py`: posterior Beta por ventana y comparación Monte Carlo de
  dos cohortes disjuntas (`P(θ_actual > θ_referencia)` y diferencia en puntos
  porcentuales).
* `evaluation/performance.py`: diseño fijo del modelo (variables escaladas,
  estados agrupados y categorías de referencia), AUC por ventana y
  rolling-origin.

El modelo base se entrena una sola vez con datos anteriores a 2013 y se puntúa
en cada ventana de monitoreo y en cada escenario simulado. Para el estudio de
escenarios, el `train_holdout` de 10,000 filas se excluye del ajuste para evitar
fuga de información.

### 6. Gestión de Dependencias con `uv`

```bash
# Agregar una nueva dependencia al proyecto
uv add <nombre-paquete>

# Agregar una dependencia de desarrollo (ej. pytest, ruff)
uv add --dev <nombre-paquete>

# Actualizar todas las dependencias
uv lock --upgrade && uv sync
```

---

## Motivación

Los modelos de crédito se entrenan con datos históricos, pero la población de solicitantes y el entorno económico cambian con el tiempo. Ese cambio (*drift*) puede degradar el desempeño del modelo sin que nadie lo note a tiempo.

En la práctica, la industria monitorea el drift con estadísticos como el PSI (*Population Stability Index*) y la prueba de Kolmogorov-Smirnov (KS), y suele usar umbrales fijos, por ejemplo "PSI > 0.25 indica cambio significativo". Estos umbrales son convenciones sin sustento estadístico formal: no incorporan la incertidumbre del estadístico, que depende del tamaño de muestra y del número de bins. Tampoco hay evidencia sencilla de que una alerta de drift realmente anticipe una caída del desempeño.

Este proyecto aplica técnicas de inferencia basadas en remuestreo y modelos probabilísticos para evaluar qué tan confiables son estas señales.

## Pregunta de investigación y objetivos

**Pregunta:** ¿Las señales estadísticas de drift (PSI, KS) predicen la degradación de un modelo de crédito, y qué tan confiables son los umbrales que se usan comúnmente?

### Objetivos específicos

1. Cuantificar la incertidumbre del PSI y del KS con intervalos de confianza y sesgo estimado.
2. Construir umbrales de alerta basados en datos, en lugar de reglas fijas.
3. Medir la tasa de falsas alarmas y el poder de detección de cada estadístico.
4. Evaluar si las alertas de drift anticipan caídas reales del desempeño (AUC) del modelo.

## Datos

Se usará el conjunto público de préstamos de **Lending Club** (Kaggle), que incluye la fecha de emisión de cada préstamo, características del solicitante y del crédito, y el resultado final (pagado o incumplido). Es un conjunto de datos público, citado como pide el curso, y no se usará ningún dato interno o propietario.

### Partición temporal y estrategia de monitoreo (Decisión Acordada)

Se generaron 3 particiones temporales estrictas ordenadas cronológicamente por `issue_d`:

1. **`train` (`credito_2008_2013_train.csv`):** 2008-06-01 a 2012-12-01 (92,095 préstamos, ~70%). **Población base de referencia (Expected).**
2. **`test` (`credito_2008_2013_test.csv`):** 2013-01-01 a 2013-04-01 (32,125 préstamos, ~24%). **Primer periodo de monitoreo fuera de tiempo (Actual).**
3. **`validation` (`credito_2008_2013_validation.csv`):** 2013-05-01 (10,350 préstamos, ~8%). **Segundo periodo de monitoreo fuera de tiempo (Actual).**

**Estrategia de comparación directa:**
El cómputo de PSI y KS se realiza evaluando la desviación contra la población base de entrenamiento:
* **`train` vs `test`**: Evalúa el drift en el periodo inmediato posterior al entrenamiento.
* **`train` vs `validation`**: Evalúa el drift acumulado en el periodo subsiguiente.

*Justificación:* El objetivo en riesgo de crédito es detectar cuándo la población solicitante deja de parecerse a los datos con los que el modelo aprendió a discriminar (`train`). Comparar únicamente `test` vs `validation` ocultaría el drift acumulado respecto al modelo de origen (por ejemplo, `int_rate` muestra un PSI de 0.265 frente a `train`, pero solo 0.038 entre `test` y `validation`).

- **Variable respuesta:** incumplimiento (sí/no), definido a partir del estado final del préstamo (`Charged Off` / `Default` = 1, `Fully Paid` = 0).
- **Variables explicativas:** monto, tasa de interés, plazo, ingreso anual, razón deuda-ingreso, antigüedad laboral y propósito del préstamo, entre otras.
- **Filtro:** solo préstamos con resultado final observado, para evitar sesgo por créditos aún vigentes.

## Alcance

El proyecto se limita a **un solo conjunto de datos**, un modelo de incumplimiento (regresión logística) y dos detectores de drift: PSI y KS, con chi-cuadrada como comparación para variables categóricas.

Quedan fuera del alcance: modelos de redes neuronales o de boosting, despliegue o monitoreo en producción, y cualquier dato o sistema interno o propietario. Las conclusiones se interpretan como evidencia sobre este conjunto de datos, no como reglas generales para todo modelo de crédito.

## Metodología

Cada técnica del curso responde a una parte de la pregunta:

- **Bootstrap e intervalos de confianza:** se remuestrea dentro del periodo de referencia (donde no hay drift real) para obtener la distribución nula del PSI y del KS. De ahí salen umbrales empíricos (por ejemplo, el percentil 95) e intervalos de confianza para cada estadístico en cada periodo.
- **Jackknife:** se estima el sesgo y la varianza del PSI, que depende del número de bins y del tamaño de muestra. Se usa *delete-a-group* (se omiten bloques de observaciones) para que el cómputo sea viable con muchos registros. También permite ver qué variables o grupos de observaciones aportan más al drift.
- **Estimador de máxima verosimilitud:** se ajusta por MLE un modelo logístico de incumplimiento en cada ventana y se comparan los parámetros entre ventanas con pruebas de razón de verosimilitud.
- **Probabilidad bayesiana:** se modela la tasa de incumplimiento de cada periodo con un modelo Beta-Binomial y se calcula la probabilidad de que la tasa del periodo $t$ sea mayor que la de referencia.
- **Validación cruzada:** se usa validación cruzada con origen móvil (*rolling-origin*), que respeta el orden temporal, para medir la caída del AUC a lo largo del tiempo y verificar si las alertas de drift la anticipan.
- **Comparación de detectores:** para cada detector se estiman la tasa de falsas alarmas (periodos sin cambio real marcados como drift) y el poder de detección (cambios inducidos de magnitud conocida que sí se detectan), con intervalos de confianza bootstrap.

## Resultados esperados

- Intervalos de confianza para el PSI y el KS por periodo, con una estimación de su sesgo.
- Umbrales de alerta empíricos, comparados con la regla fija de PSI > 0.25.
- Una tabla comparativa de detectores con su tasa de falsas alarmas y su poder de detección.
- La probabilidad bayesiana de cambio en la tasa de incumplimiento por periodo.
- Una conclusión sobre si las alertas de drift anticipan la caída del AUC, y con cuánta anticipación.

## Referencias

- Lending Club, conjunto de datos de préstamos (Kaggle).
- Efron, B. y Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley.
- Gama, J. et al. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4).
- Rabanser, S., Günnemann, S. y Lipton, Z. (2019). Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift. *NeurIPS*.
- Hyndman, R. J. y Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. §12.5, bootstrap por bloques.

---

## Cronograma de Actividades y Entregables

| # | Día | Tarea | Resp. | Depende de | Entregable | Comentarios |
|---|-----|-------|-------|------------|------------|-------------|
| 1 | Mar 24 | Acordar ventanas (años o trimestres), variables, y qué datos se reservan para los escenarios (paso 4 de la metodología). Crear repo y ambiente compartido. | Ambos | n/a | Decisiones por escrito | - |
| 2 | Mar 24 | Descargar Lending Club, filtrar préstamos con resultado final, definir incumplimiento y crear las ventanas. | Jesús | 1 | Dataset limpio | • Generar 3 archivos nuevos para no correr la limpieza siempre (train, test, val)<br>• Generar variable objetivo y features (numéricas)<br>• Si hay variables categóricas transformar en numéricas: https://www.kdnuggets.com/2021/05/deal-with-categorical-data-machine-learning.html |
| 3 | Mar 24 | Programar funciones de PSI (con número de bins configurable) y KS, probándolas con datos sintéticos. | Luis | 2 | Módulo de drift | **Completado:** Implementado en `src/drift/metrics_computation.py` con Polars. Pruebas sintéticas en `tests/test_drift.py`. |
| 4 | Mié 25 | Estadística descriptiva: observaciones y tasa de incumplimiento por ventana. | Jesús | 2 | Tablas y gráficas | • x1 mes<br>• Gráfica barra histograma<br>• violin plot |
| 5 | Mié 25 | Bootstrap de PSI y KS en la ventana de referencia (validation), con intervalos de confianza. | Luis | 2, 3 | Distribuciones nulas | **Completado:** `evaluation/resampling.py` y `evaluation/timeseries.py`; resultados iid y por bloques en `results/bootstrap_intervals.csv`, `ts_bootstrap_intervals.csv` y `ts_empirical_thresholds.csv`. |
| 6 | Jue 26 | Jackknife del sesgo y la varianza del PSI según tamaño de muestra y bins. | Luis | 2, 3 | Tabla de sesgo y varianza | **Completado:** `jackknife_psi`/`jackknife_grid` y delete-a-block en `evaluation/timeseries.py`; tablas en `results/jackknife_bias_variance.csv` y `results/ts_jackknife.csv`. |
| 7 | Jue 26 | Modelo Beta-Binomial: P(θ₂ > θ₁ \| datos) entre ventanas. | Jesús | 4 | Probabilidades por ventana | **Completado:** `src/training/beta_binomial.py`; resultados en `results/beta_binomial.csv`. |
| 8 | Vie 27 | Umbrales empíricos de PSI y KS (cuantiles de la distribución nula). | Luis | 5 | Umbrales finales | **Completado:** `results/empirical_thresholds.csv` y `results/scenario_thresholds.csv`. |
| 9 | Vie 27 | Regresiones logísticas por MLE en cada ventana y comparación de coeficientes. | Both | 2 | Tabla de coeficientes | **Completado:** `src/training/logistic_regression.py`; resultados en `results/coefficient_summary.csv` y el notebook 09. |
| 10 | Sáb 28 | Generar escenarios sin cambio y con desplazamientos conocidos, separados de los remuestreos de los umbrales. | Jesús | 1, 2 | Escenarios guardados | **Completado:** `src/drift/simulate.py` con 5 tipos de perturbación y split validation A/B. Ver sección 5.2. |
| 11 | Sáb 28 | Redactar el borrador de Motivación, Datos y Metodología del informe. | Luis | n/a | Borrador parcial | - |
| 12 | Dom 29 | Comparar reglas convencionales vs. empíricas: falsas alarmas y detección, con intervalos de confianza. | Luis | 8, 10 | Tabla comparativa | **Completado:** `results/detector_operating_points.csv` y `results/scenario_detector_summary.csv` con CIs bootstrap. |
| 13 | Dom 29 | Modelo logístico base fijo y AUC por ventana. Análisis de correlación | Jesús | 2 | Serie de AUC | **Completado:** `results/auc_by_month.csv`, `rolling_origin_auc.csv` y AUC por escenario en `results/scenario_summary.csv`. |
| 14 | Lun 30 | Contrastar las alertas de PSI y KS con θ, coeficientes y AUC. | Ambos | 7, 9, 12, 13 | Hallazgos y conclusiones | **Completado:** `results/cross_reference.csv`, `lag_correlations.csv` y `scenario_auc_correlations.csv`. |
| 15 | Lun 30 | Redactar resultados: objetivos 1 a 3 (Luis) y 4 a 5 (Jesús). | Ambos | 14 | Informe completo | **Completado:** [`report.md`](report.md). |
| 16 | Mar 1 dic | Armar la presentación (20 min), con las secciones de cada quien. | Ambos | 15 | Diapositivas | **Completado (estructura):** [`slides.md`](slides.md); falta construir las diapositivas finales. |
| 17 | Mié 2 y jue 3 dic | Revisión cruzada, reproducibilidad del código, ensayo de la presentación. | Ambos | 16 | Versión final | - |
| 18 | Vie 4 dic | Entrega por Canvas. | Ambos | 17 | Informe y presentación | - |
