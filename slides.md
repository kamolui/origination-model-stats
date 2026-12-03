# Estructura de la presentación (20 min) — Detección de Drift en Modelos de Crédito

Borrador de estructura para construir las diapositivas (tarea 16). Contenido y números tomados de [`report.md`](report.md), [`results/findings.md`](results/findings.md) y [`results/scenario_findings.md`](results/scenario_findings.md); regenerar antes de construir las diapositivas finales con `uv run origination-model-stats`.

Duración objetivo: ~20 min, ~1 min por diapositiva. Asignación sugerida de
palabra, siguiendo la división del `readme.md` (objetivos 1-3: Luis; objetivos
4-5: Jesús) — ajustar libremente.

---

## Dirección creativa — leer antes de armar las diapositivas

**El riesgo a evitar:** que esto se vea como una clase de estadística leída en voz alta — tabla tras tabla de PSI, KS y p-valores. Nadie en la audiencia recuerda un p-valor; todos recuerdan un número en dólares y una buena historia. Reglas concretas:

1. **Abrir con el caso de negocio, no con la metodología.** La primera diapositiva de contenido (#2) es el gancho: "esto nos costaría ~$943,500 si no lo vigilamos" — *antes* de explicar PSI, KS o bootstrap. La metodología se presenta después, como la evidencia que sostiene ese número, no como el punto de partida.
2. **Una idea grande por diapositiva, no una tabla completa.** Las tablas detalladas (bootstrap CIs, jackknife, umbrales por variable) van a un apéndice/backup al final. En el cuerpo principal, cada diapositiva lleva **un número grande** y una frase, apoyados en una gráfica de `results/*.png` cuando exista — no una tabla de 10 filas proyectada.
3. **El árbol de decisión bayesiano se dibuja, no se tabula.** Usar el boceto de la diapositiva 16 (abajo) como guía y construirlo como diagrama real (cajas y flechas, en Figma/Keynote/PowerPoint/draw.io) — con los números cayendo en cascada mientras se habla, no como una imagen estática desde el inicio. Es el momento más visual de la charla; no lo desperdicien en una tabla de CSV.
4. **Hilo conductor: "¿cuánto cuesta no saber?"** Cada sección debe poder resumirse en una frase que regrese a esa pregunta. Ejemplo de arco narrativo:
   - *Problema:* los modelos de crédito se desactualizan sin avisar.
   - *Apuesta:* aquí ya pasó, y tiene un precio: $943,500.
   - *Evidencia:* así lo supimos, con qué herramientas, y por qué el PSI de libro de texto no bastaba.
   - *Giro:* ni la mejor estadística de covariables ve todo el riesgo (drift de concepto) — hace falta más de una señal.
   - *Cierre:* por eso monitorear vale ~$207k-$441k, y el costo de no hacerlo es muchísimo mayor que el de construirlo.
5. **Evitar jerga sin traducir.** "PSI" se presenta una vez como "qué tanto cambió la distribución de quién solicita un crédito", no se vuelve a explicar cada vez. Preferir metáforas de negocio ("esto es como un seguro: pagas una prima chica para evitar una pérdida grande") sobre notación estadística en las diapositivas con audiencia no técnica.
6. **Transiciones con gancho.** Cada diapositiva debería poder cerrarse con una frase citable en voz alta, no con "y aquí vemos la tabla siguiente". Las frases en negritas de cada sección de abajo son candidatas directas para decir en voz alta.
7. **Las gráficas ya existen — úsenlas.** No recrear las tablas como texto; usar `results/scenario_mean_auc_by_k.png`, `results/scenario_mean_max_psi_by_k.png`, `results/score_distribution_by_window.png`, `results/scenario_score_shift_by_k.png`, `results/scenario_auc_vs_max_psi.png` y `results/scenario_auc_vs_max_ks.png` directamente — son las mismas que ya están en `report.md`.

---

## 1. Portada
- Título: "¿El monitoreo de drift vale la pena en un modelo de originación de crédito?"
- Autores, curso, fecha.
- Una línea: Lending Club 2008-2013, PSI/KS + inferencia estadística + decisión bayesiana.

## 2. El gancho: ¿cuánto cuesta no saber?
- Abrir con la pregunta en voz alta, sin contexto todavía: *"¿cuánto le cuesta a una cartera de crédito no darse cuenta a tiempo de que su población cambió?"*
- Respuesta en números grandes, sin tabla: sobre una cartera de **$148.0M** originados en un solo mes, el costo de no monitorear es **≈$943,500**; vigilar baja esa pérdida a **≈$502,000**.
- Remate: *"eso es lo que vamos a demostrar, con números, en los próximos 18 minutos — y por qué el PSI que seguramente ya conocen no es suficiente para verlo."*
- Nada de PSI/KS/bootstrap todavía. Esta diapositiva es 100% negocio.

## 3. Motivación: por qué un modelo de crédito se desactualiza
- Un modelo se entrena una vez; la población de solicitantes y el entorno económico cambian con el tiempo.
- Dos tipos de cambio, en una frase cada uno: **drift de covariables** ("cambia quién pide el préstamo") vs **drift de concepto** ("cambia qué tan arriesgado es ese mismo perfil").
- El resultado (incumplimiento) tarda meses en confirmarse — el drift de covariables es la única señal disponible el día uno.
- Visual: diagrama simple train → test → validation con flecha de tiempo (no tabla).

## 4. Pregunta de investigación y alcance
- Pregunta: ¿las señales de drift (PSI, KS) predicen la degradación del modelo, y qué tan confiables son los umbrales convencionales (`PSI > 0.25`)?
- Alcance en una línea: un dataset (Lending Club), un modelo (regresión logística), dos detectores (PSI, KS). Fuera de alcance: boosting/redes, producción real.

## 5. Datos y diseño (rápido, visual)
- Línea de tiempo con tres bloques: train (92,095, 2008-2012) → test (32,125, 2013 Q1) → validation (10,350, mayo 2013).
- Una sola regla a recordar: **siempre comparar contra `train`** — comparar solo `test` vs `validation` esconde el drift acumulado.
- Mención breve del control limpio (`train_holdout`) y los escenarios simulados — "para poder medir qué tan bueno es cada detector sin depender de la suerte del drift real".

## 6. Metodología: una técnica por pregunta (una sola diapositiva, sin profundizar)
- Tabla compacta de 6 filas (bootstrap, jackknife, MLE, Beta-Binomial, rolling-origin AUC, comparación de detectores) con la pregunta que responde cada una — tratarla como mapa de ruta, no como contenido a explicar línea por línea.
- Una frase: *"cada técnica del curso cierra un hueco que las otras dejan abierto — eso es literalmente la conclusión de esta charla, adelantada."*

## 7. Lo que el PSI/KS de libro de texto sí ve
- Un solo número destacado: `int_rate` tiene PSI = **0.265** en validation — el más alto del estudio.
- Pero solo 1 de 14 contrastes cruza la regla fija `PSI > 0.25`.
- Visual: barra de PSI por variable (o la tabla reducida del informe, sección 5.1) — sin leer las 14 filas en voz alta.

## 8. De un número a una pregunta: ¿es señal o es ruido?
- El PSI puntual no dice si el cambio es ruido de muestreo o señal real — necesita un intervalo de confianza.
- Bootstrap iid vs por bloques: los préstamos llegan en cohortes mensuales correlacionadas → el bloque da intervalos más anchos y honestos (visual: barra de error iid vs bloque sobre el mismo PSI de `int_rate`).
- Jackknife, en una frase: el PSI tiene sesgo que depende de cuántos datos y cuántos bins se usan — no es una constante de la naturaleza.

## 9. La regla fija 0.25 vs un umbral que aprende del dato
- Todos los umbrales empíricos (percentil 95 de la distribución nula) son menores que 0.25.
- Mensaje clave, para decir casi textual: *"PSI > 0.25 es una convención de hace treinta años, no está calibrada a cuántos datos tenemos hoy."*

## 10. ¿Cuál detector atrapa más, y a qué costo? (visual, no tabla completa)
- Usar `scenario_mean_max_psi_by_k.png` y `scenario_mean_auc_by_k.png` lado a lado: una sube en línea recta, la otra casi no se mueve para el mismo tipo de drift.
- Mensaje clave: KS le gana a PSI en poder de detección en todos los tamaños de cambio probados — a un costo pequeño de falsas alarmas.

## 11. El giro de la charla: lo que ningún PSI puede ver
- Mostrar `scenario_auc_vs_max_psi.png` (o `..._max_ks.png`): señalar en vivo la columna de puntos de `label_flip` pegada al cero en el eje horizontal.
- Frase ancla: *"el modelo perdió hasta 12 puntos de AUC, y el PSI ni se enteró — porque el drift de concepto no mueve las variables de entrada, solo cambia cuánto se arriesgan."*
- Esta es la diapositiva que justifica por qué el resto de la charla no se queda solo en PSI/KS.

## 12. ¿Entonces cómo sí lo vemos? Desempeño y señal bayesiana
- AUC: train 0.682 → test 0.680 → validation 0.688 (sube, no baja — dato contraintuitivo, decirlo así).
- Pero la probabilidad bayesiana de que el incumplimiento real haya subido es **99.96%** en validation.
- Remate: *"el modelo sigue ordenando igual de bien a los solicitantes; lo que cambió es cuánto riesgo tiene la cartera completa — son dos preguntas distintas, y ambas importan."*

## 13. El drift mueve el score, aunque el AUC no se mueva
- Visual: `score_distribution_by_window.png` — señalar la cola derecha más gruesa de test/validation.
- Una línea: la probabilidad media predicha sube de 15.3% a 18.9% — el modelo está "recalibrado hacia arriba", no descalibrado en su orden.

## 14. La ventaja de anticiparse: el reloj del crédito
- Visual simple: barra 78%/22% de créditos a 36/60 meses.
- Una frase: *"para cuando el incumplimiento confirma el problema, ya pasaron hasta cinco años — el drift de covariables es la única alarma que suena a tiempo."*
- Mención rápida (sin tabla): el monitor detecta `mean_shift`/`noise` casi al inicio; `label_flip` no lo ve — mismo giro de la diapositiva 11, ahora en una secuencia temporal real.

## 15. Síntesis: ¿vale la pena esta caja de herramientas frente al PSI/KS de libro de texto?
- Una sola frase grande en pantalla: *"mejor PSI/KS, más AUC, más señal bayesiana — nunca uno solo."*
- Dos columnas cortas (a favor / límite), no párrafos: a favor = cuantifica incertidumbre, corrige sesgo, reemplaza una regla arbitraria; límite = ningún estadístico de covariables ve el drift de concepto.

## 16. El árbol de decisión bayesiano — dibujarlo en vivo
Construir este diagrama como cajas y flechas (no como tabla), e ir revelando los números mientras se habla. Boceto de referencia:

```
                         ¿Monitorear el modelo?
                        (prior neutral: P(drift) = 50%)
                   ┌─────────────────┴─────────────────┐
             NO MONITOREAR                        MONITOREAR
         (decidir solo con el prior)      (detector: sensibilidad 87%, falsa alarma 6%)
                   │                                    │
        pérdida = 50% × $943,500                ┌───────┴───────┐
             = $471,750                     SUENA LA          NO SUENA
                                             ALARMA            LA ALARMA
                                           (47% de las veces) (53% de las veces)
                                                 │                  │
                                        el prior sube de     el prior baja de
                                        50% a  93%            50% a  12%
                                                 │                  │
                                         responder: costo    mantener: pérdida
                                         de reentrenar        residual menor
                                                 └────────┬─────────┘
                                                          │
                                           pérdida esperada monitoreando = $264,517
                                     valor de monitorear = $471,750 − $264,517 = $207,233
```

- Hablar primero del lado izquierdo (sin monitoreo, pérdida fija), después abrir el lado derecho rama por rama — la audiencia debe *ver* cómo la alarma mueve la creencia de 50% a 93%, no solo leerlo.
- Cerrar con el dato real (no el ilustrativo): en la cartera de `validation`, donde el posterior ya es ~100%, el mismo árbol da un valor de monitorear de **$441,116** (eficiencia 85% frente a un oráculo perfecto).
- Segundo árbol, más corto, para la decisión operativa siguiente: *reentrenar o mantener*, dado el posterior `p`:

```
                    posterior P(drift) = p
                ┌───────────────┴───────────────┐
            MANTENER                        REENTRENAR
        pérdida = p × $943,500      costo = $283,050 + p × $141,525
                └───────────────┬───────────────┘
                      se cruzan en p* ≈ 0.35
               (posterior > 35% → conviene reentrenar)
```

## 17. El dinero, en una sola diapositiva de cierre
- **$943,501** sin monitoreo → **$502,036** monitoreando → valor de monitorear **$441,116** (85% de eficiencia) en el posterior observado.
- Monitorear ya vale la pena incluso en el escenario neutral (prior 50%): **$207,233**. No hace falta esperar a estar seguros de que hay drift.
- Cifra que escala, para el cierre: **$0.0064 por cada dólar prestado** — en una cartera de $100M sin monitorear, eso es **~$640,000** de exposición.

## 18. Limitaciones (rápido, sin restar fuerza al mensaje)
- Solo 5 meses fuera de tiempo: poca potencia para correlacionar drift con AUC futuro — por eso el mensaje es "esto es evidencia direccional", no "ley universal".
- Los supuestos del árbol de decisión (LGD 50%, costos de monitoreo/respuesta) son razonables, no calibrados con datos reales de recuperación.

## 19. Conclusiones — las cuatro frases que deben quedarse con la audiencia
1. Los modelos de originación sí se desactualizan, y se puede poner precio a eso: ~$943,500 en esta cartera.
2. La inferencia estadística mejora genuinamente al PSI/KS de libro de texto — pero nunca es la historia completa.
3. El drift de concepto es invisible para cualquier estadístico de covariables: por eso se necesitan varias señales, no una.
4. Monitorear tiene valor positivo casi sin importar qué tan convencidos estemos de que hay drift — de $207k en el caso neutral a $441k en el caso observado.

## 20. Preguntas
- Reservar 3-5 min.
- Tener a la mano: `results/findings.md`, `results/scenario_findings.md`, `report.md` para profundizar en cualquier tabla o número que pregunten.
