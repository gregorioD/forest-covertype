# forest-covertype

Ejercicio de clasificación usando el dataset de covertura forestal provisto por sklearn (scikit-learn, `fetch_covtype`)

Todo el trabajo está en [`forest_covertype.ipynb`](forest_covertype.ipynb), con las salidas incluidas.

## Resultado

**ExtraTrees entrenado con el train completo: `f1_macro` = 0.949 y accuracy = 0.97 en el test**

| clase | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| f1 | 0.97 | 0.98 | 0.97 | 0.90 | 0.91 | 0.95 | 0.97 |

Las clases más débiles son la 4 y la 5, que son las minoritarias. Veo que tienden a ser absorbidas en una clase vecina más grande: el 9.1% de la clase 4 se predice como 3 y el 9.4% de la clase 5 como 2. En cantidad de filas, sin embargo, la mayor fuente de error es la confusión entre las clases 1 y 2, que son las más grandes (~2300 de unos 3500 errores en el test). Esa es la mayor oportunidad de mejora porque las 4 y 5 son muy marginales.

## Datos

- 581 012 instancias, 54 features y 7 clases obj.
- 10 features continuas (elevación, pendiente, orientación, distancias, sombreado) y 44 binarias (4 de área silvestre y 40 de tipo de suelo, one-hot previo provisto por sklearn).
- Ya estaba limpio de nulos y al parecer de outliers también.
- Bien desbalanceado, la clase 2 ronda el 49% de las filas, la 1 el 36% y la 4 solo el 0.5%.

## Qué se hizo

1. **Split estratificado** 80/20 train/test. Del train se sacaron submuestras estratificadas (10% y 33%) para iterar rápido con búsqueda de hiperparámetros.
2. **Análisis de correlación**
   - Los tres `Hillshade` están muy correlacionados entre sí. Salen de la misma pendiente y orientación evaluadas con tres posiciones del sol, y el scatter 9am vs 3pm tiene forma de luna, no de recta.
   - `Horizontal_Distance_To_Hydrology` está cuantizada: sus valores son `30·√(i²+j²)` redondeados, es decir, distancias medidas sobre una grilla de 30 m. Descubierto con claude en base a que en el histograma se veía una distribución con saltos discretos.
   - Hay topes naturales (Hillshade en 254, ceros en 3pm y en las distancias).
3. **Outliers: no se recortaron.** Las colas son moderadas (a lo sumo ~5% de filas fuera de las cercas de IQR) y los modelos finales son árboles, que no se ven afectados por la escala de los valores extremos. Asumo que ya estaba preprocesado
4. **Modelos** comparados con `RandomizedSearchCV` y métrica `f1_macro` (porque el accuracy lo dominan las dos clases grandes).

| modelo | cv `f1_macro` | muestra |
|---|---|---|
| Regresión logística (con `StandardScaler`) | ~0.54 | 10% |
| Árbol de decisión | ~0.71 | 10% |
| Random forest | ~0.80 | 10% |
| HistGradientBoosting | ~0.83 | 10% |
| ExtraTrees | ~0.84 | 10% |
| HistGradientBoosting | ~0.90 | 33% |
| ExtraTrees | ~0.91 | 33% |

Tiene sentido que la regresión ande mal porque las feats no son lineales ninguna, el árbol de decisión fue mucho mejor y le dimos un envión armando ensamblados para subir var y bias.

5. **Curva de aprendizaje** de ExtraTrees: el `f1_macro` de validación sube de ~0.75 con ~12k filas a ~0.91 con ~122k, y la ganancia por duplicación de datos va bajando pero sigue siendo grande. Eso justificó entrenar el modelo final con el train completo.
6. **Modelo final:** `ExtraTreesClassifier(n_estimators=100, max_depth=None, min_samples_leaf=2, max_features=1.0)` sobre el train completo. No se necesita escalado ni recorte de outliers. Elegí ETC sobre HGB porque el primero se entrenaba considerablemente más rápido, capaz ahí hay otras oportunidades de mejora.

## Reproducir

El proyecto usa [uv](https://docs.astral.sh/uv/) (Python ≥ 3.12; las dependencias están en `pyproject.toml`).

```bash
uv sync
```

Después se abre la notebook y se ejecuta de arriba hacia abajo. El modelo entrenado (`et_covertype.joblib`, ~145 MB) no se sube al repo porque supera el límite de GitHub; se regenera desde la notebook.

## Siguientes pasos
Se podría mejorar haciendo un fine tuning más fino, explorando más modelos aunque ETC y HGB andaban bien. También un poco de feature engineering no vendría mal, quizás balancear el ds a ver si mejoran las clases muy minoritarias o hacer doble click en las instancias que se confunden entre 1 y 2.
