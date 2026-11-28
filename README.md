# Proyecto TD: clasificación temática de proyectos H2020 (CORDIS)

Proyecto final de **Tratamiento de Datos** (Máster en Ingeniería de Telecomunicación).
Clasificamos los proyectos de investigación financiados por la Comisión Europea dentro de
**Horizonte 2020** en su área científica (categoría **EuroSciVoc de nivel 2**) a partir únicamente del
**resumen** del proyecto. Para ello comparamos tres representaciones del texto (TF-IDF, Word2Vec y
embeddings contextuales de BERT), dos familias de clasificadores (regresión logística y una red neuronal
en PyTorch) y un BERT ajustado con *fine-tuning*.

> Si buscas una explicación más divulgativa, paso a paso, consulta
> [`docs/explicacion_practica.md`](docs/explicacion_practica.md).

## Índice

1. [Problema](#1-problema)
2. [Datos](#2-datos)
3. [Estructura del repositorio](#3-estructura-del-repositorio)
4. [Instalación y ejecución](#4-instalación-y-ejecución)
5. [Metodología](#5-metodología)
6. [Resultados](#6-resultados)
7. [Conclusiones y limitaciones](#7-conclusiones-y-limitaciones)
8. [Trabajo futuro (extensión no implementada)](#8-trabajo-futuro-extensión-no-implementada)
9. [Autoría y fuentes](#9-autoría-y-fuentes)

---

## 1. Problema

Cada proyecto H2020 tiene uno o varios términos de **EuroSciVoc**, una taxonomía jerárquica de
hasta seis niveles. Siguiendo el enunciado, el problema se fija así:

- **Objetivo: nivel 2 de la jerarquía.** Cada código se sube por la jerarquía hasta su antepasado de
  nivel 2. Los códigos que no llegan a ese nivel se descartan.
- **Una etiqueta por proyecto:** el **primer** código del proyecto que tenga un nivel 2 válido.
- Los proyectos sin etiqueta válida se descartan. Se conservan **31.951 de 35.378 (90,31 %)**, que
  coincide con el punto de control del enunciado.
- Quedan **39 clases de nivel 2** y **6 de nivel 1**. El nivel 1 se usa como control (sección 6.5).

Es un problema **multiclase y muy desbalanceado**. Además la etiqueta es en parte arbitraria, porque
la mayoría de proyectos pertenece a varias áreas y nosotros solo damos por buena la primera.

## 2. Datos

| Fichero | Contenido |
|---|---|
| `projects.xlsx` (~35 MB) | 35.378 proyectos: `projectID`, `acronym`, `title`, `summary`, fechas, coste, contribución UE, países, `euroSciVocCode`, publicaciones y patentes. |
| `SciVocCodes.xlsx` | Para cada código EuroSciVoc, su ruta completa en la jerarquía (`full_path`). |

**Los datos no están en el repositorio** por su tamaño. Para reproducir los resultados:

1. Descarga los dos ficheros Excel que proporciona la asignatura (en Aula Global, como
   `H2020.zip`). Los datos originales proceden del portal de datos de la UE:
   <https://data.europa.eu/data/datasets/cordish2020projects>.
2. Crea una carpeta `H2020/` en la raíz del repositorio y coloca dentro `projects.xlsx` y
   `SciVocCodes.xlsx`. La ruta se puede cambiar en la variable `DATA_DIR` de la segunda celda del
   notebook (por ejemplo, para leerlos desde Google Drive en Colab).

## 3. Estructura del repositorio

```
proyecto-TD/
├── ProyectoTD.ipynb            # Notebook principal: todo el pipeline, de los datos a la evaluación
├── README.md                   # Este informe
├── requirements.txt            # Dependencias
├── docs/
│   └── explicacion_practica.md # Explicación divulgativa del proyecto
├── presentacion/
│   ├── ProyectoTD.pptx         # Diapositivas de la presentación (con notas del orador)
│   └── build_presentacion.py   # Genera el .pptx a partir de figures/ y results/
├── figures/                    # Figuras generadas por el notebook (usadas aquí y en la presentación)
├── results/
│   ├── results.csv             # Métricas de validación y test de todos los modelos
│   └── preds/                  # Predicciones de test de cada modelo (.npy)
├── H2020/                      # (no incluido) datos de entrada
└── artifacts/                  # (no incluido) ficheros intermedios: particiones, matrices, embeddings
```

## 4. Instalación y ejecución

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook ProyectoTD.ipynb      # o: jupyter nbconvert --to notebook --execute ProyectoTD.ipynb
```

- **Con GPU** (recomendado, por ejemplo Google Colab con una T4), el notebook se ejecuta entero,
  fine-tuning incluido, en aproximadamente 1-1,5 h.
- **Sin GPU**, todo funciona salvo el fine-tuning, que en CPU tardaría días. La variable
  `RUN_FINETUNE` se desactiva sola y la sección 9 carga las predicciones guardadas en
  `results/preds/` (obtenidas en Colab). Si no las encuentra, se salta esa sección y el resto
  continúa. Los embeddings de BERT congelado tardan entre 1 y 2 h en CPU, y se guardan en
  `artifacts/` para no tener que recalcularlos.
- Todas las partes aleatorias usan la semilla `SEED = 42`: la partición, Word2Vec (con
  `workers=1`), PyTorch y Hugging Face.

## 5. Metodología

### 5.1 Análisis exploratorio

Descripción de variables, tipos y valores nulos, distribución de las clases, longitud de los
resúmenes, proyectos por año y por país, términos más frecuentes, nube de palabras y palabras
características de algunas clases (sección 6.1).

### 5.2 Partición train / validación / test

Partición **estratificada** por la etiqueta de nivel 2, con `random_state=42`:

| Partición | Proyectos | % |
|---|---|---|
| Entrenamiento | 22.365 | 70 % |
| Validación | 4.793 | 15 % |
| Test | 4.793 | 15 % |

Todos los hiperparámetros se eligen con el **F1 macro en validación**. El test se usa **una sola vez**
por modelo, ya elegido. Todo lo que se aprende de los datos (vocabulario, IDF, Word2Vec y
escaladores) se ajusta **solo con train** y después se aplica a validación y test. Usamos una
partición fija de validación en lugar de validación cruzada por coste computacional (BERT y MLP).
Con 4.793 proyectos de validación la estimación es suficientemente estable.

### 5.3 Preprocesado (para TF-IDF y Word2Vec)

Con **spaCy** (`en_core_web_sm`, sin *parser* ni NER): tokenización, **lematización**, paso a
**minúsculas**, eliminación de **stopwords**, de tokens no alfabéticos (números y signos) y de tokens
de 2 letras o menos. Ejemplo:

> *"The incidence of paediatric onset Inflammatory Bowel Diseases (PIBD) has risen dramatically…"*
> → `incidence paediatric onset inflammatory bowel diseases pibd rise dramatically …`

Para los embeddings contextuales se usa el **texto original**, sin preprocesar.

### 5.4 Representaciones vectoriales

| Representación | Decisiones |
|---|---|
| **TF-IDF** | `TfidfVectorizer(min_df=5, max_df=0.5, sublinear_tf=True)`, solo unigramas. Se compararon en validación tres configuraciones: unigramas con min_df=5 (17.052 términos, F1 0,346), unigramas con min_df=2 (32.119, 0,345) y uni+bigramas con min_df=5 (111.268, 0,347). Como están empatadas, elegimos la más simple. `max_df=0.5` elimina el vocabulario de relleno del corpus (*project*, *research*). La matriz tiene un 0,63 % de casillas no nulas y se mantiene dispersa. |
| **Word2Vec** | **Entrenado con nuestro corpus** (solo resúmenes de train ya limpios): skip-gram, dimensión 200, ventana 5, `min_count=5`, 10 épocas, 22.855 palabras con vector. El vector del documento es la **media** de los vectores de sus palabras. Las **palabras OOV se ignoran** (2,6 % en train y alrededor del 3,5 % en val/test). Solo un documento de validación se queda sin ninguna palabra conocida, y le asignamos un vector de ceros. Después se aplica `StandardScaler` ajustado con train. Como comprobación, las palabras más cercanas a *cancer* son *malignancy*, *prostate*, *breast*, *colorectal* y *tumour*. |
| **BERT congelado** | `bert-base-uncased` como extractor de características, con los pesos fijos. Usamos **mean pooling** de la última capa, enmascarando el *padding* con la `attention_mask`, lo que da un vector de 768 dimensiones. Los resúmenes de más de **512 tokens se truncan**. Solo afecta al **0,09 %** (mediana de 367 tokens, máximo 838), así que no merece la pena trocearlos. Después se aplica `StandardScaler` ajustado con train. |

### 5.5 Modelos

| Modelo | Hiperparámetros buscados (en validación) |
|---|---|
| **Regresión logística** (scikit-learn) | `C` ∈ {0,01; 0,1; 1; 10; 100} × `class_weight` ∈ {None, balanced}: 10 combinaciones por representación. |
| **MLP en PyTorch** | `Linear → ReLU → Dropout → Linear`, Adam (lr 1e-3, weight decay 1e-4), batch 128, entropía cruzada. Búsqueda de capa oculta ∈ {256, 512} × dropout ∈ {0,2; 0,5}. **Early stopping** sobre el F1 macro de validación (paciencia 4, máximo 40 épocas), restaurando la mejor época. |
| **BERT con fine-tuning** (Hugging Face) | `bert-base-uncased` + capa de clasificación. Se reentrenan todos los pesos: lr 2e-5, 3 épocas, *warmup* del 10 %, weight decay 0,01, batch 16, fp16, máximo 512 tokens. Nos quedamos con la mejor época según el F1 macro de validación (`load_best_model_at_end`). Entrenado en una GPU T4 de Colab. |

### 5.6 Métricas y significación

- **Métrica principal: F1 macro**, la media del F1 de las 39 clases, todas con el mismo peso. La
  accuracy por sí sola no basta: con un desbalanceo de 404:1, un modelo puede ignorar las clases
  pequeñas y aun así tener buena accuracy. Damos también la accuracy y el **F1 por clase**.
- **Incertidumbre:** intervalo de confianza del 95 % del F1 macro en test por **bootstrap** (1.000
  remuestreos). Como referencia, una accuracy de alrededor de 0,6 con n = 4.793 tiene un IC95 de
  ±0,014.
- **Criterio para comparar modelos:** **bootstrap emparejado**, que remuestrea los mismos proyectos
  para los dos modelos. Una diferencia es significativa solo si su IC95 no contiene el 0. En la
  práctica esto exige diferencias de F1 macro de más de unos **0,02**.

## 6. Resultados

### 6.1 Análisis exploratorio

![Distribución de clases](figures/class_distribution.png)

- **Desbalanceo extremo.** La clase mayor, *biological sciences*, tiene 3.462 proyectos y la menor,
  *other medical sciences*, solo 9, con apenas 6 en train. A nivel 1 domina *natural sciences*.
- **Baseline de clase mayoritaria:** accuracy 0,108 y **F1 macro 0,005** a nivel 2. A nivel 1, accuracy
  0,392 y F1 macro 0,094.
- **Nulos:** solo en `masterCall` (58 %), `publicationID` (50 %), `patentID` (97 %) y 11 fechas. El
  texto y la etiqueta están completos.

| Longitud de los resúmenes | Proyectos por año | Proyectos por país coordinador |
|---|---|---|
| ![](figures/summary_length.png) | ![](figures/projects_per_year.png) | ![](figures/projects_per_country.png) |

- Los resúmenes tienen **265 palabras de media** (mediana 276; la mitad central está entre 257 y
  289). La distribución es muy estrecha y cae de golpe por encima de unas 300 palabras, lo que apunta
  a un límite de longitud en el formulario de solicitud.
- La mayoría de proyectos empieza entre 2015 y 2021. Hay 57 países coordinadores, y los que más
  coordinan son Reino Unido (5.024), España (3.926), Alemania, Francia e Italia.

![Nube de palabras](figures/wordcloud.png)

Las palabras más frecuentes (*project*, *new*, *research*, *data*…) son de relleno, y eso justifica
el `max_df=0.5` de TF-IDF. Por clase sí aparecen términos característicos: *cell*, *dna* y *molecular*
en biología; *software* y *systems* en informática; *legal* y *rights* en derecho.

### 6.2 Validación de hiperparámetros

![Curvas de validación de la regresión logística](figures/logreg_validation_curves.png)

Hiperparámetros elegidos: TF-IDF con C = 10 y `balanced`, BERT congelado con C = 0,01 y `balanced`, y
Word2Vec con C = 1 y `None`. En TF-IDF y BERT, `class_weight="balanced"` mejora el F1 macro, que es lo
esperable al dar más peso a las clases pequeñas. TF-IDF prefiere poca regularización, porque sus
dimensiones son palabras con significado, y BERT congelado, mucha, porque sus 768 dimensiones son
densas y redundantes. En TF-IDF la elección importa mucho: con mucha regularización y sin
`balanced`, el modelo ignora las clases pequeñas y el F1 macro cae a 0,04. En Word2Vec y BERT las
curvas son casi planas (entre 0,25 y 0,30), lo que indica que el límite está en la representación y
no en el ajuste del clasificador.

![Curvas de aprendizaje del MLP](figures/mlp_learning_curves.png)

En el MLP, la pérdida de train sigue bajando mientras el F1 de validación se estanca a las pocas
épocas. El *early stopping* corta ahí, antes de que el modelo sobreajuste.

### 6.3 Comparación de representaciones y modelos (nivel 2)

Ordenados por F1 macro en **validación**, que es el criterio con el que se elige el mejor modelo:

| Modelo | F1 macro val | Accuracy test | **F1 macro test** | IC 95 % (test) |
|---|---|---|---|---|
| **LogReg + TF-IDF** | 0,391 | 0,500 | **0,383** | [0,360; 0,408] |
| BERT fine-tuning ¹ | 0,360 | 0,581 | 0,369 | [0,353; 0,392] |
| MLP + TF-IDF | 0,351 | 0,489 | 0,331 | [0,313; 0,356] |
| MLP + Word2Vec | 0,315 | 0,473 | 0,321 | [0,301; 0,345] |
| MLP + BERT congelado | 0,307 | 0,441 | 0,294 | [0,275; 0,316] |
| LogReg + BERT congelado | 0,304 | 0,391 | 0,296 | [0,281; 0,312] |
| LogReg + Word2Vec | 0,298 | 0,452 | 0,297 | [0,281; 0,318] |
| Clase mayoritaria (baseline) | 0,005 | 0,108 | 0,005 | [0,005; 0,005] |

¹ Ejecutado en una GPU T4 de Google Colab. En la ejecución local sin GPU el notebook carga sus
predicciones guardadas (`results/preds/L2_finetuned_bert*.npy`). Curva por época en validación (F1
macro): 0,273 → 0,332 → **0,360**, y se conserva la época 3.

![Comparación de modelos](figures/model_comparison.png)

**¿Qué diferencias son reales?** Bootstrap emparejado del mejor modelo (LogReg + TF-IDF) frente a
cada uno de los demás (diferencia de F1 macro en test, IC 95 %):

| LogReg + TF-IDF frente a… | Diferencia | IC 95 % | ¿Significativa? |
|---|---|---|---|
| BERT fine-tuning | +0,013 | [−0,011; +0,036] | **No** |
| MLP + TF-IDF | +0,051 | [+0,034; +0,069] | Sí |
| MLP + Word2Vec | +0,062 | [+0,041; +0,084] | Sí |
| LogReg + Word2Vec | +0,086 | [+0,065; +0,108] | Sí |
| LogReg + BERT congelado | +0,089 | [+0,067; +0,111] | Sí |
| MLP + BERT congelado | +0,090 | [+0,065; +0,116] | Sí |

**Lectura:**

- **Todos los modelos superan con mucho la baseline** (0,005), pero el F1 macro se queda entre 0,29 y
  0,38. No es un mal resultado, como se ve en la sección 6.4: buena parte del techo se debe a la
  etiqueta.
- **LogReg + TF-IDF y BERT con fine-tuning están empatados.** Su diferencia (+0,013) cae dentro del
  intervalo. El fine-tuning tiene bastante más **accuracy** (0,581 frente a 0,500), es decir, acierta
  más proyectos de las clases grandes, pero eso no se traduce en mejor F1 macro: no mejora en las
  clases pequeñas. Un modelo lineal que se entrena en minutos en CPU empata con uno que necesita una GPU durante unos
  40 minutos.
- **TF-IDF es la mejor representación** con los dos clasificadores, y con diferencias significativas
  (más de 0,05). Word2Vec y BERT congelado quedan empatados entre sí (≈0,29-0,32). Para asignar un
  área, los **términos técnicos concretos** son la mejor pista. TF-IDF los conserva intactos, mientras
  que promediar embeddings (Word2Vec, mean pooling de BERT) los diluye entre el vocabulario general del
  resumen. BERT congelado, además, no se ha entrenado para esta tarea, y el salto de 0,296 a 0,369 al
  hacer fine-tuning lo confirma.
- **El MLP no mejora a la regresión logística**, y sobre TF-IDF es incluso peor: con 22.000
  ejemplos y 17.000 dimensiones, el modelo lineal ya está bien regularizado y la capa oculta solo
  añade varianza.

### 6.4 Resultados por clase, matriz de confusión y análisis de errores

**F1 por clase (LogReg + TF-IDF, test).** Hay una gran dispersión entre clases:

| Peores clases | F1 | n test | | Mejores clases | F1 | n test |
|---|---|---|---|---|---|---|
| environmental biotechnology | 0,00 | 5 | | physical sciences | 0,59 | 392 |
| other medical sciences | 0,00 | 1 | | philosophy, ethics and religion | 0,59 | 35 |
| media and communications | 0,00 | 6 | | biological sciences | 0,58 | 519 |
| veterinary sciences | 0,00 | 4 | | clinical medicine | 0,58 | 283 |
| other humanities | 0,12 | 9 | | medical biotechnology | 0,56 | 106 |
| chemical engineering | 0,17 | 20 | | environmental engineering | 0,55 | 304 |
| medical engineering | 0,21 | 19 | | social geography | 0,55 | 172 |

![F1 por clase frente a tamaño](figures/f1_vs_class_size.png)

- **Las clases con menos de unos 20 proyectos de test son las que fallan**, y su F1 tiene además un
  error enorme (con 1-6 ejemplos, un solo acierto cambia el F1 de 0 a 0,3). Esas clases pesan 1/39
  cada una en el F1 macro, y explican buena parte de la distancia entre accuracy y F1 macro.
- El tamaño no lo explica todo. *health sciences* tiene 92 proyectos de test y solo F1 = 0,28,
  porque se solapa con *clinical medicine* y *basic medicine*. Lo mismo ocurre con categorías "cajón"
  como *other engineering and technologies*. En cambio *philosophy, ethics and religion*, con 35, tiene
  0,59 porque su vocabulario es muy distintivo.

![Matriz de confusión](figures/confusion_matrix.png)

La matriz está normalizada por filas y ordenada por categoría de nivel 1, de modo que las clases
hermanas forman bloques sobre la diagonal.

**¿Dónde fallan los modelos?** Medimos dos cosas sobre los errores de test:

| Modelo | Errores | Entre hermanas (mismo nivel 1) | La predicción es **otra etiqueta del proyecto** | Accuracy estricta → «relajada» |
|---|---|---|---|---|
| **LogReg + TF-IDF** | 2.395 (50,0 %) | 34,9 % | **49,7 %** | 50,0 % → **74,9 %** |
| BERT fine-tuning | 2.009 (41,9 %) | 34,6 % | **54,8 %** | 58,1 % → **81,0 %** |
| MLP + TF-IDF | 2.450 (51,1 %) | 34,9 % | 46,3 % | 48,9 % → 72,6 % |
| LogReg + BERT congelado | 2.917 (60,9 %) | 35,6 % | 38,8 % | 39,1 % → 62,8 % |
| *Referencia al azar* | | *21,6 %* | | |

- **La mitad de los errores no son errores de verdad.** En el 50-55 % de los fallos de los mejores
  modelos, la clase predicha es **otra de las categorías de nivel 2 que el proyecto también tiene**,
  pero que no es la primera. Si se acepta cualquiera de las etiquetas del proyecto, la accuracy de
  LogReg + TF-IDF sube del 50 % al 75 %, y la del fine-tuning, del 58 % al 81 %. Este es el número
  más importante del trabajo: **gran parte del error se debe a la ambigüedad de la etiqueta y no a un
  fallo del modelo**, como anticipaba el enunciado.
- **Los mejores modelos son también los que más se "equivocan bien"**, con un porcentaje mayor de
  errores que son otra etiqueta válida. Los modelos malos (BERT congelado) tienen más errores
  "genuinos".
- **Confusiones entre hermanas.** Alrededor del 35 % de los errores ocurre dentro de la misma rama de
  nivel 1, frente al 21,6 % que saldría si el modelo se equivocase al azar (proporcional al tamaño de
  las clases). Los errores están estructurados por la taxonomía.
- Las **confusiones más frecuentes** son razonables: *biological sciences* → *basic medicine* (43) y
  → *clinical medicine* (37), *basic medicine* ↔ *clinical medicine*, *computer and information
  sciences* ↔ *electrical engineering* (36 y 34) y *chemical sciences* → *physical sciences*. Varias de
  ellas cruzan ramas de nivel 1 (biología es *natural sciences* y medicina es *medical and health
  sciences*, por ejemplo) aunque temáticamente son áreas vecinas. Es decir, la taxonomía no siempre
  pone juntas a las áreas que se parecen en el texto.

### 6.5 Nivel 1 de la jerarquía (6 clases)

Repetimos **la mejor configuración (LogReg + TF-IDF)** y, para poder comparar el orden de las
representaciones, también el resto de combinaciones, con las 6 clases de nivel 1 y el mismo protocolo
(los hiperparámetros se vuelven a elegir en validación). El fine-tuning a nivel 1 no se repitió
(`RUN_FT_L1 = False`) porque no es la mejor configuración y cuesta otros 40 min de GPU.

| Modelo | F1 macro val | Accuracy test | **F1 macro test** | IC 95 % (test) |
|---|---|---|---|---|
| **LogReg + TF-IDF** | 0,616 | 0,661 | **0,618** | [0,600; 0,635] |
| MLP + TF-IDF | 0,601 | 0,662 | 0,600 | [0,578; 0,622] |
| MLP + Word2Vec | 0,600 | 0,668 | 0,601 | [0,579; 0,622] |
| MLP + BERT congelado | 0,581 | 0,651 | 0,583 | [0,562; 0,604] |
| LogReg + Word2Vec | 0,571 | 0,654 | 0,578 | [0,555; 0,598] |
| LogReg + BERT congelado | 0,572 | 0,644 | 0,572 | [0,549; 0,594] |
| Clase mayoritaria (baseline) | 0,094 | 0,392 | 0,094 | [0,091; 0,096] |

![Nivel 1 frente a nivel 2](figures/l1_vs_l2.png)

| Ranking de representaciones | Nivel 2 (39 clases) | Nivel 1 (6 clases) |
|---|---|---|
| Regresión logística | TF-IDF > Word2Vec ≈ BERT | TF-IDF > Word2Vec ≈ BERT |
| MLP | TF-IDF > Word2Vec > BERT | Word2Vec ≈ TF-IDF > BERT |

- **El F1 macro sube de 0,38 a 0,62** al pasar a 6 clases, y la baseline también sube, de 0,005 a 0,094.
- **¿Cambia el ranking?** Con regresión logística, no: TF-IDF sigue siendo la mejor representación.
  Con el MLP, Word2Vec (0,601) pasa por delante de TF-IDF (0,600), pero la diferencia es de 0,001,
  muy por debajo de la incertidumbre (±0,02), así que **no lo interpretamos como un cambio de orden**.
- Lo que sí cambia es la **distancia**. A nivel 2, TF-IDF saca 0,05-0,09 de ventaja; a nivel 1, las
  representaciones densas se quedan a 0,02-0,05. Distinguir 6 grandes ramas depende del tema general
  del texto, que los embeddings promediados captan bien. Distinguir 39 áreas finas exige el detalle
  léxico que conserva TF-IDF.
- En la matriz de confusión de nivel 1 (en el notebook), *humanities* (0,83) y *medical and health
  sciences* (0,81) son las ramas más fáciles. *natural sciences* (0,59) es la más difícil: se confunde
  con *engineering and technology* (0,14) y con medicina (0,12).

## 7. Conclusiones y limitaciones

**Conclusiones**

1. **Lo simple funciona.** Una regresión logística sobre TF-IDF (F1 macro 0,383) es la mejor
   configuración según validación, y está **estadísticamente empatada** con un BERT ajustado con
   fine-tuning (0,369), que cuesta órdenes de magnitud más de cómputo.
2. **El léxico manda en la clasificación fina.** TF-IDF supera de forma significativa a Word2Vec y a
   BERT congelado a nivel 2. Con 6 clases la ventaja se reduce y el orden se mantiene (o empata).
3. **El techo está en la etiqueta, no en el modelo.** Alrededor de la mitad de los errores de los
   mejores modelos predice otra categoría que el proyecto también tiene. Si se acepta cualquiera de
   sus etiquetas, la accuracy pasa del 50 % al 75 % (del 58 % al 81 % con fine-tuning). Los errores
   restantes se concentran entre áreas hermanas o vecinas.
4. **Las clases pequeñas son el punto débil.** Las clases con menos de unos 20 ejemplos de test tienen
   F1 cercano a 0 y son las que más bajan el F1 macro.

**Limitaciones**

- **Una sola partición** de validación y test, sin validación cruzada ni varias semillas, en
  particular para el fine-tuning y el MLP. Las diferencias por debajo de unos 0,02 de F1 macro no son
  interpretables.
- **Las clases diminutas** (1-6 ejemplos de test) tienen un F1 muy ruidoso, y con ello también el F1
  macro.
- **Etiqueta parcialmente circular.** Según el enunciado, los términos EuroSciVoc se sugirieron con
  herramientas de PLN sobre las propias descripciones (y después se validaron). Parte del acierto
  podría deberse a cómo se generaron las etiquetas. No lo hemos cuantificado.
- **Simplificación a una etiqueta.** Escoger "la primera" es arbitrario y penaliza al modelo por
  respuestas razonables.
- La búsqueda de hiperparámetros es **moderada** (rejillas pequeñas) y **no se ha explorado** otro
  modelo contextual distinto de `bert-base-uncased`.
- El fine-tuning se ejecutó en Colab (GPU) y el resto del notebook se volvió a ejecutar en CPU. Los
  modelos de PyTorch (MLP) pueden variar ligeramente entre CPU y GPU aunque la semilla sea la misma.

## 8. Trabajo futuro (extensión no implementada)

La **extensión** de la sección 5 del enunciado **no se ha implementado** en este repositorio. Estas
serían las líneas naturales para continuar:

- **Clasificación multietiqueta.** Recuperar todos los códigos de cada proyecto (sigmoide + BCE,
  umbral por clase, *subset accuracy* y F1 micro/macro). Es la respuesta directa a la ambigüedad
  medida en la sección 6.4.
- **Clasificación jerárquica.** Predecir primero el nivel 1 y después el nivel 2 condicionado a él, y
  compararla con el clasificador plano.
- **Zero-shot y few-shot con un LLM** servido localmente (Qwen, Mistral, Gemma), evaluado sobre un
  subconjunto del test, o con el *pipeline* NLI `zero-shot-classification` de Hugging Face.
- **¿Qué aporta el texto?** Comparar un clasificador que use solo metadatos (coste, contribución,
  duración, país, número de países) con el de texto y con uno que combine ambos.
- **Otros modelos contextuales**, como SciBERT, especializado en texto científico.

## 9. Autoría y fuentes

- Datos: CORDIS, portal de datos abiertos de la UE, a través del material de la asignatura.
- El pipeline de preprocesado con spaCy y el esquema de TF-IDF y Word2Vec parten de los ejemplos
  del Apéndice A del enunciado de la práctica.
- Librerías: pandas, scikit-learn, spaCy, Gensim, PyTorch, Hugging Face Transformers/Datasets,
  matplotlib, wordcloud.
- Modelo preentrenado: [`bert-base-uncased`](https://huggingface.co/bert-base-uncased) (Devlin et al., 2019).
- Para organizar el código, la documentación y la presentación se ha usado un asistente de IA
  (Claude). Todos los resultados se han obtenido ejecutando el notebook.
