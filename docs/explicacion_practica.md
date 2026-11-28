# Qué hace esta práctica, explicado paso a paso

Este documento explica la práctica sin dar por supuesto que se conocen las técnicas. El informe
técnico, con todas las tablas y figuras, está en el [README](../README.md), y el código en
[`ProyectoTD.ipynb`](../ProyectoTD.ipynb).

---

## 1. La pregunta que intentamos responder

La Comisión Europea financió más de 35.000 proyectos de investigación dentro del programa
**Horizonte 2020 (H2020)**. Cada proyecto tiene un **resumen** escrito en inglés y una o varias
**categorías temáticas** asignadas por CORDIS, el servicio que publica estos datos.

La pregunta es:

> **¿Puede un ordenador leer el resumen de un proyecto y adivinar a qué área científica pertenece?**

Esto es un problema de **clasificación de textos**: la entrada es un texto y la salida es una
categoría elegida de una lista cerrada. Como la lista tiene muchas categorías, se habla de
clasificación **multiclase**.

## 2. Los datos

Usamos dos ficheros Excel:

| Fichero | Qué contiene |
|---|---|
| `projects.xlsx` | Una fila por proyecto (35.378 en total): título, resumen, fechas, coste, país coordinador, códigos temáticos, etc. |
| `SciVocCodes.xlsx` | El "diccionario" de códigos temáticos: para cada código, su ruta dentro de la jerarquía. |

### La jerarquía EuroSciVoc

Las categorías forman un árbol, como las carpetas de un ordenador. Por ejemplo:

```
natural sciences                      ← nivel 1 (6 ramas usadas en estos datos)
└── physical sciences                 ← nivel 2 (39 categorías usadas en estos datos)
    └── optics                        ← nivel 3
        └── laser physics             ← nivel 4 ...
```

Un proyecto puede tener varios códigos, y cada código puede estar en un nivel distinto del árbol.

## 3. Cómo construimos la "respuesta correcta" (la etiqueta)

Para que todos los grupos de la asignatura resuelvan el mismo problema, el enunciado fija dos reglas:

1. **Predecimos el nivel 2** del árbol. Cada código se "sube" por el árbol hasta su antepasado de
   nivel 2. Por ejemplo, *laser physics* pasa a ser *physical sciences*.
2. **Una sola etiqueta por proyecto**: nos quedamos con el **primer** código del proyecto que llegue
   al nivel 2.

Los proyectos que no tienen ningún código válido se descartan. Quedan **31.951 de 35.378 (90,31 %)**,
que es justo la cifra de control que da el enunciado. Resultan **39 categorías** de nivel 2 y
**6** de nivel 1.

**Ojo: esto simplifica la realidad.** Muchos proyectos pertenecen de verdad a varias áreas, por
ejemplo uno de IA aplicada a la medicina. Al quedarnos solo con la primera, a veces el modelo
"falla" cuando en realidad ha elegido otra área correcta del mismo proyecto. Esto lo medimos más
adelante.

## 4. Primer vistazo a los datos (análisis exploratorio)

Antes de entrenar nada miramos los datos:

- **Clases muy desequilibradas.** La categoría más grande (*biological sciences*) tiene unos 3.500
  proyectos, y la más pequeña (*other medical sciences*), solo 9.
- **Longitud de los resúmenes:** unas 265 palabras de media (mediana 276).
- **Por año y por país:** casi todos los proyectos empiezan entre 2015 y 2021, y los países que más
  coordinan son Reino Unido, España, Alemania, Francia e Italia.
- **Palabras más frecuentes y nube de palabras**, y las palabras típicas de algunas categorías
  (por ejemplo, *cell*, *protein* en biología; *data*, *system* en informática).

### La referencia mínima (baseline)

Un "clasificador tonto" que siempre responde la categoría más frecuente acierta el **10,8 %** de las
veces a nivel 2, pero su **F1 macro** (explicado en la sección 7) es casi **0**. Cualquier modelo
útil tiene que superar esto con claridad.

## 5. Separar los datos: entrenar, ajustar y examinar

Dividimos los proyectos al azar en tres grupos, manteniendo la proporción de cada categoría:

| Grupo | Proyectos | Para qué sirve |
|---|---|---|
| **Entrenamiento** (70 %) | 22.365 | El modelo aprende aquí. |
| **Validación** (15 %) | 4.793 | Para elegir los ajustes del modelo (hiperparámetros). |
| **Test** (15 %) | 4.793 | El "examen final". Solo se usa una vez, al final. |

La regla de oro es que **nada del test se usa para tomar decisiones**. Si se usara, los resultados
saldrían mejores de lo que son en realidad. Por la misma razón, todo lo que se "aprende" de los
datos (el vocabulario, los pesos de las palabras, los embeddings, los escaladores) se calcula
**solo con el grupo de entrenamiento**.

Usamos una **semilla fija** (`42`) para que cualquiera obtenga exactamente la misma partición.

## 6. Convertir texto en números (representaciones)

Los modelos no entienden palabras, solo números. Probamos tres formas de convertir cada resumen en
un vector de números.

### 6.1 TF-IDF: contar palabras con inteligencia

1. **Limpieza del texto** con spaCy: pasamos todo a minúsculas, quitamos signos, números y palabras
   vacías (*the*, *of*...), y reducimos cada palabra a su forma base (*networks* → *network*,
   lematización).
2. Cada resumen se convierte en un vector con una posición por palabra del vocabulario. El valor es
   alto si la palabra aparece mucho **en ese resumen** pero poco **en el resto** (así se premian
   las palabras distintivas, como *photovoltaic*, y se penalizan las que salen en todas partes,
   como *project*).
3. Quitamos las palabras que salen en menos de 5 resúmenes (erratas) o en más de la mitad (relleno).

### 6.2 Word2Vec: palabras como puntos en un mapa

Word2Vec aprende un vector de 200 números por palabra, de forma que las palabras que aparecen en
contextos parecidos quedan cerca. Lo **entrenamos con nuestros propios resúmenes** y funciona: las
palabras más cercanas a *cancer* son *tumour*, *breast*, *prostate*...

El vector de un resumen es la **media** de los vectores de sus palabras. Las palabras que el modelo
no conoce se ignoran (son solo un 3 % y casi ningún resumen se queda vacío).

### 6.3 BERT congelado: un modelo de lenguaje que "lee" la frase entera

BERT es una red neuronal ya entrenada por Google con muchísimo texto. A diferencia de Word2Vec,
entiende cada palabra **en su contexto**. Le pasamos el resumen original (sin limpiar), cogemos el
vector que produce para cada trozo de palabra y hacemos la media (*mean pooling*). Así obtenemos 768
números por resumen. BERT solo admite 512 trozos de palabra, así que los textos más largos se
recortan, pero eso solo afecta al 0,09 % de los resúmenes.

Aquí BERT está **congelado**: lo usamos tal cual, sin modificarlo.

## 7. Los modelos que clasifican

Con cada una de las tres representaciones entrenamos dos tipos de modelo:

- **Regresión logística** (scikit-learn): un modelo lineal sencillo y robusto. Ajustamos la
  regularización `C` y si las clases pequeñas reciben más peso (`class_weight`).
- **Red neuronal (MLP)** en PyTorch: una capa oculta, con *dropout* contra el sobreajuste y
  *early stopping*, es decir, para cuando deja de mejorar en validación. Ajustamos el tamaño de la
  capa y el dropout.

Además, hacemos **fine-tuning de BERT** con Hugging Face. Esta vez **sí se reentrenan** los pesos de
BERT para nuestra tarea. Necesita una GPU, así que se ejecutó en Google Colab.

### ¿Cómo medimos si un modelo es bueno?

- **Accuracy:** el porcentaje de aciertos. Engaña cuando hay clases desequilibradas.
- **F1 macro:** se calcula una nota (F1) para **cada** categoría y se hace la media, de modo que las
  39 cuentan igual. Es nuestra métrica principal.
- **Intervalo de confianza del 95 %** por *bootstrap*: repetimos el cálculo 1.000 veces sobre
  remuestreos del test para ver cuánto "baila" la nota. Si dos modelos se diferencian menos de lo
  que baila la nota, **no podemos decir que uno sea mejor**.

## 8. Qué sale

| Modelo | F1 macro en test (nivel 2) |
|---|---|
| Regresión logística + TF-IDF | **0,38** |
| BERT con fine-tuning (Colab) | 0,37 |
| MLP + TF-IDF | 0,33 |
| MLP + Word2Vec | 0,32 |
| Regresión logística + Word2Vec | 0,30 |
| Regresión logística + BERT congelado | 0,30 |
| MLP + BERT congelado | 0,29 |
| Siempre la clase mayoritaria | 0,005 |

*(Las cifras exactas y sus intervalos de confianza están en el README.)*

**Lecturas principales:**

1. **El modelo más sencillo empata con el más caro.** La regresión logística con TF-IDF y BERT con
   fine-tuning no se distinguen estadísticamente. El fine-tuning acierta más proyectos (más
   accuracy: 58 % frente a 50 %), pero no mejora en las categorías pequeñas.
2. **TF-IDF gana a Word2Vec y a BERT congelado.** Para decidir el área de un proyecto, las palabras
   técnicas concretas (*photovoltaic*, *neuron*...) son la mejor pista, y TF-IDF las conserva tal cual.
3. **Las categorías pequeñas son las difíciles.** Las que tienen pocos ejemplos tienen F1 bajo.
4. **Muchos errores no son errores de verdad:**
   - Alrededor de un **35 %** de los errores se dan entre categorías "hermanas", es decir, de la
     misma rama de nivel 1. Por azar sería un 22 %.
   - Alrededor de la **mitad** de los errores predicen **otra categoría que el proyecto también
     tiene**. Si se cuenta como acierto cualquiera de las categorías del proyecto, la regresión
     logística pasa del 50 % al 75 % de aciertos.
5. **Con 6 categorías (nivel 1) todo sube** (F1 macro ≈ 0,62), y TF-IDF sigue siendo la mejor
   representación con la regresión logística.

## 9. Conclusiones en una frase

> Un modelo lineal sobre TF-IDF clasifica los proyectos H2020 tan bien como un BERT ajustado, y
> buena parte de lo que parece error se explica porque los proyectos pertenecen a varias áreas a la
> vez y nosotros solo damos por buena una.

## 10. La extensión: predecir todas las áreas de un proyecto

El enunciado propone una **extensión** opcional. Elegimos la **clasificación multietiqueta**: en lugar
de una sola área por proyecto, el modelo predice **todas** las áreas a las que pertenece. Así se ataca
directamente el problema de la sección 8: la mitad de los "errores" eran otra área correcta.

- Un proyecto tiene de media **2,2 áreas**, y solo el **32 %** tiene una sola.
- Cada modelo da ahora una probabilidad para cada una de las 39 áreas, y se predice un área cuando su
  probabilidad supera un **umbral** elegido en el grupo de validación.
- Con el mismo modelo sencillo (regresión logística + TF-IDF), el F1 macro medido frente a todas las
  áreas del proyecto pasa de **0,38** (una etiqueta) a **0,57** (varias), y el área más probable es
  correcta en el **81 %** de los proyectos.
- TF-IDF vuelve a ser la mejor representación. El BERT con fine-tuning acierta más a menudo el
  conjunto exacto de áreas que cualquier otro modelo, pero falla más en las áreas pequeñas.

El cuaderno es [`extension/Extension_Multilabel.ipynb`](../extension/Extension_Multilabel.ipynb) y los
detalles están en la sección 7 del README.

## 11. Trabajo futuro

- **Entrenar más tiempo el BERT multietiqueta**, dando más peso a las áreas poco frecuentes.
- **Clasificación jerárquica:** predecir primero el nivel 1 y después el nivel 2 dentro de esa rama.
- **Zero-shot con un LLM:** pedir a un modelo de lenguaje que clasifique sin entrenarlo.
- **Metadatos frente a texto:** ver cuánto se puede adivinar solo con el coste, el país o la duración.
- **Otros modelos contextuales**, como SciBERT, especializado en textos científicos.
