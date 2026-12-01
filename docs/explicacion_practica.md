# Qué hace esta práctica, explicado paso a paso

Este documento explica la práctica sin dar por supuesto que se conocen las técnicas: qué se hace en
cada parte, por qué se hace así, qué muestra cada figura y qué significan los resultados. El informe
técnico (en inglés) está en el [README](../README.md); el código, en
[`ProyectoTD.ipynb`](../ProyectoTD.ipynb) y, para la extensión, en
[`extension/Extension_Multilabel.ipynb`](../extension/Extension_Multilabel.ipynb).

> Las figuras se generan con los cuadernos y tienen los textos en inglés. Debajo de cada una se explica
> cómo leerla.

---

## 1. La pregunta que intentamos responder

La Comisión Europea financió más de 35.000 proyectos de investigación dentro del programa
**Horizonte 2020 (H2020)**. Cada proyecto tiene un **resumen** escrito en inglés y una o varias
**categorías temáticas** asignadas por CORDIS, el servicio que publica estos datos.

La pregunta es:

> **¿Puede un ordenador leer el resumen de un proyecto y adivinar a qué área científica pertenece?**

Esto es un problema de **clasificación de textos**: la entrada es un texto y la salida es una
categoría elegida de una lista cerrada. Como la lista tiene muchas categorías (39), se habla de
clasificación **multiclase**. Es un problema de **aprendizaje supervisado**: el modelo aprende a partir
de muchos ejemplos de los que ya conocemos la respuesta correcta, y después lo evaluamos con ejemplos
que no ha visto nunca.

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
En el Excel, la columna `euroSciVocCode` guarda la lista de códigos de cada proyecto, por ejemplo
`[155, 325, 137]`, y `SciVocCodes.xlsx` traduce cada número a su ruta en el árbol.

## 3. Cómo construimos la "respuesta correcta" (la etiqueta)

**Qué se hace.** Para que todos los grupos de la asignatura resuelvan el mismo problema, el enunciado
fija dos reglas:

1. **Predecimos el nivel 2** del árbol. Cada código se "sube" por el árbol hasta su antepasado de
   nivel 2. Por ejemplo, *laser physics* pasa a ser *physical sciences*.
2. **Una sola etiqueta por proyecto**: nos quedamos con el **primer** código del proyecto que llegue
   al nivel 2.

Los proyectos sin ningún código válido se descartan. Quedan **31.951 de 35.378 (90,31 %)**, que es
justo la cifra de control que da el enunciado: eso confirma que la etiqueta está bien construida.
Resultan **39 categorías** de nivel 2 y **6** de nivel 1. El nivel 1 se guarda aparte para repetir el
experimento con un problema más fácil (sección 10).

**Por qué importa.** Esta regla simplifica la realidad. Muchos proyectos pertenecen de verdad a
varias áreas, por ejemplo uno de inteligencia artificial aplicada a la medicina. Al quedarnos solo
con la primera, a veces el modelo "falla" cuando en realidad ha elegido otra área correcta del mismo
proyecto. Esto lo medimos en la sección 9 y es justo lo que motiva la extensión (sección 12).

## 4. Primer vistazo a los datos (análisis exploratorio)

Antes de entrenar nada miramos los datos para entender qué problema tenemos delante.

### 4.1 Cuántos proyectos hay de cada categoría

![Distribución de clases](../figures/class_distribution.png)

**Cómo leerla.** A la izquierda, una barra por cada una de las 39 categorías de nivel 2 con el número
de proyectos; a la derecha, lo mismo para las 6 ramas de nivel 1.

**Qué significa.** Las clases están **muy desequilibradas**: la más grande, *biological sciences*,
tiene 3.462 proyectos y la más pequeña, *other medical sciences*, solo 9 (6 en entrenamiento). En el
conjunto de entrenamiento la mayor es **404 veces** más grande que la menor. Esto tiene dos
consecuencias:

- Un modelo puede "hacer trampa" ignorando las clases pequeñas y aun así acertar mucho, porque casi
  todos los proyectos son de clases grandes. Por eso no basta con mirar el porcentaje de aciertos
  (sección 7.3).
- Con tan pocos ejemplos, las clases pequeñas van a ser difíciles de aprender.

### 4.2 Longitud de los resúmenes, años y países

| Longitud del resumen | Proyectos por año | Proyectos por país coordinador |
|---|---|---|
| ![](../figures/summary_length.png) | ![](../figures/projects_per_year.png) | ![](../figures/projects_per_country.png) |

- **Longitud (izquierda).** Histograma del número de palabras de cada resumen. Los resúmenes tienen
  unas **265 palabras de media** (mediana 276) y casi todos están entre 250 y 300: la distribución es
  muy estrecha y cae de golpe por encima de unas 300 palabras, lo que apunta a un límite de longitud
  en el formulario. Esto es útil para BERT, que solo acepta textos de hasta 512 "trozos de palabra":
  casi ningún resumen se pasa.
- **Años (centro).** Casi todos los proyectos empiezan entre 2015 y 2021, que es la vida del
  programa H2020.
- **Países (derecha).** Hay 57 países coordinadores; los que más coordinan son Reino Unido (5.024),
  España (3.926), Alemania, Francia e Italia.

### 4.3 Qué palabras aparecen

![Nube de palabras](../figures/wordcloud.png)

**Cómo leerla.** Cuanto más grande es una palabra, más veces aparece en los resúmenes.

**Qué significa.** Las palabras más frecuentes (*project*, *new*, *research*, *data*...) son de
**relleno**: salen en casi todos los proyectos y no ayudan a distinguir un área de otra. Por eso, al
construir TF-IDF (sección 6.1), eliminamos las palabras que aparecen en más de la mitad de los
resúmenes. En cambio, si miramos categoría por categoría, sí aparecen palabras características:
*cell*, *dna* y *molecular* en biología; *software* y *systems* en informática; *legal* y *rights* en
derecho. Esas palabras técnicas son las que permiten clasificar.

### 4.4 La referencia mínima (baseline)

Un "clasificador tonto" que siempre responde la categoría más frecuente acierta el **10,8 %** de las
veces a nivel 2, pero su **F1 macro** (sección 7.3) es **0,005**, prácticamente cero, porque solo
acierta en una de las 39 clases. Cualquier modelo útil tiene que superar esto con claridad.

## 5. Separar los datos: entrenar, ajustar y examinar

**Qué se hace.** Dividimos los proyectos al azar en tres grupos, manteniendo en cada uno la misma
proporción de cada categoría (partición **estratificada**):

| Grupo | Proyectos | Para qué sirve |
|---|---|---|
| **Entrenamiento** (70 %) | 22.365 | El modelo aprende aquí. |
| **Validación** (15 %) | 4.793 | Para elegir los ajustes del modelo (hiperparámetros). |
| **Test** (15 %) | 4.793 | El "examen final". Solo se usa una vez, al final. |

**Por qué.** La regla de oro es que **nada del test se usa para tomar decisiones**. Es como un examen:
si el alumno ve las preguntas antes, la nota ya no mide lo que sabe. Si eligiéramos los ajustes
mirando el test, los resultados saldrían mejores de lo que son en realidad. Por la misma razón, todo
lo que se "aprende" de los datos (el vocabulario, los pesos de las palabras, los embeddings, los
escaladores) se calcula **solo con el grupo de entrenamiento** y después se aplica a los otros dos.

Usamos una **semilla fija** (`42`) para que cualquiera obtenga exactamente la misma partición y los
mismos resultados.

## 6. Convertir texto en números (representaciones)

Los modelos no entienden palabras, solo números. Hay que convertir cada resumen en un **vector**, una
lista de números que lo describa. Probamos tres formas de hacerlo, de más sencilla a más sofisticada.

### 6.1 TF-IDF: contar palabras con inteligencia

1. **Limpieza del texto** con spaCy: pasamos todo a minúsculas, quitamos signos, números y palabras
   vacías (*the*, *of*...), y reducimos cada palabra a su forma base (*networks* → *network*,
   *rose* → *rise*). Esto último se llama **lematización** y sirve para que distintas formas de la
   misma palabra cuenten como una sola.
2. Cada resumen se convierte en un vector con **una posición por palabra del vocabulario** (17.052
   palabras). El valor es alto si la palabra aparece mucho **en ese resumen** pero poco **en el resto
   de resúmenes**. Así se premian las palabras distintivas, como *photovoltaic*, y se penalizan las que
   salen en todas partes, como *project*.
3. Quitamos las palabras que salen en menos de 5 resúmenes (erratas, nombres sueltos) o en más de la
   mitad (relleno).

Probamos también a añadir parejas de palabras (*bigramas*, como *machine learning*), pero en
validación no mejoraba, así que nos quedamos con la versión más sencilla.

### 6.2 Word2Vec: palabras como puntos en un mapa

Word2Vec aprende un vector de 200 números por palabra, de forma que las palabras que aparecen en
contextos parecidos quedan cerca. Lo **entrenamos con nuestros propios resúmenes** para que las
palabras técnicas del dominio tengan vector, y funciona: las palabras más cercanas a *cancer* son
*malignancy*, *prostate*, *breast*, *tumour*...

El vector de un resumen es la **media** de los vectores de sus palabras. Las palabras que el modelo
no conoce se ignoran: son solo un 3 % y casi ningún resumen se queda vacío. La desventaja de hacer la
media es que se pierde el orden de las palabras y las palabras técnicas se "diluyen" entre las
generales.

### 6.3 BERT congelado: un modelo de lenguaje que "lee" la frase entera

BERT es una red neuronal ya entrenada por Google con muchísimo texto. A diferencia de Word2Vec,
entiende cada palabra **en su contexto**: *cell* no significa lo mismo en *solar cell* que en
*cancer cell*. Le pasamos el resumen original (sin limpiar), cogemos el vector que produce para cada
trozo de palabra y hacemos la media (*mean pooling*). Así obtenemos 768 números por resumen. BERT
solo admite 512 trozos de palabra, así que los textos más largos se recortan, pero eso solo afecta al
0,09 % de los resúmenes.

Aquí BERT está **congelado**: lo usamos tal cual, sin modificarlo, solo como "traductor" de texto a
números.

## 7. Los modelos que clasifican y cómo se evalúan

### 7.1 Los modelos

Con cada una de las tres representaciones entrenamos dos tipos de modelo:

- **Regresión logística** (scikit-learn): un modelo lineal sencillo y robusto. Básicamente da un
  "peso" a cada dimensión del vector para cada categoría y elige la categoría con más puntuación.
- **Red neuronal (MLP)** en PyTorch: una capa oculta entre la entrada y la salida, que le permite
  aprender combinaciones no lineales de las dimensiones.

Además, hacemos **fine-tuning de BERT** con Hugging Face. Esta vez **sí se reentrenan** los pesos de
BERT para nuestra tarea, en lugar de usarlo congelado. Es el modelo más potente y más caro: necesita
una GPU, así que se ejecutó en Google Colab (unos 40 minutos).

### 7.2 Cómo se eligen los ajustes (validación)

Cada modelo tiene **hiperparámetros**, ajustes que no aprende solo y que hay que elegir. Probamos
varias combinaciones, entrenamos con el grupo de entrenamiento y nos quedamos con la que mejor
puntúa en **validación**.

![Curvas de validación de la regresión logística](../figures/logreg_validation_curves.png)

**Cómo leerla.** Hay un gráfico por representación (TF-IDF, Word2Vec, BERT). En el eje horizontal
está `C`, que controla cuánto se "frena" al modelo para que no memorice los datos (a la izquierda,
modelo más simple; a la derecha, más complejo). En el vertical, el F1 macro en validación. La línea
azul es sin dar más peso a las clases pequeñas y la naranja, dándoselo (`class_weight="balanced"`).

**Qué significa.**
- Con **TF-IDF** la elección importa mucho: dar más peso a las clases pequeñas (naranja) mejora
  claramente, y si además se frena mucho al modelo sin ese peso (azul a la izquierda), el F1 macro se
  hunde hasta 0,04 porque el modelo ignora las clases pequeñas. El mejor punto es `C = 10` con peso.
- Con **Word2Vec y BERT** las curvas son casi planas, entre 0,25 y 0,30. Da igual cómo ajustemos el
  clasificador: el límite está en la representación, no en el modelo.

![Curvas de aprendizaje del MLP](../figures/mlp_learning_curves.png)

**Cómo leerla.** A la izquierda, el error del MLP en entrenamiento en cada vuelta completa a los
datos (*época*); a la derecha, el F1 macro en validación en esas mismas épocas.

**Qué significa.** El error de entrenamiento sigue bajando todo el rato (el modelo cada vez se ajusta
más a los datos que ve), pero el F1 de validación se estanca a las pocas épocas. A partir de ahí el
modelo empezaría a **memorizar** el entrenamiento en lugar de aprender cosas generalizables
(*sobreajuste*). Por eso usamos ***early stopping***: paramos cuando validación deja de mejorar y nos
quedamos con la mejor época.

### 7.3 ¿Cómo medimos si un modelo es bueno?

- **Accuracy:** el porcentaje de aciertos. Engaña cuando hay clases desequilibradas, porque está
  dominada por las clases grandes.
- **F1 macro:** para **cada** categoría se calcula una nota F1, que combina dos cosas: de los
  proyectos que el modelo dice que son de esa categoría, cuántos lo son (precisión), y de los que lo
  son, cuántos encuentra (exhaustividad). Después se hace la media de las 39 notas, de modo que todas
  las categorías cuentan igual, sean grandes o pequeñas. Es nuestra **métrica principal**.
- **Intervalo de confianza del 95 %** por *bootstrap*: repetimos el cálculo 1.000 veces sobre
  remuestreos aleatorios del test para ver cuánto "baila" la nota por pura casualidad. Si dos modelos
  se diferencian menos de lo que baila la nota, **no podemos decir que uno sea mejor**. Con nuestro
  tamaño de test, diferencias de F1 macro menores de unos **0,02** no significan nada.

## 8. Resultados: qué modelo funciona mejor

| Modelo | F1 macro en test (nivel 2) | Accuracy en test |
|---|---|---|
| Regresión logística + TF-IDF | **0,383** | 50,0 % |
| BERT con fine-tuning (Colab) | 0,369 | 58,1 % |
| MLP + TF-IDF | 0,331 | 48,9 % |
| MLP + Word2Vec | 0,321 | 47,3 % |
| Regresión logística + Word2Vec | 0,297 | 45,2 % |
| Regresión logística + BERT congelado | 0,296 | 39,1 % |
| MLP + BERT congelado | 0,294 | 44,1 % |
| Siempre la clase mayoritaria | 0,005 | 10,8 % |

![Comparación de modelos](../figures/model_comparison.png)

**Cómo leerla.** Cada barra es el F1 macro en test de un modelo; la rayita horizontal sobre cada
barra es su intervalo de confianza del 95 %. Si las rayitas de dos modelos se solapan mucho, no
podemos distinguirlos.

**Qué significan los resultados:**

1. **El modelo más sencillo empata con el más caro.** La regresión logística con TF-IDF (0,383) y el
   BERT con fine-tuning (0,369) no se distinguen estadísticamente: la diferencia (+0,013) es menor que
   lo que "baila" la nota. El fine-tuning acierta más proyectos (accuracy del 58 % frente al 50 %),
   pero esos aciertos extra son de las categorías grandes; en las pequeñas no mejora, y por eso su F1
   macro no sube. Un modelo que se entrena en minutos en un portátil rinde igual que uno que necesita
   una GPU.
2. **TF-IDF gana a Word2Vec y a BERT congelado**, con diferencias claras y significativas (de 0,05 a
   0,09). Para decidir el área de un proyecto, la mejor pista son las **palabras técnicas concretas**
   (*photovoltaic*, *neuron*...), y TF-IDF las conserva tal cual. Word2Vec y BERT congelado hacen la
   media de todo el texto y esas palabras se diluyen entre las generales. El salto de BERT congelado
   (0,296) a BERT reentrenado (0,369) muestra que BERT sí puede aprender esas pistas, pero solo si se
   le entrena para la tarea.
3. **La red neuronal no mejora a la regresión logística.** Con 22.000 ejemplos y 17.000 dimensiones,
   el modelo lineal ya tiene información de sobra; la capa oculta solo añade complejidad.
4. **Nota sobre los números absolutos.** Un F1 macro de 0,38 puede parecer bajo, pero hay que tener en
   cuenta que hay 39 clases, muy desequilibradas, y que la etiqueta es en parte arbitraria. La
   sección siguiente muestra que buena parte del "error" no es culpa del modelo.

## 9. ¿Dónde se equivocan los modelos?

### 9.1 Por categoría

![F1 por clase frente a tamaño](../figures/f1_vs_class_size.png)

**Cómo leerla.** Cada punto es una categoría. En horizontal, cuántos proyectos de esa categoría hay en
entrenamiento (en escala logarítmica: cada marca es 10 veces más que la anterior); en vertical, su F1
en test con el mejor modelo.

**Qué significa.** Hay una relación clara: **las categorías con pocos ejemplos son las que fallan**.
Las cuatro clases con menos de 30 proyectos en entrenamiento tienen F1 = 0: el modelo nunca las
acierta. Además, con 1 a 6 ejemplos en test su nota es muy inestable (un solo acierto la cambia de 0
a 0,3). Como en el F1 macro todas las clases pesan igual, estas pocas clases bajan mucho la media.
El tamaño no lo explica todo: *health sciences* tiene muchos proyectos pero F1 = 0,28, porque se
solapa con las dos categorías de medicina; *philosophy, ethics and religion* tiene pocos pero
F1 = 0,59, porque su vocabulario es muy característico.

### 9.2 La matriz de confusión

![Matriz de confusión](../figures/confusion_matrix.png)

**Cómo leerla.** Cada fila es la categoría **real** y cada columna la **predicha**. El color indica
qué fracción de los proyectos de esa fila se predijo como esa columna (cada fila suma 1). Si el
modelo fuera perfecto, solo estaría coloreada la diagonal. Las categorías están ordenadas por su rama
de nivel 1, así que las categorías "hermanas" (de la misma rama) quedan juntas y forman bloques
alrededor de la diagonal.

**Qué significa.** La diagonal es claramente la parte más oscura: el modelo acierta mucho más de lo
que falla en casi todas las categorías. Los errores no están repartidos al azar: se concentran cerca
de la diagonal, entre categorías parecidas. Las confusiones más frecuentes son razonables:
*biological sciences* ↔ *basic medicine* ↔ *clinical medicine*, *computer and information sciences*
↔ *electrical engineering*, o *chemical sciences* → *physical sciences*.

### 9.3 Muchos errores no son errores de verdad

Medimos dos cosas sobre los fallos del mejor modelo:

- Alrededor del **35 %** de los errores se dan entre categorías **hermanas** (de la misma rama de
  nivel 1). Si el modelo se equivocara al azar, solo sería un 22 %. Es decir, cuando falla, suele
  fallar "cerca".
- Alrededor de la **mitad** (49,7 %) de los errores predicen **otra categoría que el proyecto también
  tiene**, solo que no era la primera. Si contamos como acierto cualquiera de las categorías del
  proyecto, la regresión logística pasa del **50 % al 75 %** de aciertos (y el BERT ajustado, del 58 %
  al 81 %).

**Qué significa.** Esta es la conclusión más importante de la parte básica: **gran parte del error se
debe a la ambigüedad de la etiqueta, no a que el modelo no entienda el texto**. El enunciado ya lo
advertía: hay un "techo" y no tiene sentido perseguir un 100 % de aciertos. Esto es lo que motiva la
extensión.

## 10. Repetición con 6 categorías (nivel 1)

![Nivel 1 frente a nivel 2](../figures/l1_vs_l2.png)

**Cómo leerla.** Para cada modelo hay dos barras: su F1 macro con las 39 categorías de nivel 2 y con
las 6 ramas de nivel 1.

**Qué significa.**
- **Todo sube mucho** (la mejor pasa de 0,38 a 0,62), porque distinguir 6 grandes ramas es mucho más
  fácil que distinguir 39 áreas finas.
- **El orden de las representaciones se mantiene** con la regresión logística: TF-IDF sigue siendo la
  mejor. Con la red neuronal, Word2Vec (0,601) queda por delante de TF-IDF (0,600), pero por una
  diferencia ridícula, muy por debajo de lo que "baila" la nota, así que no lo consideramos un cambio.
- Lo que sí cambia es la **distancia**: con 6 clases, Word2Vec y BERT se acercan mucho a TF-IDF.
  Para saber la rama general basta con el tema global del texto, que las medias de embeddings captan
  bien; para distinguir áreas finas hace falta el detalle de las palabras técnicas que conserva TF-IDF.

## 11. Conclusiones de la parte básica en una frase

> Un modelo lineal sobre TF-IDF clasifica los proyectos H2020 tan bien como un BERT ajustado, y
> buena parte de lo que parece error se explica porque los proyectos pertenecen a varias áreas a la
> vez y nosotros solo damos por buena una.

## 12. La extensión: predecir todas las áreas de un proyecto

### 12.1 Qué se hace y por qué

El enunciado propone una **extensión** opcional. Elegimos la **clasificación multietiqueta**: en lugar
de una sola área por proyecto, el modelo predice **todas** las áreas a las que pertenece. Así se ataca
directamente el problema de la sección 9.3: la mitad de los "errores" eran otra área correcta.

Se mantienen los mismos proyectos, la misma partición, las mismas 39 categorías y las mismas tres
representaciones. Lo que cambia es:

- **La respuesta correcta** ya no es una categoría, sino una lista de 39 "sí/no" (un 1 en cada área
  que tiene el proyecto).
- **Los modelos** dan una probabilidad independiente para cada una de las 39 áreas. La regresión
  logística se convierte en 39 regresiones de "sí/no" (*one-vs-rest*), y las redes neuronales y BERT
  pasan a tener 39 salidas independientes.
- **El umbral.** Hay que decidir a partir de qué probabilidad se dice "sí" a un área. Ese umbral se
  elige en **validación**, de dos formas: un único umbral para todas las áreas (**global**) o uno
  distinto para cada área (**por clase**). Todo proyecto recibe al menos un área.
- **Las métricas.** Además del F1 macro, miramos el **F1 micro** (cuenta todos los aciertos juntos,
  así que pesa más en las áreas grandes), la **exactitud del conjunto** (acertar exactamente todas
  las áreas del proyecto, ni una más ni una menos) y el **acierto top-1** (que el área más probable sea
  una de las del proyecto, el equivalente a la "accuracy relajada" de la sección 9.3).

### 12.2 Cuántas áreas tiene cada proyecto

![Estadísticas de etiquetas](../extension/figures/ml_label_stats.png)

**Cómo leerla.** A la izquierda, cuántos proyectos tienen 1, 2, 3... áreas. A la derecha, para cada
categoría, cuántos proyectos la tienen como primera etiqueta (azul, lo que usaba la parte básica) y
cuántos la tienen entre todas sus etiquetas (naranja).

**Qué significa.** Un proyecto tiene de media **2,2 áreas** y solo el **32 %** tiene una sola: el
problema es realmente multietiqueta. Además, al usar todas las etiquetas las categorías pequeñas
ganan muchos ejemplos (*agricultural biotechnology* multiplica por 8 sus proyectos), lo que debería
ayudar a aprenderlas. Las parejas de áreas que más aparecen juntas (*basic medicine* +
*biological sciences*, informática + ingeniería eléctrica...) son justo las confusiones que vimos en
la matriz de la sección 9.2.

### 12.3 Resultados

![Comparación de modelos multietiqueta](../extension/figures/ml_model_comparison.png)

**Cómo leerla.** F1 macro en test de cada modelo, con umbral global (azul) y por clase (naranja).
Las dos líneas discontinuas son las referencias: la de la izquierda (≈0,01) es "decir siempre el área
más frecuente" y la de la derecha (≈0,38) es el mejor modelo de la parte básica, que solo predice
una etiqueta, medido de la misma forma.

| Modelo (mejor umbral en validación) | F1 macro | F1 micro | Exactitud del conjunto | Acierto top-1 |
|---|---|---|---|---|
| Regresión logística + TF-IDF | **0,56-0,57** | 0,64 | 22 % | 81 % |
| BERT con fine-tuning | 0,47 | 0,64 | 22 % | **82 %** |
| Redes y regresión con Word2Vec / BERT congelado | 0,46-0,48 | 0,57-0,59 | 13-16 % | 74-77 % |
| MLP + TF-IDF | 0,32 | 0,51 | 10 % | 66 % |
| *Modelo de una etiqueta de la parte básica* | *0,38* | *0,47* | *20 %* | *75 %* |

**Qué significan los resultados:**

1. **Predecir todas las áreas compensa.** Con el mismo modelo sencillo (regresión logística +
   TF-IDF), el F1 macro medido frente a todas las áreas del proyecto pasa de **0,38** a **0,57**, una
   mejora grande y estadísticamente significativa. El área más probable es correcta en el **81 %** de
   los proyectos, y el modelo predice de media 2,15 áreas por proyecto, muy cerca de las 2,21 reales.
2. **TF-IDF vuelve a ser la mejor representación**, con ventaja clara sobre Word2Vec y BERT
   congelado, igual que en la parte básica.
3. **El BERT ajustado es bueno en lo "fácil", no en lo difícil.** Tiene el mejor acierto top-1 (82 %)
   y empata en F1 micro y exactitud del conjunto, es decir, funciona muy bien en las áreas grandes.
   Pero con solo 3 épocas de entrenamiento todavía da probabilidades bajas a las áreas pequeñas, y su
   F1 macro (0,47) queda claramente por debajo de la regresión logística. Su nota en validación
   seguía subiendo en la última época, así que entrenarlo más probablemente ayudaría.
4. **Los umbrales por clase no compensan.** Mejoran la nota en validación, pero en test no son mejores
   que un umbral único: con pocos ejemplos de algunas áreas en validación, ajustar 39 umbrales
   distintos es "aprenderse" la validación (sobreajuste). Es un resultado negativo, pero útil.
5. **La red neuronal con TF-IDF falla en multietiqueta** (0,32): con 17.000 entradas y áreas raras,
   no llega a aprender las categorías pequeñas antes de que el *early stopping* la pare. La misma red
   sí funciona con Word2Vec y BERT. Lo contamos como resultado negativo.
6. **Acertar el conjunto exacto sigue siendo difícil** (22 %): hay que acertar 2 o 3 áreas a la vez sin
   añadir ninguna de más.

![Mejor modelo multietiqueta](../extension/figures/ml_best_model.png)

**Cómo leerla.** A la izquierda, F1 de cada área frente a cuántos proyectos la tienen en
entrenamiento (como en la sección 9.1). A la derecha, cuántos proyectos de test tienen 1, 2, 3...
áreas de verdad (azul) y cuántas les asigna el modelo (naranja).

**Qué significa.** Comparado con la sección 9.1, ya **no hay áreas con F1 = 0**: la peor ronda 0,29.
Al usar todas las etiquetas, las áreas pequeñas tienen más ejemplos y el modelo las aprende. A la
derecha, el modelo reparte el número de áreas de forma parecida a la realidad, aunque tiende a
predecir 2 áreas más a menudo de lo que toca y se queda corto en los proyectos con 4 o 5.

### 12.4 Conclusión de la extensión

> Tratar el problema como lo que es, multietiqueta, elimina gran parte del "error" de la versión de
> una sola etiqueta: el mismo modelo sencillo recupera las áreas de los proyectos con un F1 macro de
> 0,57 y pone primero un área correcta en el 81 % de los casos.

## 13. Limitaciones

- **Una sola partición** de validación y test, sin repetir con otras semillas. Diferencias menores de
  unos 0,02 de F1 macro no se pueden interpretar.
- **Las clases diminutas** (1 a 6 proyectos en test) tienen una nota muy inestable.
- **La etiqueta es en parte circular.** Según el enunciado, las categorías se sugirieron con
  herramientas automáticas a partir de los propios resúmenes (y después las revisaron expertos), así
  que parte del acierto podría deberse a cómo se generaron.
- **El fine-tuning se hizo con una sola semilla** y pocas épocas.

## 14. Trabajo futuro

- **Entrenar más tiempo el BERT multietiqueta**, dando más peso a las áreas poco frecuentes.
- **Clasificación jerárquica:** predecir primero el nivel 1 y después el nivel 2 dentro de esa rama.
- **Zero-shot con un LLM:** pedir a un modelo de lenguaje que clasifique sin entrenarlo.
- **Metadatos frente a texto:** ver cuánto se puede adivinar solo con el coste, el país o la duración.
- **Otros modelos contextuales**, como SciBERT, especializado en textos científicos.
