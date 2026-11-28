"""Genera presentacion/ProyectoTD.pptx a partir de los resultados guardados por ProyectoTD.ipynb.

Uso (desde la raíz del repositorio, después de ejecutar el notebook):
    python presentacion/build_presentacion.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
ART = os.path.join(ROOT, "artifacts")
OUT = os.path.join(ROOT, "presentacion", "ProyectoTD.pptx")

# ---------------- paleta (azul UE + oro) y tipografía ----------------
NAVY = RGBColor(0x14, 0x23, 0x4B)
NAVY2 = RGBColor(0x2C, 0x3E, 0x6E)
GOLD = RGBColor(0xF2, 0xB7, 0x05)
INK = RGBColor(0x1F, 0x24, 0x33)
MUTED = RGBColor(0x5F, 0x67, 0x7A)
LIGHT = RGBColor(0xEE, 0xF1, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5

# ---------------- datos ----------------
res = pd.read_csv(os.path.join(RES, "results.csv"))
r2 = res[res.level == "L2"].set_index("model")
r1 = res[res.level == "L1"].set_index("model")
NICE = {"logreg_tfidf": "LogReg + TF-IDF", "logreg_w2v": "LogReg + Word2Vec", "logreg_bert": "LogReg + BERT congelado",
        "mlp_tfidf": "MLP + TF-IDF", "mlp_w2v": "MLP + Word2Vec", "mlp_bert": "MLP + BERT congelado",
        "finetuned_bert": "BERT fine-tuning", "majority": "Clase mayoritaria"}

test = pd.read_pickle(os.path.join(ART, "test.pkl"))
train = pd.read_pickle(os.path.join(ART, "train.pkl"))
classes_l2 = sorted(train["label_l2"].unique())
ids = {c: i for i, c in enumerate(classes_l2)}
y_te = test["label_l2"].map(ids).values
l2_to_l1 = dict(zip(train["label_l2"], train["label_l1"]))


def mf1(a, b):
    return f1_score(a, b, average="macro", zero_division=0)


def paired(a, b, n=1000, seed=42):
    pa, pb = (np.load(os.path.join(RES, "preds", f"L2_{m}.npy")) for m in (a, b))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y_te), len(y_te))
        d.append(mf1(y_te[i], pa[i]) - mf1(y_te[i], pb[i]))
    return np.mean(d), *np.percentile(d, [2.5, 97.5])


import ast
voc = pd.read_excel(os.path.join(ROOT, "H2020", "SciVocCodes.xlsx")).dropna(subset=["code"])
path = dict(zip(voc["code"].astype(int), voc["full_path"].str.strip("/").str.split("/")))
all_l2 = test["euroSciVocCode"].apply(
    lambda s: set() if pd.isna(s) else {path[c][1] for c in ast.literal_eval(s) if c in path and len(path[c]) >= 2}).values


def err_stats(m):
    p = np.load(os.path.join(RES, "preds", f"L2_{m}.npy"))
    real, pred = np.array(classes_l2)[y_te], np.array(classes_l2)[p]
    wrong = real != pred
    sib = np.array([l2_to_l1[a] == l2_to_l1[b] for a, b in zip(real, pred)])
    other = np.array([b in s for b, s in zip(pred, all_l2)])
    return dict(sib=(wrong & sib).sum() / wrong.sum(), other=(wrong & other).sum() / wrong.sum(),
                relaxed=np.mean(~wrong | other), acc=np.mean(~wrong))


best = r2.drop(index="majority").sort_values("val_macroF1", ascending=False).index[0]
has_ft = "finetuned_bert" in r2.index
E_best = err_stats(best)
E_ft = err_stats("finetuned_bert") if has_ft else None
pairs = {m: paired(best, m) for m in r2.index if m not in ("majority", best)}
p_cls = train["label_l2"].value_counts(normalize=True)
rand_sib = np.mean([sum(p_cls[c2] for c2 in classes_l2 if c2 != c and l2_to_l1[c2] == l2_to_l1[c]) / (1 - p_cls[c])
                    for c in np.array(classes_l2)[y_te]])


def fmt(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=0):
    return f"{100 * x:.{d}f}".replace(".", ",") + " %"


# ---------------- helpers de dibujo ----------------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, space_after=6):
    """runs: str, o lista de párrafos; cada párrafo es str o lista de (texto, {opciones})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space_after)
        parts = p if isinstance(p, list) else [(p, {})]
        for t, o in parts:
            r = para.add_run()
            r.text = t
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", False)
            r.font.name = o.get("font", font)
            r.font.color.rgb = o.get("color", color)
    return tb


def title(slide, t, sub=None, dark=False):
    text(slide, 0.6, 0.45, 12.1, 0.8, t, size=34, font=HEAD, bold=True, color=WHITE if dark else NAVY, name="Título")
    if sub:
        text(slide, 0.6, 1.25, 12.1, 0.5, sub, size=16, color=GOLD if dark else MUTED, name="Subtítulo")


def card(slide, x, y, w, h, fill=LIGHT, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def badge(slide, x, y, label, fill=GOLD, color=NAVY, d=0.55, size=18):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.name = Pt(size), True, HEAD
    r.font.color.rgb = color
    return s


def picture(slide, fname, x, y, max_w, max_h, name=None):
    fp = os.path.join(FIG, fname)
    iw, ih = Image.open(fp).size
    s = min(max_w / iw, max_h / ih)
    w, h = iw * s, ih * s
    pic = slide.shapes.add_picture(fp, Inches(x + (max_w - w) / 2), Inches(y + (max_h - h) / 2), Inches(w), Inches(h))
    pic.name = name or fname
    return pic


def stat(slide, x, y, w, big, small, big_color=NAVY, small_color=MUTED, size=40):
    text(slide, x, y, w, 0.75, big, size=size, font=HEAD, bold=True, color=big_color)
    text(slide, x, y + 0.8, w, 0.7, small, size=14, color=small_color)


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def footer(slide, n, dark=False):
    text(slide, 0.6, 7.0, 8, 0.3, "Proyecto TD · Clasificación temática de proyectos H2020", size=10,
         color=MUTED if not dark else RGBColor(0xA9, 0xB3, 0xCC))
    text(slide, 11.7, 7.0, 1.0, 0.3, str(n), size=10, align=PP_ALIGN.RIGHT,
         color=MUTED if not dark else RGBColor(0xA9, 0xB3, 0xCC))


def style_chart(chart, legend=False):
    chart.font.size = Pt(12)
    chart.font.name = BODY
    chart.font.color.rgb = INK
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(12)
    va = chart.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xE1, 0xEA)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = MUTED
    ca = chart.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = RGBColor(0xC5, 0xCB, 0xD8)


n = 0
# =============== 1. Portada ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, NAVY)
for i in range(12):  # círculo de estrellas (motivo UE)
    a = 2 * np.pi * i / 12
    st = s.shapes.add_shape(MSO_SHAPE.STAR_5_POINT, Inches(10.2 + 1.5 * np.cos(a) - 0.15),
                            Inches(3.4 + 1.5 * np.sin(a) - 0.15), Inches(0.3), Inches(0.3))
    st.fill.solid(); st.fill.fore_color.rgb = GOLD; st.line.fill.background(); st.shadow.inherit = False
    st.name = f"Estrella {i + 1}"
text(s, 0.8, 2.0, 7.8, 1.9, "¿De qué trata este proyecto de investigación?", size=44, font=HEAD, bold=True, color=WHITE)
text(s, 0.8, 4.05, 7.8, 0.9, "Clasificación temática de 31.951 proyectos Horizonte 2020 a partir de su resumen",
     size=20, color=GOLD)
text(s, 0.8, 5.6, 7.8, 0.8, ["Proyecto final · Tratamiento de Datos", "Máster en Ingeniería de Telecomunicación"],
     size=14, color=RGBColor(0xC9, 0xD1, 0xE6), space_after=2)
notes(s, "Presentamos el proyecto final de Tratamiento de Datos. La pregunta es sencilla: si leemos solo el resumen "
         "de un proyecto europeo de investigación, ¿podemos saber de qué área científica es? Vamos a contar qué datos "
         "usamos, cómo planteamos el problema, qué representaciones y modelos comparamos, qué sale y, sobre todo, cómo "
         "interpretamos los resultados.")

# =============== 2. El problema ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Un problema multiclase con una etiqueta a medias",
      "Objetivo: predecir la categoría EuroSciVoc de nivel 2 a partir del resumen")
# árbol de la jerarquía
levels = [("Nivel 1", "natural sciences", NAVY, WHITE), ("Nivel 2  ·  objetivo", "physical sciences", GOLD, NAVY),
          ("Nivel 3", "optics", LIGHT, INK), ("Nivel 4", "laser physics", LIGHT, INK)]
for i, (lv, lab, fill, col) in enumerate(levels):
    y = 2.05 + i * 1.12
    x = 0.8 + i * 0.45
    c = card(s, x, y, 4.3, 0.85, fill=fill, name=f"Nivel {i + 1}")
    text(s, x + 0.25, y + 0.1, 3.9, 0.3, lv, size=11, color=col if fill != LIGHT else MUTED, bold=True)
    text(s, x + 0.25, y + 0.4, 3.9, 0.4, lab, size=17, color=col, font=HEAD, bold=True)
text(s, 0.8, 6.45, 5.5, 0.4, "Ejemplo: un código se «sube» por el árbol hasta su antepasado de nivel 2",
     size=12, color=MUTED)
# reglas
rules = [("1", "Un código → su nivel 2", "Cada término EuroSciVoc se sube por la jerarquía; si no llega a nivel 2, se descarta."),
         ("2", "Una etiqueta por proyecto", "Nos quedamos con el primer código válido. El problema multietiqueta queda fuera."),
         ("3", "La etiqueta es ambigua", "Solo ~32 % de los proyectos tiene todos sus códigos en la misma área de nivel 2: hay un techo.")]
for i, (k, h, b) in enumerate(rules):
    y = 2.05 + i * 1.5
    badge(s, 6.9, y, k)
    text(s, 7.65, y - 0.02, 5.1, 0.4, h, size=20, font=HEAD, bold=True, color=NAVY)
    text(s, 7.65, y + 0.45, 5.1, 0.9, b, size=15, color=INK)
footer(s, n)
notes(s, "Las categorías vienen de EuroSciVoc, una taxonomía jerárquica. El enunciado fija el problema: predecimos el "
         "nivel 2, subiendo cada código por el árbol, y nos quedamos con una sola etiqueta por proyecto, la primera válida. "
         "Esto es una simplificación: la mayoría de proyectos tiene códigos en varias áreas, así que parte de lo que "
         "contaremos como error es en realidad ambigüedad de la etiqueta. Por eso no perseguimos un acierto del 100 %.")

# =============== 3. Los datos ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
maj = train["label_l2"].value_counts()
title(s, "31.951 proyectos, 39 clases y un desbalanceo extremo", "CORDIS · H2020 · projects.xlsx + SciVocCodes.xlsx")
stats_ = [("35.378", "proyectos en el dataset"), ("90,31 %", "conservados con etiqueta válida (control OK)"),
          ("39 / 6", "clases de nivel 2 / nivel 1"), (f"{round(maj.max() / maj.min())}:1", "clase mayor / menor en train")]
for i, (b, sm) in enumerate(stats_):
    stat(s, 0.6, 1.95 + i * 1.22, 3.6, b, sm, size=36)
picture(s, "class_distribution.png", 4.5, 1.85, 8.3, 5.0)
footer(s, n)
notes(s, "El dataset tiene 35.378 proyectos. Tras construir la etiqueta conservamos el 90,31 %, que coincide con el punto "
         "de control del enunciado. Quedan 39 clases de nivel 2 y 6 de nivel 1. El desbalanceo es enorme: biological "
         "sciences tiene unos 3.500 proyectos y other medical sciences solo 9. Un clasificador que siempre dice la clase "
         f"mayoritaria tiene un F1 macro de {fmt(r2.loc['majority', 'test_macroF1'])}: esa es la referencia que hay que batir.")

# =============== 4. Exploratorio ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Resúmenes homogéneos, vocabulario con relleno", "Análisis exploratorio")
picture(s, "summary_length.png", 0.5, 1.9, 4.0, 2.7)
picture(s, "projects_per_country.png", 4.65, 1.9, 4.0, 2.7)
picture(s, "wordcloud.png", 8.8, 1.9, 4.0, 2.7)
caps = [("~265 palabras", "por resumen de media, con una distribución muy estrecha"),
        ("UK, ES, DE, FR, IT", "coordinan la mayoría; 57 países en total"),
        ("project, new, research", "son las palabras más frecuentes: no discriminan → max_df=0,5")]
for i, (b, sm) in enumerate(caps):
    x = 0.6 + i * 4.15
    text(s, x, 4.85, 3.9, 0.45, b, size=20, font=HEAD, bold=True, color=NAVY)
    text(s, x, 5.35, 3.9, 0.9, sm, size=14, color=INK)
footer(s, n)
notes(s, "Algunas observaciones del exploratorio que condicionan decisiones. Los resúmenes tienen una longitud muy "
         "parecida, unas 265 palabras, así que la longitud no es un problema para BERT: solo el 0,09 % supera los 512 tokens. "
         "La nube de palabras está dominada por palabras de relleno del propio corpus, como project o research; por eso en "
         "TF-IDF eliminamos los términos que salen en más de la mitad de los documentos. Por clase sí aparecen palabras "
         "características: cell y dna en biología, software en informática, legal y rights en derecho.")

# =============== 5. Protocolo ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "El test se mira una sola vez", "Protocolo de validación")
parts = [("Train", "22.365 · 70 %", "Ajusta vocabulario, IDF, Word2Vec, escaladores y modelos", NAVY, WHITE, 6.2),
         ("Validación", "4.793 · 15 %", "Elige hiperparámetros y la mejor época (F1 macro)", NAVY2, WHITE, 3.0),
         ("Test", "4.793 · 15 %", "Una evaluación final por modelo", GOLD, NAVY, 3.0)]
x = 0.6
for nm, sz, desc, fill, col, w in parts:
    card(s, x, 1.95, w, 1.55, fill=fill, name=nm)
    text(s, x + 0.25, 2.07, w - 0.5, 0.45, nm, size=22, font=HEAD, bold=True, color=col)
    text(s, x + 0.25, 2.55, w - 0.5, 0.35, sz, size=14, bold=True, color=col)
    text(s, x + 0.25, 2.9, w - 0.5, 0.55, desc, size=13, color=col)
    x += w + 0.1
checks = [("Partición estratificada", "por la etiqueta de nivel 2 y con semilla fija (42): reproducible"),
          ("Nada se ajusta fuera de train", "vectorizador, embeddings y escaladores se aplican después a val/test"),
          ("F1 macro como métrica principal", "con 404:1 de desbalanceo, la accuracy esconde las clases pequeñas"),
          ("IC 95 % por bootstrap", "y bootstrap emparejado para decidir si dos modelos son realmente distintos")]
for i, (h, b) in enumerate(checks):
    col_x = 0.6 + (i % 2) * 6.2
    y = 4.0 + (i // 2) * 1.35
    badge(s, col_x, y, "✓", size=16, d=0.5)
    text(s, col_x + 0.7, y - 0.02, 5.3, 0.4, h, size=18, font=HEAD, bold=True, color=NAVY)
    text(s, col_x + 0.7, y + 0.42, 5.3, 0.8, b, size=14, color=INK)
footer(s, n)
notes(s, "Lo que más se valora es la corrección metodológica, así que lo explicamos con cuidado. Partición estratificada "
         "70/15/15 con semilla fija. Todo lo que se estima a partir de datos, como el vocabulario, el IDF, Word2Vec o los "
         "escaladores, se ajusta solo con train. Los hiperparámetros se eligen con el F1 macro en validación y el test se "
         "usa una vez al final. Usamos F1 macro porque todas las clases pesan igual, e intervalos de confianza por bootstrap: "
         "con unos 4.800 proyectos de test, diferencias de F1 macro menores de unos 0,02 no significan nada.")

# =============== 6. Representaciones ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Tres formas de convertir un resumen en un vector", "Representaciones, ajustadas solo con train")
reps = [("TF-IDF", "17.052 dimensiones, dispersa",
         ["spaCy: lemas, minúsculas, sin stopwords", "min_df = 5, max_df = 0,5, sublinear_tf", "Unigramas: los bigramas empatan en validación"]),
        ("Word2Vec", "200 dimensiones, densa",
         ["Entrenado en nuestro corpus (skip-gram)", "Media de los vectores de las palabras", "OOV ignoradas: ~3 % de las palabras"]),
        ("BERT congelado", "768 dimensiones, densa",
         ["bert-base-uncased, texto original", "Mean pooling con attention mask", "Truncado a 512 tokens: afecta al 0,09 %"])]
for i, (h, sub, bullets) in enumerate(reps):
    x = 0.6 + i * 4.1
    card(s, x, 1.95, 3.9, 3.75, name=h)
    badge(s, x + 0.3, 2.25, str(i + 1))
    text(s, x + 1.0, 2.22, 2.7, 0.45, h, size=22, font=HEAD, bold=True, color=NAVY)
    text(s, x + 1.0, 2.68, 2.7, 0.35, sub, size=13, color=MUTED)
    tb = text(s, x + 0.3, 3.35, 3.35, 3.1, bullets, size=15, color=INK, space_after=10)
    for p in tb.text_frame.paragraphs:
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.22))))
        pPr.set("indent", str(-Emu(Inches(0.22))))
        from pptx.oxml.ns import qn
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        pPr.append(bu)
footer(s, n)
notes(s, "Comparamos tres representaciones. TF-IDF sobre el texto lematizado con spaCy, quitando términos muy raros y muy "
         "frecuentes; probamos bigramas y no mejoraban en validación, así que nos quedamos con unigramas. Word2Vec lo "
         "entrenamos con nuestro propio corpus para que los términos técnicos tengan vector; el documento es la media de "
         "sus palabras y las desconocidas se ignoran. Y BERT congelado: le pasamos el texto original, promediamos los "
         "vectores de todos los tokens y truncamos a 512, que casi no afecta porque los resúmenes son cortos.")

# =============== 7. Modelos ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Dos clasificadores y un BERT reentrenado", "Modelos e hiperparámetros elegidos en validación")
mods = [("Regresión logística", "scikit-learn", "C ∈ {0,01 … 100} × class_weight\n10 combinaciones por representación"),
        ("MLP", "PyTorch", "Capa oculta {256, 512} × dropout {0,2; 0,5}\nAdam + early stopping (paciencia 4)"),
        ("BERT fine-tuning", "Hugging Face · GPU T4", "lr 2e-5 · 3 épocas · warmup 10 %\nMejor época según F1 macro de validación")]
for i, (h, sub, b) in enumerate(mods):
    y = 1.95 + i * 1.6
    card(s, 0.6, y, 5.0, 1.45, name=h)
    text(s, 0.85, y + 0.15, 4.5, 0.4, h, size=20, font=HEAD, bold=True, color=NAVY)
    text(s, 0.85, y + 0.55, 4.5, 0.3, sub, size=12, color=MUTED, bold=True)
    text(s, 0.85, y + 0.85, 4.5, 0.6, b.split("\n"), size=13, color=INK, space_after=0)
picture(s, "logreg_validation_curves.png", 5.9, 1.95, 6.9, 2.3)
picture(s, "mlp_learning_curves.png", 5.9, 4.35, 6.9, 2.4)
footer(s, n)
notes(s, "Sobre cada representación entrenamos una regresión logística y una red neuronal sencilla en PyTorch. Las curvas "
         "de arriba son el F1 macro en validación frente a la regularización: en las tres representaciones gana "
         "class_weight balanced, lo esperable si optimizamos F1 macro. Las de abajo son las curvas de aprendizaje del "
         "MLP: la pérdida de train sigue bajando pero el F1 de validación se estanca pronto, y el early stopping corta ahí. "
         "Por último, ajustamos BERT completo para la tarea en una GPU de Colab, para comparar el BERT congelado con el reentrenado.")

# =============== 8. Resultados nivel 2 ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
order = r2.drop(index="majority").sort_values("test_macroF1", ascending=True)
title(s, "El modelo más simple empata con el más caro", "F1 macro en test · nivel 2 (39 clases)")
cd = CategoryChartData()
cd.categories = [NICE[m] for m in order.index]
cd.add_series("F1 macro (test)", [round(v, 3) for v in order["test_macroF1"]])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.85), Inches(7.6), Inches(5.0), cd)
gf.name = "Gráfico F1 nivel 2"
ch = gf.chart
style_chart(ch)
ch.value_axis.maximum_scale = 0.45
ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.number_format = '0.00'
ch.value_axis.tick_labels.number_format_is_linked = False
pl = ch.plots[0]
pl.gap_width = 60
pl.has_data_labels = True
pl.data_labels.number_format = '0.000'
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(12)
pl.data_labels.font.color.rgb = INK
for i, m in enumerate(order.index):
    pt = pl.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = GOLD if m in (best, "finetuned_bert") else RGBColor(0x9A, 0xA6, 0xC0)
txt = [[(f"{fmt(r2.loc[best, 'test_macroF1'])}", {"size": 40, "bold": True, "font": HEAD, "color": NAVY})],
       [(f"{NICE[best]}: mejor en validación", {"size": 15, "color": MUTED})]]
text(s, 8.5, 1.95, 4.3, 1.4, txt, space_after=2)
if has_ft:
    d, lo, hi = pairs["finetuned_bert"]
    text(s, 8.5, 3.35, 4.3, 1.5,
         [[("vs. BERT fine-tuning: ", {"bold": True, "color": NAVY}), (f"{'+' if d >= 0 else ''}{fmt(d)} ", {}),
           (f"[IC95 {fmt(lo)}; {fmt(hi)}]", {"color": MUTED})],
          "El intervalo contiene el 0: no es significativo." if lo < 0 < hi else "La diferencia es significativa."],
         size=15)
others_sig = all(not (lo < 0 < hi) for m, (d, lo, hi) in pairs.items() if m != "finetuned_bert")
text(s, 8.5, 4.95, 4.3, 1.7,
     [[("TF-IDF > Word2Vec ≈ BERT congelado", {"bold": True, "color": NAVY})],
      "Las palabras técnicas concretas son la mejor pista del área." +
      (" Frente al resto de modelos, la ventaja sí es significativa." if others_sig else "")], size=15)
footer(s, n)
ft_txt = (f"El BERT con fine-tuning obtiene {fmt(r2.loc['finetuned_bert', 'test_macroF1'])} y una accuracy mucho más alta "
          f"({pct(r2.loc['finetuned_bert', 'test_acc'])} frente a {pct(r2.loc[best, 'test_acc'])}), pero la diferencia de F1 "
          "macro no es significativa según el bootstrap emparejado: acierta más en las clases grandes, no en las pequeñas. ") if has_ft else ""
notes(s, f"Este es el resultado central. El mejor modelo según validación es la regresión logística sobre TF-IDF, con un "
         f"F1 macro en test de {fmt(r2.loc[best, 'test_macroF1'])}, frente a 0,005 de la baseline. " + ft_txt +
         "Lo que sí es claro es que TF-IDF supera a Word2Vec y a BERT congelado, tanto con regresión logística como con MLP. "
         "Nuestra interpretación: para decidir el área de un proyecto, la presencia de términos técnicos concretos es la "
         "mejor pista, y TF-IDF la conserva intacta, mientras que promediar embeddings la diluye.")

# =============== 9. Dónde fallan ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "La mitad de los «errores» son otra etiqueta del proyecto", f"Análisis de errores · {NICE[best]}")
picture(s, "confusion_matrix.png", 0.4, 1.8, 6.0, 5.1)
stat(s, 6.9, 1.9, 5.8, pct(E_best["other"]),
     "de los errores predicen otra categoría que el proyecto también tiene (ambigüedad, no fallo)", size=44)
stat(s, 6.9, 3.6, 5.8, pct(E_best["sib"]),
     f"de los errores son entre «hermanas» de nivel 1 (por azar sería {pct(rand_sib)})", size=44)
stat(s, 6.9, 5.3, 5.8, f"{pct(E_best['acc'])} → {pct(E_best['relaxed'])}",
     "accuracy estricta → «relajada» (vale cualquier etiqueta del proyecto)", size=36)
footer(s, n)
notes(s, "Esta es para nosotros la cifra más interesante. La matriz de confusión está ordenada por área de nivel 1, así "
         "que las categorías hermanas quedan en bloques. Cuando el modelo se equivoca, en el "
         f"{pct(E_best['other'])} de los casos predice otra categoría de nivel 2 que el proyecto también tiene: no es un "
         "fallo del modelo, es la ambigüedad de quedarnos con una sola etiqueta. Si damos por buena cualquiera de las "
         f"etiquetas del proyecto, la accuracy pasa del {pct(E_best['acc'])} al {pct(E_best['relaxed'])}. Además, el "
         f"{pct(E_best['sib'])} de los errores son entre categorías hermanas, frente al {pct(rand_sib)} que saldría por azar. "
         "Las confusiones más frecuentes son razonables: basic medicine con clinical medicine, o informática con ingeniería eléctrica.")

# =============== 10. Nivel 1 ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Con 6 clases todo sube, pero TF-IDF sigue en cabeza", "Misma configuración repetida a nivel 1 · F1 macro en test")
models = [m for m in ["logreg_tfidf", "logreg_w2v", "logreg_bert", "mlp_tfidf", "mlp_w2v", "mlp_bert"] if m in r1.index]
cd = CategoryChartData()
cd.categories = [NICE[m].replace(" congelado", "") for m in models]
cd.add_series("Nivel 2 (39 clases)", [round(r2.loc[m, "test_macroF1"], 3) for m in models])
cd.add_series("Nivel 1 (6 clases)", [round(r1.loc[m, "test_macroF1"], 3) for m in models])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.85), Inches(8.2), Inches(5.0), cd)
gf.name = "Gráfico nivel 1 vs nivel 2"
ch = gf.chart
style_chart(ch, legend=True)
ch.value_axis.maximum_scale = 0.7
ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.number_format = '0.0'
ch.value_axis.tick_labels.number_format_is_linked = False
ch.category_axis.tick_labels.font.size = Pt(11)
pl = ch.plots[0]
pl.gap_width = 70
pl.overlap = -10
pl.has_data_labels = True
pl.data_labels.number_format = '0.00'
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(10)
pl.data_labels.font.color.rgb = INK
for ser, col in zip(pl.series, [RGBColor(0x9A, 0xA6, 0xC0), NAVY]):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = col


def ranking(level_df, algo):
    sub = level_df[level_df.index.str.startswith(algo)].sort_values("test_macroF1", ascending=False)
    return " > ".join(i.replace(algo + "_", "").replace("tfidf", "TF-IDF").replace("w2v", "W2V").replace("bert", "BERT")
                      for i in sub.index)


text(s, 9.0, 1.95, 3.8, 0.4, "Ranking de representaciones", size=18, font=HEAD, bold=True, color=NAVY)
rk = [("LogReg", ranking(r2, "logreg"), ranking(r1, "logreg")), ("MLP", ranking(r2, "mlp"), ranking(r1, "mlp"))]
y = 2.5
for algo, a, b in rk:
    text(s, 9.0, y, 3.8, 0.3, algo, size=14, bold=True, color=MUTED)
    text(s, 9.0, y + 0.32, 3.8, 0.7, [[("N2: ", {"bold": True}), (a, {})], [("N1: ", {"bold": True}), (b, {})]],
         size=14, space_after=2)
    y += 1.35
best1 = r1.drop(index="majority").sort_values("val_macroF1").index[-1]
text(s, 9.0, 5.25, 3.8, 1.5, [[("Mejor a nivel 1: ", {"bold": True, "color": NAVY}),
                               (f"{NICE[best1]} ({fmt(r1.loc[best1, 'test_macroF1'])})", {})],
                              "Las diferencias entre representaciones se estrechan con 6 clases."], size=14)
footer(s, n)
notes(s, "Repetimos la misma configuración con las 6 clases de nivel 1, eligiendo de nuevo los hiperparámetros en validación. "
         f"Todo sube mucho: la mejor regresión logística pasa de {fmt(r2.loc['logreg_tfidf', 'test_macroF1'])} a "
         f"{fmt(r1.loc['logreg_tfidf', 'test_macroF1'])}. Con regresión logística el orden de las representaciones no cambia: "
         "TF-IDF, Word2Vec, BERT. Con el MLP, Word2Vec se pone por delante de TF-IDF, pero la diferencia está dentro del "
         "intervalo de confianza, así que no la interpretamos. Lo que sí vemos es que con menos clases las representaciones "
         "densas se acercan a TF-IDF: el detalle léxico importa más cuanto más fina es la clasificación.")

# =============== 11. Conclusiones ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, NAVY)
title(s, "Conclusiones", dark=True)
concl = [("Lo simple funciona", f"LogReg + TF-IDF ({fmt(r2.loc[best, 'test_macroF1'])}) empata estadísticamente con BERT ajustado, a una fracción del coste."),
         ("El léxico manda", "TF-IDF gana a Word2Vec y a BERT congelado: los términos técnicos concretos son la mejor señal."),
         ("Hay un techo", f"El {pct(E_best['other'])} de los errores es otra etiqueta válida del proyecto: la etiqueta única limita el F1."),
         ("Limitaciones", "Una sola partición de validación, fine-tuning con una sola semilla y etiquetas generadas en parte a partir del propio texto.")]
for i, (h, b) in enumerate(concl):
    x = 0.6 + (i % 2) * 6.15
    y = 1.65 + (i // 2) * 2.55
    card(s, x, y, 5.95, 2.3, fill=NAVY2, name=h)
    badge(s, x + 0.3, y + 0.3, str(i + 1))
    text(s, x + 1.05, y + 0.32, 4.6, 0.45, h, size=22, font=HEAD, bold=True, color=GOLD)
    text(s, x + 1.05, y + 0.85, 4.6, 1.3, b, size=16, color=WHITE)
footer(s, n, dark=True)
notes(s, "Para cerrar, cuatro ideas. Primera: el modelo más sencillo, una regresión logística sobre TF-IDF, rinde igual que "
         "un BERT ajustado, que es mucho más caro de entrenar. Segunda: para esta tarea pesa más el vocabulario técnico que "
         "la semántica general que capturan los embeddings. Tercera: hay un techo claro, porque buena parte de los errores "
         "son proyectos que de verdad pertenecen a varias áreas. Y cuarta, las limitaciones: usamos una única partición de "
         "validación, el fine-tuning se hizo con una sola semilla, y como avisa el enunciado, las etiquetas se generaron en "
         "parte con herramientas automáticas sobre el mismo texto, lo que puede inflar los resultados.")

# =============== 12. Trabajo futuro ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Trabajo futuro: la extensión queda pendiente", "No implementado en este proyecto")
fut = [("Multietiqueta", "Predecir todas las áreas del proyecto: ataca directamente el techo de la etiqueta única."),
       ("Jerárquica", "Primero el nivel 1 y después el nivel 2 dentro de esa rama, frente al clasificador plano."),
       ("Zero-shot con LLM", "Clasificar sin ejemplos etiquetados con un modelo local, sobre un subconjunto del test."),
       ("Metadatos vs. texto", "¿Cuánto se adivina solo con coste, país o duración? ¿Qué añade el resumen?")]
for i, (h, b) in enumerate(fut):
    x = 0.6 + (i % 2) * 6.15
    y = 1.95 + (i // 2) * 2.35
    card(s, x, y, 5.95, 2.1, name=h)
    badge(s, x + 0.3, y + 0.3, "→", size=18)
    text(s, x + 1.05, y + 0.3, 4.6, 0.45, h, size=20, font=HEAD, bold=True, color=NAVY)
    text(s, x + 1.05, y + 0.8, 4.6, 1.2, b, size=15, color=INK)
footer(s, n)
notes(s, "La extensión opcional del enunciado no la hemos implementado; la dejamos como trabajo futuro. La más natural, a la "
         "vista de nuestros resultados, sería la clasificación multietiqueta, porque ataca directamente el techo que hemos "
         "medido. También tendría interés una clasificación jerárquica, comparar con un LLM en modo zero-shot, o medir "
         "cuánto aporta el texto frente a los metadatos del proyecto. Gracias; quedamos abiertos a preguntas.")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
prs.save(OUT)
print("OK", OUT, n, "diapositivas")
print("best", best, E_best, "ft", E_ft, "rand_sib", rand_sib)
for m, v in pairs.items():
    print(m, [round(x, 3) for x in v])
