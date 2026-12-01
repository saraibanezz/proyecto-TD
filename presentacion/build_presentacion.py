"""Builds presentacion/ProyectoTD.pptx from the results saved by ProyectoTD.ipynb.

Usage (from the repository root, after running the notebook):
    python presentacion/build_presentacion.py
"""
import ast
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
from pptx.oxml.ns import qn
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
ART = os.path.join(ROOT, "artifacts")
OUT = os.path.join(ROOT, "presentacion", "ProyectoTD.pptx")

# ---------------- palette (EU blue + gold) and fonts ----------------
NAVY = RGBColor(0x14, 0x23, 0x4B)
NAVY2 = RGBColor(0x2C, 0x3E, 0x6E)
GOLD = RGBColor(0xF2, 0xB7, 0x05)
INK = RGBColor(0x1F, 0x24, 0x33)
MUTED = RGBColor(0x5F, 0x67, 0x7A)
LIGHT = RGBColor(0xEE, 0xF1, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5

# ---------------- data ----------------
res = pd.read_csv(os.path.join(RES, "results.csv"))
r2 = res[res.level == "L2"].set_index("model")
r1 = res[res.level == "L1"].set_index("model")
NICE = {"logreg_tfidf": "LogReg + TF-IDF", "logreg_w2v": "LogReg + Word2Vec", "logreg_bert": "LogReg + frozen BERT",
        "mlp_tfidf": "MLP + TF-IDF", "mlp_w2v": "MLP + Word2Vec", "mlp_bert": "MLP + frozen BERT",
        "finetuned_bert": "Fine-tuned BERT", "majority": "Majority class"}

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
pairs = {m: paired(best, m) for m in r2.index if m not in ("majority", best)}
p_cls = train["label_l2"].value_counts(normalize=True)
rand_sib = np.mean([sum(p_cls[c2] for c2 in classes_l2 if c2 != c and l2_to_l1[c2] == l2_to_l1[c]) / (1 - p_cls[c])
                    for c in np.array(classes_l2)[y_te]])


def fmt(x, d=3):
    return f"{x:.{d}f}"


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


# ---------------- drawing helpers ----------------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, space_after=6):
    """runs: a str, or a list of paragraphs; each paragraph is a str or a list of (text, {options})."""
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


def bulletize(tb):
    for p in tb.text_frame.paragraphs:
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.22))))
        pPr.set("indent", str(-Emu(Inches(0.22))))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))


def title(slide, t, sub=None, dark=False):
    text(slide, 0.6, 0.45, 12.1, 0.8, t, size=34, font=HEAD, bold=True, color=WHITE if dark else NAVY, name="Title")
    if sub:
        text(slide, 0.6, 1.25, 12.1, 0.5, sub, size=16, color=GOLD if dark else MUTED, name="Subtitle")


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
    c = RGBColor(0xA9, 0xB3, 0xCC) if dark else MUTED
    text(slide, 0.6, 7.0, 8, 0.3, "Proyecto TD · Thematic classification of H2020 projects", size=10, color=c)
    text(slide, 11.7, 7.0, 1.0, 0.3, str(n), size=10, align=PP_ALIGN.RIGHT, color=c)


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
# =============== 1. Title ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, NAVY)
for i in range(12):  # ring of stars (EU motif)
    a = 2 * np.pi * i / 12
    st = s.shapes.add_shape(MSO_SHAPE.STAR_5_POINT, Inches(10.2 + 1.5 * np.cos(a) - 0.15),
                            Inches(3.4 + 1.5 * np.sin(a) - 0.15), Inches(0.3), Inches(0.3))
    st.fill.solid(); st.fill.fore_color.rgb = GOLD; st.line.fill.background(); st.shadow.inherit = False
    st.name = f"Star {i + 1}"
text(s, 0.8, 2.0, 7.8, 1.9, "What is this research project about?", size=44, font=HEAD, bold=True, color=WHITE)
text(s, 0.8, 4.05, 7.8, 0.9, "Thematic classification of 31,951 Horizon 2020 projects from their abstract",
     size=20, color=GOLD)
text(s, 0.8, 5.6, 7.8, 0.8, ["Final project · Data Processing", "Master in Telecommunication Engineering"],
     size=14, color=RGBColor(0xC9, 0xD1, 0xE6), space_after=2)
notes(s, "This is our final project for Data Processing. The question is simple: if we only read the abstract of a "
         "European research project, can we tell which scientific area it belongs to? We will go through the data we "
         "used, how we set up the problem, which representations and models we compared, what we found and, above all, "
         "how we interpret the results.")

# =============== 2. The problem ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "A multi-class problem with an imperfect label",
      "Goal: predict the level-2 EuroSciVoc category from the abstract")
levels = [("Level 1", "natural sciences", NAVY, WHITE), ("Level 2  ·  target", "physical sciences", GOLD, NAVY),
          ("Level 3", "optics", LIGHT, INK), ("Level 4", "laser physics", LIGHT, INK)]
for i, (lv, lab, fill, col) in enumerate(levels):
    y = 2.05 + i * 1.12
    x = 0.8 + i * 0.45
    card(s, x, y, 4.3, 0.85, fill=fill, name=f"Level {i + 1}")
    text(s, x + 0.25, y + 0.1, 3.9, 0.3, lv, size=11, color=col if fill != LIGHT else MUTED, bold=True)
    text(s, x + 0.25, y + 0.4, 3.9, 0.4, lab, size=17, color=col, font=HEAD, bold=True)
text(s, 0.8, 6.45, 5.5, 0.4, "Example: a code is walked up the tree to its level-2 ancestor",
     size=12, color=MUTED)
rules = [("1", "One code → its level 2", "Each EuroSciVoc term is walked up the hierarchy; if it does not reach level 2, it is discarded."),
         ("2", "One label per project", "We keep the first valid code. The multi-label problem is left out."),
         ("3", "The label is ambiguous", "Only ~32% of projects have all their codes in the same level-2 area: there is a ceiling.")]
for i, (k, h, b) in enumerate(rules):
    y = 2.05 + i * 1.5
    badge(s, 6.9, y, k)
    text(s, 7.65, y - 0.02, 5.1, 0.4, h, size=20, font=HEAD, bold=True, color=NAVY)
    text(s, 7.65, y + 0.45, 5.1, 0.9, b, size=15, color=INK)
footer(s, n)
notes(s, "The categories come from EuroSciVoc, a hierarchical taxonomy. The assignment fixes the problem: we predict "
         "level 2, walking each code up the tree, and we keep a single label per project, the first valid one. This is "
         "a simplification: most projects have codes in several areas, so part of what we will count as an error is "
         "actually ambiguity of the label. That is why we do not chase 100% accuracy.")

# =============== 3. The data ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
maj = train["label_l2"].value_counts()
title(s, "31,951 projects, 39 classes and extreme imbalance", "CORDIS · H2020 · projects.xlsx + SciVocCodes.xlsx")
stats_ = [("35,378", "projects in the dataset"), ("90.31%", "kept with a valid label (control OK)"),
          ("39 / 6", "level-2 / level-1 classes"), (f"{round(maj.max() / maj.min())}:1", "largest / smallest class in train")]
for i, (b, sm) in enumerate(stats_):
    stat(s, 0.6, 1.95 + i * 1.22, 3.6, b, sm, size=36)
picture(s, "class_distribution.png", 4.5, 1.85, 8.3, 5.0)
footer(s, n)
notes(s, "The dataset has 35,378 projects. After building the label we keep 90.31%, which matches the control point in "
         "the assignment. That leaves 39 level-2 classes and 6 level-1 classes. The imbalance is huge: biological "
         "sciences has about 3,500 projects and other medical sciences only 9. A classifier that always answers the "
         f"majority class has a macro F1 of {fmt(r2.loc['majority', 'test_macroF1'])}: that is the reference to beat.")

# =============== 4. Exploratory analysis ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Uniform abstracts, a vocabulary full of filler", "Exploratory analysis")
picture(s, "summary_length.png", 0.5, 1.9, 4.0, 2.7)
picture(s, "projects_per_country.png", 4.65, 1.9, 4.0, 2.7)
picture(s, "wordcloud.png", 8.8, 1.9, 4.0, 2.7)
caps = [("~265 words", "per abstract on average, with a very narrow distribution"),
        ("UK, ES, DE, FR, IT", "coordinate most projects; 57 countries in total"),
        ("project, new, research", "are the most frequent words: they do not discriminate → max_df=0.5")]
for i, (b, sm) in enumerate(caps):
    x = 0.6 + i * 4.15
    text(s, x, 4.85, 3.9, 0.45, b, size=20, font=HEAD, bold=True, color=NAVY)
    text(s, x, 5.35, 3.9, 0.9, sm, size=14, color=INK)
footer(s, n)
notes(s, "A few observations from the exploratory analysis that shape our decisions. Abstracts have very similar "
         "lengths, about 265 words, so length is not a problem for BERT: only 0.09% exceed 512 tokens. The word cloud "
         "is dominated by filler words from the corpus itself, such as project or research; that is why TF-IDF drops "
         "terms that appear in more than half of the documents. Per class, characteristic words do appear: cell and dna "
         "in biology, software in computer science, legal and rights in law.")

# =============== 5. Protocol ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "The test set is looked at only once", "Validation protocol")
parts = [("Train", "22,365 · 70%", "Fits vocabulary, IDF, Word2Vec, scalers and models", NAVY, WHITE, 6.2),
         ("Validation", "4,793 · 15%", "Chooses hyperparameters and the best epoch (macro F1)", NAVY2, WHITE, 3.0),
         ("Test", "4,793 · 15%", "One final evaluation per model", GOLD, NAVY, 3.0)]
x = 0.6
for nm, sz, desc, fill, col, w in parts:
    card(s, x, 1.95, w, 1.55, fill=fill, name=nm)
    text(s, x + 0.25, 2.07, w - 0.5, 0.45, nm, size=22, font=HEAD, bold=True, color=col)
    text(s, x + 0.25, 2.55, w - 0.5, 0.35, sz, size=14, bold=True, color=col)
    text(s, x + 0.25, 2.9, w - 0.5, 0.55, desc, size=13, color=col)
    x += w + 0.1
checks = [("Stratified split", "by the level-2 label and with a fixed seed (42): reproducible"),
          ("Nothing is fitted outside train", "vectorizer, embeddings and scalers are then applied to val/test"),
          ("Macro F1 as the main metric", "with a 404:1 imbalance, accuracy hides the small classes"),
          ("95% CI by bootstrap", "and paired bootstrap to decide whether two models really differ")]
for i, (h, b) in enumerate(checks):
    col_x = 0.6 + (i % 2) * 6.2
    y = 4.0 + (i // 2) * 1.35
    badge(s, col_x, y, "✓", size=16, d=0.5)
    text(s, col_x + 0.7, y - 0.02, 5.3, 0.4, h, size=18, font=HEAD, bold=True, color=NAVY)
    text(s, col_x + 0.7, y + 0.42, 5.3, 0.8, b, size=14, color=INK)
footer(s, n)
notes(s, "What is graded most is methodological correctness, so we explain it carefully. A 70/15/15 split, stratified, "
         "with a fixed seed. Everything estimated from the data, such as the vocabulary, the IDF, Word2Vec or the "
         "scalers, is fitted on train only. Hyperparameters are chosen with the validation macro F1 and the test set is "
         "used once at the end. We use macro F1 because every class weighs the same, and bootstrap confidence intervals: "
         "with about 4,800 test projects, macro-F1 differences smaller than about 0.02 mean nothing.")

# =============== 6. Representations ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Three ways to turn an abstract into a vector", "Representations, fitted on train only")
reps = [("TF-IDF", "17,052 dimensions, sparse",
         ["spaCy: lemmas, lowercase, no stopwords", "min_df = 5, max_df = 0.5, sublinear_tf", "Unigrams: bigrams tie on validation"]),
        ("Word2Vec", "200 dimensions, dense",
         ["Trained on our corpus (skip-gram)", "Mean of the word vectors", "OOV ignored: ~3% of the words"]),
        ("Frozen BERT", "768 dimensions, dense",
         ["bert-base-uncased, original text", "Mean pooling with attention mask", "Truncated to 512 tokens: affects 0.09%"])]
for i, (h, sub, bullets) in enumerate(reps):
    x = 0.6 + i * 4.1
    card(s, x, 1.95, 3.9, 3.75, name=h)
    badge(s, x + 0.3, 2.25, str(i + 1))
    text(s, x + 1.0, 2.22, 2.7, 0.45, h, size=22, font=HEAD, bold=True, color=NAVY)
    text(s, x + 1.0, 2.68, 2.7, 0.35, sub, size=13, color=MUTED)
    bulletize(text(s, x + 0.3, 3.35, 3.35, 2.2, bullets, size=15, color=INK, space_after=10))
footer(s, n)
notes(s, "We compare three representations. TF-IDF on the text lemmatized with spaCy, removing very rare and very "
         "frequent terms; we tried bigrams and they did not improve on validation, so we kept unigrams. Word2Vec is "
         "trained on our own corpus so technical terms get a vector; the document is the mean of its words and unknown "
         "words are ignored. And frozen BERT: we feed it the original text, average the vectors of all tokens and "
         "truncate to 512, which barely matters because the abstracts are short.")

# =============== 7. Models ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Two classifiers and a retrained BERT", "Models and hyperparameters chosen on validation")
mods = [("Logistic regression", "scikit-learn", "C ∈ {0.01 … 100} × class_weight\n10 combinations per representation"),
        ("MLP", "PyTorch", "Hidden layer {256, 512} × dropout {0.2, 0.5}\nAdam + early stopping (patience 4)"),
        ("Fine-tuned BERT", "Hugging Face · T4 GPU", "lr 2e-5 · 3 epochs · 10% warmup\nBest epoch by validation macro F1")]
for i, (h, sub, b) in enumerate(mods):
    y = 1.95 + i * 1.6
    card(s, 0.6, y, 5.0, 1.45, name=h)
    text(s, 0.85, y + 0.15, 4.5, 0.4, h, size=20, font=HEAD, bold=True, color=NAVY)
    text(s, 0.85, y + 0.55, 4.5, 0.3, sub, size=12, color=MUTED, bold=True)
    text(s, 0.85, y + 0.85, 4.5, 0.6, b.split("\n"), size=13, color=INK, space_after=0)
picture(s, "logreg_validation_curves.png", 5.9, 1.95, 6.9, 2.3)
picture(s, "mlp_learning_curves.png", 5.9, 4.35, 6.9, 2.4)
footer(s, n)
notes(s, "On each representation we train a logistic regression and a simple PyTorch neural network. The top curves are "
         "the validation macro F1 against regularization: with TF-IDF the choice matters a lot, and balanced class "
         "weights help; with the dense representations the curves are almost flat, so the limit is the representation. "
         "The bottom curves are the MLP learning curves: the training loss keeps going down but the validation F1 levels "
         "off early, and early stopping cuts there. Finally, we fine-tuned the whole BERT for the task on a Colab GPU, "
         "to compare frozen and retrained BERT.")

# =============== 8. Level-2 results ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
order = r2.drop(index="majority").sort_values("test_macroF1", ascending=True)
title(s, "The simplest model ties with the most expensive one", "Test macro F1 · level 2 (39 classes)")
cd = CategoryChartData()
cd.categories = [NICE[m] for m in order.index]
cd.add_series("Macro F1 (test)", [round(v, 3) for v in order["test_macroF1"]])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.85), Inches(7.6), Inches(5.0), cd)
gf.name = "Level-2 F1 chart"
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
       [(f"{NICE[best]}: best on validation", {"size": 15, "color": MUTED})]]
text(s, 8.5, 1.95, 4.3, 1.4, txt, space_after=2)
if has_ft:
    d, lo, hi = pairs["finetuned_bert"]
    text(s, 8.5, 3.35, 4.3, 1.5,
         [[("vs. fine-tuned BERT: ", {"bold": True, "color": NAVY}), (f"{'+' if d >= 0 else ''}{fmt(d)} ", {}),
           (f"[95% CI {fmt(lo)}, {fmt(hi)}]", {"color": MUTED})],
          "The interval contains 0: not significant." if lo < 0 < hi else "The difference is significant."],
         size=15)
others_sig = all(not (lo < 0 < hi) for m, (d, lo, hi) in pairs.items() if m != "finetuned_bert")
text(s, 8.5, 4.95, 4.3, 1.7,
     [[("TF-IDF > Word2Vec ≈ frozen BERT", {"bold": True, "color": NAVY})],
      "Specific technical words are the best clue to the area." +
      (" Against all the other models, the advantage is significant." if others_sig else "")], size=15)
footer(s, n)
ft_txt = (f"The fine-tuned BERT reaches {fmt(r2.loc['finetuned_bert', 'test_macroF1'])} and a much higher accuracy "
          f"({pct(r2.loc['finetuned_bert', 'test_acc'])} vs. {pct(r2.loc[best, 'test_acc'])}), but the macro-F1 difference "
          "is not significant according to the paired bootstrap: it gets more of the large classes right, not the small "
          "ones. ") if has_ft else ""
notes(s, f"This is the central result. The best model on validation is logistic regression on TF-IDF, with a test macro "
         f"F1 of {fmt(r2.loc[best, 'test_macroF1'])}, against 0.005 for the baseline. " + ft_txt +
         "What is clear is that TF-IDF beats Word2Vec and frozen BERT, with both logistic regression and the MLP. Our "
         "interpretation: to decide the area of a project, the presence of specific technical terms is the best clue, "
         "and TF-IDF keeps it intact, while averaging embeddings dilutes it.")

# =============== 9. Where models fail ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Half of the “errors” are another label of the project", f"Error analysis · {NICE[best]}")
picture(s, "confusion_matrix.png", 0.4, 1.8, 6.0, 5.1)
stat(s, 6.9, 1.9, 5.8, pct(E_best["other"]),
     "of the errors predict another category the project also has (ambiguity, not failure)", size=44)
stat(s, 6.9, 3.6, 5.8, pct(E_best["sib"]),
     f"of the errors are between level-1 “siblings” (by chance it would be {pct(rand_sib)})", size=44)
stat(s, 6.9, 5.3, 5.8, f"{pct(E_best['acc'])} → {pct(E_best['relaxed'])}",
     "strict → “relaxed” accuracy (any label of the project counts)", size=36)
footer(s, n)
notes(s, "For us this is the most interesting number. The confusion matrix is ordered by level-1 area, so sibling "
         "categories form blocks. When the model is wrong, in "
         f"{pct(E_best['other'])} of the cases it predicts another level-2 category that the project also has: that is "
         "not a failure of the model, it is the ambiguity of keeping a single label. If any of the project's labels is "
         f"accepted, accuracy goes from {pct(E_best['acc'])} to {pct(E_best['relaxed'])}. Also, "
         f"{pct(E_best['sib'])} of the errors are between sibling categories, against {pct(rand_sib)} by chance. "
         "The most frequent confusions make sense: basic medicine with clinical medicine, or computer science with "
         "electrical engineering.")

# =============== 10. Level 1 ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "With 6 classes everything rises, TF-IDF still leads", "Same setup repeated at level 1 · test macro F1")
models = [m for m in ["logreg_tfidf", "logreg_w2v", "logreg_bert", "mlp_tfidf", "mlp_w2v", "mlp_bert"] if m in r1.index]
cd = CategoryChartData()
cd.categories = [NICE[m].replace("frozen ", "") for m in models]
cd.add_series("Level 2 (39 classes)", [round(r2.loc[m, "test_macroF1"], 3) for m in models])
cd.add_series("Level 1 (6 classes)", [round(r1.loc[m, "test_macroF1"], 3) for m in models])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.85), Inches(8.2), Inches(5.0), cd)
gf.name = "Level 1 vs level 2 chart"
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


text(s, 9.0, 1.95, 3.8, 0.4, "Ranking of representations", size=18, font=HEAD, bold=True, color=NAVY)
rk = [("LogReg", ranking(r2, "logreg"), ranking(r1, "logreg")), ("MLP", ranking(r2, "mlp"), ranking(r1, "mlp"))]
y = 2.5
for algo, a, b in rk:
    text(s, 9.0, y, 3.8, 0.3, algo, size=14, bold=True, color=MUTED)
    text(s, 9.0, y + 0.32, 3.8, 0.7, [[("L2: ", {"bold": True}), (a, {})], [("L1: ", {"bold": True}), (b, {})]],
         size=14, space_after=2)
    y += 1.35
best1 = r1.drop(index="majority").sort_values("val_macroF1").index[-1]
text(s, 9.0, 5.25, 3.8, 1.5, [[("Best at level 1: ", {"bold": True, "color": NAVY}),
                               (f"{NICE[best1]} ({fmt(r1.loc[best1, 'test_macroF1'])})", {})],
                              "The gaps between representations narrow with 6 classes."], size=14)
footer(s, n)
notes(s, "We repeat the same setup with the 6 level-1 classes, choosing the hyperparameters again on validation. "
         f"Everything rises a lot: the best logistic regression goes from {fmt(r2.loc['logreg_tfidf', 'test_macroF1'])} "
         f"to {fmt(r1.loc['logreg_tfidf', 'test_macroF1'])}. With logistic regression the ranking of the representations "
         "does not change: TF-IDF, Word2Vec, BERT. With the MLP, Word2Vec moves ahead of TF-IDF, but by 0.001, well inside "
         "the confidence interval, so we do not interpret it. What we do see is that with fewer classes the dense "
         "representations get closer to TF-IDF: lexical detail matters more the finer the classification.")

# =============== 11-12. Extension: multi-label ===============
EXT = os.path.join(ROOT, "extension")
ml = pd.read_csv(os.path.join(EXT, "results", "results_multilabel.csv"))
ml_trained = ml[ml["threshold"] != "-"]
ml_best = ml_trained.sort_values("val_macro_f1", ascending=False).iloc[0]
# one row per model: the threshold variant with the best validation macro F1
ml_sel = ml_trained.sort_values("val_macro_f1", ascending=False).drop_duplicates("model")
ml_lr = ml_sel.set_index("model").loc["logreg_tfidf"]
ml_ft = ml_sel.set_index("model").loc["finetuned_bert"] if "finetuned_bert" in set(ml_sel["model"]) else None
lab_per_proj, single_share = 2.21, 0.321   # from the extension notebook (train split)

s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Extension: predict every area of a project", "Multi-label classification · same split, classes and representations")
picture(s, "../extension/figures/ml_label_stats.png", 0.5, 1.85, 7.4, 3.4)
stat(s, 0.7, 5.35, 3.4, f"{lab_per_proj:.2f}", "level-2 categories per project on average", size=36)
stat(s, 4.3, 5.35, 3.4, f"{100 * single_share:.0f}%", "of projects have a single category", size=36)
steps = [("Target", "39-position binary vector with all the project's level-2 categories"),
         ("Models", "LogReg one-vs-rest · MLP with sigmoid + BCE · BERT fine-tuned multi-label"),
         ("Threshold", "Global or per class, tuned on validation; at least one label per project"),
         ("Metrics", "Macro F1 (main), micro F1, subset accuracy, Hamming loss, top-1 hit")]
for i, (h, b) in enumerate(steps):
    y = 1.95 + i * 1.22
    badge(s, 8.3, y, str(i + 1), d=0.5, size=16)
    text(s, 9.0, y - 0.02, 3.9, 0.4, h, size=18, font=HEAD, bold=True, color=NAVY)
    text(s, 9.0, y + 0.4, 3.9, 0.75, b, size=13, color=INK)
footer(s, n)
notes(s, "As the extension we went back to the labels we had discarded and treated the problem as it really is: each "
         f"project can belong to several areas. On average a project has {lab_per_proj:.2f} level-2 categories, and only "
         f"{100 * single_share:.0f}% have a single one. We kept the same projects, split, classes and representations. The "
         "target becomes a binary vector of 39 positions; logistic regression becomes one-vs-rest, the neural networks get "
         "one sigmoid per class and a binary cross-entropy loss, and BERT is fine-tuned in multi-label mode. A class is "
         "predicted when its probability passes a threshold, which we tune on validation, either one global value or one "
         "per class. The metrics change too: macro F1 is still our main metric, plus micro F1, subset accuracy, Hamming "
         "loss and the top-1 hit, which is the multi-label version of the relaxed accuracy.")

s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Multi-label recovers most of the lost F1", "Test results · each model with its best threshold on validation")
order_ml = ml_sel.sort_values("test_macro_f1")
NICE_ML = dict(NICE)
cd = CategoryChartData()
cd.categories = ["Single-label LogReg + TF-IDF"] + [NICE_ML.get(m, m) for m in order_ml["model"]]
single_row = ml[ml["model"] == "single_label_logreg_tfidf"]
single_macro = single_row["test_macro_f1"].iloc[0] if len(single_row) else 0.377
single_micro = single_row["test_micro_f1"].iloc[0] if len(single_row) else 0.465
cd.add_series("Macro F1", [round(single_macro, 3)] + [round(v, 3) for v in order_ml["test_macro_f1"]])
cd.add_series("Micro F1", [round(single_micro, 3)] + [round(v, 3) for v in order_ml["test_micro_f1"]])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.85), Inches(7.6), Inches(5.0), cd)
gf.name = "Multi-label F1 chart"
ch = gf.chart
style_chart(ch, legend=True)
ch.value_axis.maximum_scale = 0.8
ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.number_format = '0.0'
ch.value_axis.tick_labels.number_format_is_linked = False
ch.category_axis.tick_labels.font.size = Pt(11)
pl = ch.plots[0]
pl.gap_width = 50
pl.overlap = -5
pl.has_data_labels = True
pl.data_labels.number_format = '0.00'
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(10)
pl.data_labels.font.color.rgb = INK
for ser, col in zip(pl.series, [NAVY, RGBColor(0x9A, 0xA6, 0xC0)]):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = col
stat(s, 8.5, 1.9, 4.3, f"{single_macro:.2f} → {ml_lr['test_macro_f1']:.2f}",
     "macro F1 of LogReg + TF-IDF: single-label vs multi-label (+0.18, significant)", size=34)
stat(s, 8.5, 3.55, 4.3, f"{100 * ml_lr['test_top1_hit']:.0f}%",
     f"of projects get a correct category first (single-label: 75%)", size=34)
if ml_ft is not None:
    text(s, 8.5, 5.2, 4.3, 1.6,
         [[("Fine-tuned BERT: ", {"bold": True, "color": NAVY}),
           (f"best top-1 hit ({100 * ml_ft['test_top1_hit']:.0f}%), subset accuracy on par ({ml_ft['test_subset_acc']:.2f}), "
            f"but macro F1 only {ml_ft['test_macro_f1']:.2f}.", {})],
          [("Per-class thresholds ", {"bold": True, "color": NAVY}), ("overfit validation: no gain on test.", {})]],
         size=14)
footer(s, n)
notes(s, f"Treating the problem as multi-label pays off. With the same simple model, logistic regression on TF-IDF, the "
         f"macro F1 measured against all the project's categories goes from {single_macro:.2f} for the single-label model "
         f"to {ml_lr['test_macro_f1']:.2f}, a significant difference, and the most probable category is correct for "
         f"{100 * ml_lr['test_top1_hit']:.0f}% of the projects. The ranking of the basic project holds: TF-IDF with logistic "
         "regression is still the best, significantly ahead of Word2Vec and frozen BERT. The fine-tuned BERT is the best on "
         "top-1 hit and matches it on subset accuracy, so it does well on the large categories, but with only three epochs its macro F1 "
         "stays lower: the same pattern we saw in the basic project. Two more findings: per-class thresholds look better on "
         "validation but do not beat a single global threshold on test, so they overfit; and the MLP on sparse TF-IDF does "
         "not learn the small classes with this loss, a negative result we report as such.")

# =============== 13. Conclusions ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, NAVY)
title(s, "Conclusions", dark=True)
concl = [("Simple works", f"LogReg + TF-IDF ({fmt(r2.loc[best, 'test_macroF1'])}) ties statistically with fine-tuned BERT, at a fraction of the cost."),
         ("Vocabulary rules", "TF-IDF beats Word2Vec and frozen BERT, in the basic project and in the extension."),
         ("The ceiling is the label", f"{pct(E_best['other'])} of the errors are another valid label; predicting all labels lifts macro F1 to {ml_lr['test_macro_f1']:.2f}."),
         ("Limitations", "A single validation split, fine-tuning with one seed, and labels partly generated from the text itself.")]
for i, (h, b) in enumerate(concl):
    x = 0.6 + (i % 2) * 6.15
    y = 1.65 + (i // 2) * 2.55
    card(s, x, y, 5.95, 2.3, fill=NAVY2, name=h)
    badge(s, x + 0.3, y + 0.3, str(i + 1))
    text(s, x + 1.05, y + 0.32, 4.6, 0.45, h, size=22, font=HEAD, bold=True, color=GOLD)
    text(s, x + 1.05, y + 0.85, 4.6, 1.3, b, size=16, color=WHITE)
footer(s, n, dark=True)
notes(s, "To close, four ideas. First: the simplest model, a logistic regression on TF-IDF, performs as well as a "
         "fine-tuned BERT, which is much more expensive to train. Second: for this task, technical vocabulary matters "
         "more than the general semantics captured by embeddings, and this holds in the extension too. Third: the ceiling "
         "is in the label: half of the errors were another valid category, and when we predict all the categories the "
         "macro F1 rises from 0.38 to 0.57. And fourth, the limitations: a single validation split, fine-tuning with one "
         "seed, and, as the assignment warns, labels partly generated by automatic tools from the same text.")

# =============== 14. Future work ===============
s = prs.slides.add_slide(BLANK); n += 1
bg(s, WHITE)
title(s, "Future work", "Beyond the multi-label extension")
fut = [("Longer multi-label fine-tuning", "More epochs and a class-weighted BCE: its validation F1 was still rising."),
       ("Hierarchical", "Level 1 first and then level 2 within that branch, vs. the flat classifier."),
       ("Zero-shot with an LLM", "Classify without labelled examples using a local model, on a subset of the test set."),
       ("Metadata vs. text", "How much can be guessed from cost, country or duration alone? What does the abstract add?")]
for i, (h, b) in enumerate(fut):
    x = 0.6 + (i % 2) * 6.15
    y = 1.95 + (i // 2) * 2.35
    card(s, x, y, 5.95, 2.1, name=h)
    badge(s, x + 0.3, y + 0.3, "→", size=18)
    text(s, x + 1.05, y + 0.3, 4.6, 0.45, h, size=20, font=HEAD, bold=True, color=NAVY)
    text(s, x + 1.05, y + 0.8, 4.6, 1.2, b, size=15, color=INK)
footer(s, n)
notes(s, "As next steps: train the multi-label BERT for longer and with class weights, since its validation score was "
         "still going up; try a hierarchical classifier; compare with an LLM in zero-shot mode; and measure how much the "
         "text adds over the project metadata. Thank you; we are happy to take questions.")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
prs.save(OUT)
print("OK", OUT, n, "slides")
