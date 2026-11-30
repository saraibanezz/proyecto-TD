"""Writes Extension_Multilabel.ipynb (run once: python extension/build_extension_nb.py)."""
import json, os

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md(r'''
# Extension: multi-label classification of H2020 projects

In the basic project each project gets **one** label (its first level-2 EuroSciVoc category), and the
error analysis showed that about half of the "errors" of the best models were **another category that
the project also has**. Here we treat the problem as it really is: each project can belong to
**several** level-2 categories.

What changes with respect to the basic project:
- **Target**: a binary vector of 39 positions (1 = the project has that level-2 category).
- **Output layer and loss**: one independent sigmoid per class and binary cross-entropy
  (one-vs-rest for logistic regression).
- **Decision threshold**: a class is predicted when its probability exceeds a threshold. The
  threshold (global, or one per class) is **tuned on validation**, never on test. Every project gets at
  least one label (if no class passes the threshold, the most probable one is predicted).
- **Metrics**: subset accuracy (exact match), micro F1, macro F1, samples F1 and Hamming loss, with
  95 % bootstrap confidence intervals on test.

The data, the **train/validation/test split** (same projects as in the basic project) and the three
representations are the same as in `ProyectoTD.ipynb`.

**How to run it on Google Colab**
1. *Runtime → Change runtime type → T4 GPU* (needed for BERT fine-tuning).
2. In your Google Drive, put `projects.xlsx` and `SciVocCodes.xlsx` in `MyDrive/H2020/`.
3. *Runtime → Run all*. Accept the Google Drive permission when asked.
4. Results are written to `MyDrive/proyectoTD_out/extension/` (`results/`, `figures/`). The last cell
   also zips them and downloads `extension_results.zip`.

If `MyDrive/proyectoTD_out/artifacts/` contains files from a previous run of the main notebook
(`train.pkl`, `val.pkl`, `test.pkl` with the clean text, `bert_raw.npz`), they are reused to save time.
Outside Colab, the notebook reads `H2020/` and `artifacts/` from the repository and writes to `extension/`.
''')

md("## 0 - Setup: data from Google Drive, output folders")

code(r'''
import sys, os, ast, json, copy, itertools, time, warnings
IN_COLAB = "google.colab" in sys.modules

# Keep the output clean: Hugging Face prints informational warnings (anonymous Hub access, the
# expected "LOAD REPORT" when a classification head is added to BERT) and download progress bars.
# They do not affect the results, so they are silenced before the libraries are imported.
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
warnings.filterwarnings("ignore", message=".*pin_memory.*")

if IN_COLAB:
    # Gensim is not preinstalled on Colab
    get_ipython().system("pip install -q gensim")
    # ---- Read the data from Google Drive ----
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE = "/content/drive/MyDrive"
    DATA_DIR = f"{DRIVE}/H2020"                          # projects.xlsx + SciVocCodes.xlsx
    CACHE_DIR = f"{DRIVE}/proyectoTD_out/artifacts"      # cache shared with the main notebook
    OUT_DIR = f"{DRIVE}/proyectoTD_out/extension"        # results of this notebook (saved to Drive)
    MAIN_RES_DIR = f"{DRIVE}/proyectoTD_out/results"     # single-label results of the main notebook
else:
    DATA_DIR, CACHE_DIR, OUT_DIR, MAIN_RES_DIR = "../H2020", "../artifacts", ".", "../results"
    if not os.path.exists(DATA_DIR):                     # also allow running from the repo root
        DATA_DIR, CACHE_DIR, OUT_DIR, MAIN_RES_DIR = "H2020", "artifacts", "extension", "results"

FIG_DIR = os.path.join(OUT_DIR, "figures")
RES_DIR = os.path.join(OUT_DIR, "results")
PRED_DIR = os.path.join(RES_DIR, "probs")
for d in [CACHE_DIR, FIG_DIR, RES_DIR, PRED_DIR]:
    os.makedirs(d, exist_ok=True)

for f in ["projects.xlsx", "SciVocCodes.xlsx"]:
    assert os.path.exists(os.path.join(DATA_DIR, f)), f"Missing {f} in {DATA_DIR}"
print("Data:", DATA_DIR, "| cache:", CACHE_DIR, "| outputs:", OUT_DIR)
''')

code(r'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, accuracy_score, hamming_loss
import transformers, datasets
transformers.logging.set_verbosity_error()
datasets.disable_progress_bars()

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
''')

md(r'''
## 1 - Multi-label target

Exactly the same project selection as the basic project (projects whose first EuroSciVoc code reaches
level 2: 90.31 %), so the split is identical. For each project we now keep **all** its level-2
categories (from all its codes), in addition to the single label of the basic project. The label
space is kept at the same 39 classes; categories that only appear as secondary labels are ignored
(the cell prints which ones and how many projects they affect).
''')

code(r'''
df = pd.read_excel(os.path.join(DATA_DIR, "projects.xlsx"))
voc = pd.read_excel(os.path.join(DATA_DIR, "SciVocCodes.xlsx")).dropna(subset=["code"])
path = dict(zip(voc["code"].astype(int), voc["full_path"].str.strip("/").str.split("/")))

def codes_of(s):
    return [] if pd.isna(s) else ast.literal_eval(s)

df["code"] = df["euroSciVocCode"].apply(lambda s: (codes_of(s) or [None])[0])
ok = df["code"].apply(lambda c: c in path and len(path[c]) >= 2)
data = df[ok].copy()
data["label_l1"] = data["code"].apply(lambda c: path[c][0])
data["label_l2"] = data["code"].apply(lambda c: path[c][1])

def all_l2(s):
    """Sorted list of every level-2 category reachable from the project's codes."""
    return sorted({path[c][1] for c in codes_of(s) if c in path and len(path[c]) >= 2})

data["labels_l2"] = data["euroSciVocCode"].apply(all_l2)
print(len(data), "of", len(df), "->", round(100 * len(data) / len(df), 2), "% kept")

# Same split as the main notebook (same data order, stratification and seed)
train, rest = train_test_split(data, test_size=0.30, stratify=data["label_l2"], random_state=42)
val, test = train_test_split(rest, test_size=0.50, stratify=rest["label_l2"], random_state=42)
print("train", len(train), "| val", len(val), "| test", len(test))

classes = sorted(train["label_l2"].unique())
# A few level-2 categories only ever appear as secondary labels (never as the first one). They are
# dropped so that the label space is exactly the 39 classes of the basic project.
extra = sorted({c for labs in data["labels_l2"] for c in labs} - set(classes))
print("Secondary-only categories ignored:", extra,
      f"({sum(any(c in extra for c in labs) for labs in data['labels_l2'])} projects affected)")
for part in (train, val, test):
    part["labels_l2"] = part["labels_l2"].apply(lambda labs: [c for c in labs if c in classes])
mlb = MultiLabelBinarizer(classes=classes)
Y_tr = mlb.fit_transform(train["labels_l2"])
Y_va = mlb.transform(val["labels_l2"])
Y_te = mlb.transform(test["labels_l2"])
y_te_single = test["label_l2"].map({c: i for i, c in enumerate(classes)}).values
print(len(classes), "classes")
''')

code(r'''
# How multi-label is the problem?
n_lab = Y_tr.sum(1)
print(f"Labels per project (train): mean={n_lab.mean():.2f}, median={np.median(n_lab):.0f}, max={n_lab.max()}")
print(f"Projects with a single level-2 category: {np.mean(n_lab == 1):.1%}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
vc = pd.Series(n_lab).value_counts().sort_index()
axes[0].bar(vc.index, vc.values)
axes[0].set_xlabel("Level-2 categories per project"); axes[0].set_ylabel("Projects (train)")
axes[0].set_title("Label cardinality")

# Positive examples per class: single-label (first label only) vs multi-label (all labels)
pos = pd.DataFrame({"single-label": train["label_l2"].value_counts().reindex(classes).fillna(0),
                    "multi-label": pd.Series(Y_tr.sum(0), index=classes)}).sort_values("multi-label")
pos.plot.barh(ax=axes[1], fontsize=6, width=0.8)
axes[1].set_xlabel("Positive projects in train"); axes[1].set_title("Examples per class")
plt.tight_layout()
plt.savefig(FIG_DIR + "/ml_label_stats.png", dpi=150, bbox_inches="tight")
plt.show()
print("Classes gaining the most examples:", (pos["multi-label"] / pos["single-label"]).sort_values(ascending=False).head(5).round(1).to_dict())
''')

code(r'''
# Most frequent pairs of co-occurring categories (train)
co = Y_tr.T @ Y_tr
pairs = [(classes[i], classes[j], co[i, j]) for i in range(len(classes)) for j in range(i + 1, len(classes))]
top_pairs = pd.DataFrame(pairs, columns=["category A", "category B", "projects"]).sort_values("projects", ascending=False)
print(top_pairs.head(12).to_string(index=False))
top_pairs.head(20).to_csv(os.path.join(RES_DIR, "top_cooccurrences.csv"), index=False)
''')

md(r'''
## 2 - Text preprocessing (reused from the main notebook when cached)
''')

code(r'''
def cached_split(name, part):
    fp = os.path.join(CACHE_DIR, f"{name}.pkl")
    if os.path.exists(fp):
        c = pd.read_pickle(fp)
        if "clean" in c.columns and list(c.index) == list(part.index):
            return c["clean"]
    return None

cached = [cached_split(n, p) for n, p in [("train", train), ("val", val), ("test", test)]]
if all(c is not None for c in cached):
    train["clean"], val["clean"], test["clean"] = cached
    print("Clean text loaded from the cache (same split as the main notebook)")
else:
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except OSError:
        get_ipython().system("python -m spacy download en_core_web_sm")
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

    def preprocess(texts):
        return [" ".join(t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop and len(t) > 2)
                for doc in nlp.pipe(texts, batch_size=200)]

    for part, name in [(train, "train"), (val, "val"), (test, "test")]:
        part["clean"] = preprocess(part["summary"])
        part.to_pickle(os.path.join(CACHE_DIR, f"{name}.pkl"))
    print("Clean text computed with spaCy and cached")
''')

md(r'''
## 3 - Representations (same settings as the basic project, fitted on train only)
''')

code(r'''
# TF-IDF
tfidf = TfidfVectorizer(sublinear_tf=True, min_df=5, max_df=0.5, ngram_range=(1, 1))
X_tr = tfidf.fit_transform(train["clean"]); X_va = tfidf.transform(val["clean"]); X_te = tfidf.transform(test["clean"])

# Word2Vec trained on the clean training abstracts, document = mean of its word vectors
from gensim.models import Word2Vec
tok = lambda s: [t.split() for t in s]
w2v = Word2Vec(tok(train["clean"]), vector_size=200, window=5, min_count=5, sg=1, epochs=10, workers=1, seed=SEED)
def doc_matrix(texts):
    out = []
    for d in tok(texts):
        vs = [w2v.wv[t] for t in d if t in w2v.wv]
        out.append(np.mean(vs, axis=0) if vs else np.zeros(200))
    return np.vstack(out)
sc = StandardScaler().fit(doc_matrix(train["clean"]))
Z_tr, Z_va, Z_te = (sc.transform(doc_matrix(p["clean"])) for p in (train, val, test))

# Frozen BERT (mean pooling, 512 tokens): reuse the cached embeddings when available
RAW = os.path.join(CACHE_DIR, "bert_raw.npz")
if os.path.exists(RAW) and np.load(RAW)["tr"].shape[0] == len(train):
    raw = np.load(RAW); E_tr, E_va, E_te = raw["tr"], raw["va"], raw["te"]
    print("BERT embeddings loaded from the cache")
else:
    from transformers import AutoTokenizer, AutoModel
    btok = AutoTokenizer.from_pretrained("bert-base-uncased")
    bert = AutoModel.from_pretrained("bert-base-uncased").to(device).eval()
    @torch.no_grad()
    def embed(texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            b = btok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                h = bert(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h.float() * m).sum(1) / m.sum(1)).cpu().numpy())
        return np.vstack(out)
    E_tr, E_va, E_te = (embed(p["summary"].tolist()) for p in (train, val, test))
    np.savez(RAW, tr=E_tr, va=E_va, te=E_te)
    del bert
sc_b = StandardScaler().fit(E_tr)
E_tr, E_va, E_te = sc_b.transform(E_tr), sc_b.transform(E_va), sc_b.transform(E_te)

REPS = {"tfidf": (X_tr, X_va, X_te), "w2v": (Z_tr, Z_va, Z_te), "bert": (E_tr, E_va, E_te)}
print({k: v[0].shape for k, v in REPS.items()})
''')

md(r'''
## 4 - Thresholds and metrics

- `binarize`: a class is predicted when its probability is ≥ its threshold; if no class passes, the
  most probable class is predicted, so every project gets at least one label.
- **Global threshold**: one value for all classes, chosen on validation (grid 0.05-0.95) to maximize
  the macro F1.
- **Per-class thresholds**: one value per class, each chosen on validation to maximize that class's F1
  (classes with no positive in validation keep the global threshold).
- Main metric: **macro F1** (as in the basic project, every class weighs the same). We also report
  micro F1, samples F1, subset accuracy (exact match of the whole label set) and Hamming loss.
- For comparison with the basic project: **top-1 hit** = the most probable class is one of the
  project's categories (the multi-label equivalent of the basic project's "relaxed accuracy").
''')

code(r'''
GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)

def binarize(prob, thr):
    P = (prob >= thr).astype(int)
    empty = P.sum(1) == 0
    P[empty, prob[empty].argmax(1)] = 1
    return P

def macro(Y, P):
    return f1_score(Y, P, average="macro", zero_division=0)

def tune_global(Y, prob):
    scores = [macro(Y, binarize(prob, t)) for t in GRID]
    return float(GRID[int(np.argmax(scores))])

def tune_per_class(Y, prob, t_global):
    thr = np.full(Y.shape[1], t_global)
    for j in range(Y.shape[1]):
        if Y[:, j].sum() == 0:
            continue
        f = [f1_score(Y[:, j], (prob[:, j] >= t).astype(int), zero_division=0) for t in GRID]
        thr[j] = GRID[int(np.argmax(f))]
    return thr

def ml_metrics(Y, P, prob=None):
    m = {"subset_acc": accuracy_score(Y, P),
         "micro_f1": f1_score(Y, P, average="micro", zero_division=0),
         "macro_f1": macro(Y, P),
         "samples_f1": f1_score(Y, P, average="samples", zero_division=0),
         "hamming": hamming_loss(Y, P),
         "labels_per_project": P.sum(1).mean()}
    if prob is not None:
        m["top1_hit"] = Y[np.arange(len(Y)), prob.argmax(1)].mean()
    return m

def bootstrap(Y, P, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    ma, mi = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(Y), len(Y))
        ma.append(macro(Y[i], P[i])); mi.append(f1_score(Y[i], P[i], average="micro", zero_division=0))
    return np.percentile(ma, [2.5, 97.5]), np.percentile(mi, [2.5, 97.5])

RESULTS_FILE = os.path.join(RES_DIR, "results_multilabel.csv")
THR_FILE = os.path.join(RES_DIR, "thresholds.json")

def evaluate(name, prob_va, prob_te):
    """Tune both thresholds on validation, evaluate on test, save probabilities and results."""
    np.save(f"{PRED_DIR}/{name}_val.npy", prob_va.astype(np.float32))
    np.save(f"{PRED_DIR}/{name}_test.npy", prob_te.astype(np.float32))
    t_g = tune_global(Y_va, prob_va)
    t_c = tune_per_class(Y_va, prob_va, t_g)
    thr_all = json.load(open(THR_FILE)) if os.path.exists(THR_FILE) else {}
    thr_all[name] = {"global": t_g, "per_class": dict(zip(classes, map(float, t_c)))}
    json.dump(thr_all, open(THR_FILE, "w"), indent=1)
    rows = []
    for kind, thr in [("global", t_g), ("per-class", t_c)]:
        P_va, P_te = binarize(prob_va, thr), binarize(prob_te, thr)
        (ma_lo, ma_hi), (mi_lo, mi_hi) = bootstrap(Y_te, P_te)
        row = {"model": name, "threshold": kind, "val_macro_f1": macro(Y_va, P_va),
               **{f"test_{k}": v for k, v in ml_metrics(Y_te, P_te, prob_te).items()},
               "test_macro_f1_ci_low": ma_lo, "test_macro_f1_ci_high": ma_hi,
               "test_micro_f1_ci_low": mi_lo, "test_micro_f1_ci_high": mi_hi}
        rows.append(row)
        print(f"{name:>16} | {kind:9} thr | val macro-F1={row['val_macro_f1']:.3f} | test macro-F1="
              f"{row['test_macro_f1']:.3f} [{ma_lo:.3f}-{ma_hi:.3f}] micro-F1={row['test_micro_f1']:.3f} "
              f"subset={row['test_subset_acc']:.3f} top1={row['test_top1_hit']:.3f} "
              f"labels/proj={row['test_labels_per_project']:.2f}")
    res = pd.read_csv(RESULTS_FILE) if os.path.exists(RESULTS_FILE) else pd.DataFrame()
    if len(res):
        res = res[res["model"] != name]
    pd.concat([res, pd.DataFrame(rows)], ignore_index=True).to_csv(RESULTS_FILE, index=False)
    return rows
''')

md(r'''
## 5 - Reference points

- **Most frequent class**: always predict the single most frequent category.
- **Best single-label model of the basic project** (LogReg + TF-IDF) used as a multi-label predictor:
  it predicts exactly one label per project. Read from the main notebook's results if available.
''')

code(r'''
def save_fixed(name, P):
    m = ml_metrics(Y_te, P)
    (ma_lo, ma_hi), (mi_lo, mi_hi) = bootstrap(Y_te, P)
    row = {"model": name, "threshold": "-", "val_macro_f1": np.nan, **{f"test_{k}": v for k, v in m.items()},
           "test_top1_hit": Y_te[np.arange(len(Y_te)), P.argmax(1)].mean(),
           "test_macro_f1_ci_low": ma_lo, "test_macro_f1_ci_high": ma_hi,
           "test_micro_f1_ci_low": mi_lo, "test_micro_f1_ci_high": mi_hi}
    res = pd.read_csv(RESULTS_FILE) if os.path.exists(RESULTS_FILE) else pd.DataFrame()
    if len(res):
        res = res[res["model"] != name]
    pd.concat([res, pd.DataFrame([row])], ignore_index=True).to_csv(RESULTS_FILE, index=False)
    print(f"{name}: test macro-F1={m['macro_f1']:.3f} micro-F1={m['micro_f1']:.3f} subset={m['subset_acc']:.3f}")

P_major = np.zeros_like(Y_te); P_major[:, Y_tr.sum(0).argmax()] = 1
save_fixed("most_frequent", P_major)

single_pred = os.path.join(MAIN_RES_DIR, "preds", "L2_logreg_tfidf.npy")
if os.path.exists(single_pred):
    p = np.load(single_pred)
    P_single = np.zeros_like(Y_te); P_single[np.arange(len(p)), p] = 1
    save_fixed("single_label_logreg_tfidf", P_single)
else:
    print("Single-label predictions not found in", MAIN_RES_DIR, "(skipped)")
''')

md(r'''
## 6 - Logistic regression, one-vs-rest

One independent binary logistic regression per class (39 in total). Grid on validation:
`C` × `class_weight`. For each combination the global threshold is tuned on validation, and the
combination with the best validation macro F1 is kept.
''')

code(r'''
C_GRID = {"tfidf": [1, 10, 100], "w2v": [0.01, 0.1, 1], "bert": [0.01, 0.1, 1]}
CW_GRID = [None, "balanced"]

best_lr = {}
for rep, (Xtr, Xva, Xte) in REPS.items():
    t0, best = time.time(), (None, -1, None)
    for C, cw in itertools.product(C_GRID[rep], CW_GRID):
        clf = OneVsRestClassifier(LogisticRegression(C=C, class_weight=cw, max_iter=2000), n_jobs=-1).fit(Xtr, Y_tr)
        pv = clf.predict_proba(Xva)
        f = macro(Y_va, binarize(pv, tune_global(Y_va, pv)))
        print(f"[{rep}] C={C}, class_weight={cw}: val macro-F1={f:.3f}")
        if f > best[1]:
            best = (clf, f, (C, cw))
    best_lr[rep] = best[2]
    print(f"[{rep}] best: C={best[2][0]}, class_weight={best[2][1]} ({time.time() - t0:.0f} s)")
    evaluate(f"logreg_{rep}", best[0].predict_proba(Xva), best[0].predict_proba(Xte))
''')

md(r'''
## 7 - MLP in PyTorch with sigmoid outputs and BCE loss

Same architecture as in the basic project (`Linear → ReLU → Dropout → Linear`), but the output has one
independent sigmoid per class and the loss is `BCEWithLogitsLoss`. Early stopping on the validation
macro F1 (with the global threshold tuned on validation at each epoch).
''')

code(r'''
def to_tensor(X, idx):
    rows = X[idx]
    rows = rows.toarray() if sp.issparse(rows) else rows
    return torch.tensor(rows, dtype=torch.float32, device=device)

@torch.no_grad()
def predict_proba_mlp(model, X, bs=1024):
    model.eval()
    return np.vstack([torch.sigmoid(model(to_tensor(X, np.arange(i, min(i + bs, X.shape[0]))))).cpu().numpy()
                      for i in range(0, X.shape[0], bs)])

def train_mlp_ml(Xtr, Ytr, Xva, Yva, hidden, dropout, lr=1e-3, wd=1e-4, bs=128, max_epochs=40, patience=4):
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    model = nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(hidden, Ytr.shape[1])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss()
    Yt = torch.tensor(Ytr, dtype=torch.float32, device=device)
    hist, best_f1, best_state, bad = [], -1, None, 0
    for epoch in range(max_epochs):
        model.train(); order = rng.permutation(Xtr.shape[0]); total = 0.0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(to_tensor(Xtr, idx)), Yt[idx])
            loss.backward(); opt.step(); total += loss.item() * len(idx)
        pv = predict_proba_mlp(model, Xva)
        f = macro(Yva, binarize(pv, tune_global(Yva, pv)))
        hist.append({"epoch": epoch + 1, "train_loss": total / len(order), "val_macro_f1": f})
        if f > best_f1:
            best_f1, best_state, bad = f, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_f1, pd.DataFrame(hist)

mlp_hist = {}
for rep, (Xtr, Xva, Xte) in REPS.items():
    best = (None, -1, None, None)
    for hidden, dropout in itertools.product([256, 512], [0.2, 0.5]):
        model, f, h = train_mlp_ml(Xtr, Y_tr, Xva, Y_va, hidden, dropout)
        print(f"[{rep}] hidden={hidden}, dropout={dropout}: val macro-F1={f:.3f} ({len(h)} epochs)")
        if f > best[1]:
            best = (model, f, h, (hidden, dropout))
    mlp_hist[rep] = best[2]
    print(f"[{rep}] best: hidden={best[3][0]}, dropout={best[3][1]}")
    evaluate(f"mlp_{rep}", predict_proba_mlp(best[0], Xva), predict_proba_mlp(best[0], Xte))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for rep, h in mlp_hist.items():
    axes[0].plot(h["epoch"], h["train_loss"], marker="o", label=rep)
    axes[1].plot(h["epoch"], h["val_macro_f1"], marker="o", label=rep)
axes[0].set_title("Training loss (BCE)"); axes[1].set_title("Validation macro F1")
for ax in axes:
    ax.set_xlabel("Epoch"); ax.legend()
plt.savefig(FIG_DIR + "/ml_mlp_learning_curves.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md(r'''
## 8 - Fine-tuned BERT, multi-label (GPU)

`bert-base-uncased` with a 39-output head and `problem_type="multi_label_classification"` (sigmoid +
BCE). Same settings as in the basic project: lr 2e-5, 3 epochs, 10 % warmup, weight decay 0.01, best
epoch by validation macro F1 (at threshold 0.5 during training; the final thresholds are tuned on
validation afterwards). The weights of the best epoch are kept in memory by a small callback
instead of reloading a saved checkpoint. About 30-40 min on a Colab T4. Without a GPU, saved probabilities are loaded
if they exist; otherwise the section is skipped.
''')

code(r'''
FT_VAL, FT_TEST = f"{PRED_DIR}/finetuned_bert_val.npy", f"{PRED_DIR}/finetuned_bert_test.npy"
RUN_FINETUNE = torch.cuda.is_available()

if RUN_FINETUNE:
    from datasets import Dataset
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)
    set_seed(SEED)
    ftok = AutoTokenizer.from_pretrained("bert-base-uncased")

    def to_ds(part, Y):
        ds = Dataset.from_dict({"text": part["summary"].tolist(), "labels": Y.astype(np.float32).tolist()})
        return ds.map(lambda b: ftok(b["text"], truncation=True, max_length=512), batched=True, remove_columns=["text"])

    ds_tr, ds_va, ds_te = to_ds(train, Y_tr), to_ds(val, Y_va), to_ds(test, Y_te)
    model = AutoModelForSequenceClassification.from_pretrained(
        "bert-base-uncased", num_labels=len(classes), problem_type="multi_label_classification")

    def compute_metrics(p):
        prob = 1 / (1 + np.exp(-p.predictions))
        P = binarize(prob, 0.5)
        return {"macro_f1": macro(p.label_ids.astype(int), P),
                "micro_f1": f1_score(p.label_ids.astype(int), P, average="micro", zero_division=0)}

    class KeepBestEpoch(TrainerCallback):
        """Copy the weights in memory whenever the validation macro F1 improves.
        (Reloading a saved checkpoint with load_best_model_at_end prints a 'missing keys' warning with
        the bert-base-uncased checkpoint and can leave the LayerNorm weights of the last epoch.)"""
        def __init__(self):
            self.best_f1, self.best_epoch, self.state = -1.0, None, None
        def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
            if metrics and metrics.get("eval_macro_f1", -1) > self.best_f1:
                self.best_f1, self.best_epoch = metrics["eval_macro_f1"], state.epoch
                self.state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    keep_best = KeepBestEpoch()
    args = TrainingArguments(
        output_dir="ft_multilabel", num_train_epochs=3, learning_rate=2e-5,
        per_device_train_batch_size=16, per_device_eval_batch_size=64,
        warmup_steps=int(0.1 * 3 * np.ceil(len(ds_tr) / 16)), weight_decay=0.01,
        eval_strategy="epoch", save_strategy="no",
        fp16=True, seed=SEED, report_to="none", logging_steps=100)
    trainer = Trainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va,
                      data_collator=DataCollatorWithPadding(ftok), compute_metrics=compute_metrics,
                      callbacks=[keep_best])
    trainer.train()
    trainer.model.load_state_dict(keep_best.state)   # restore the best epoch (by validation macro F1)
    print(f"Best epoch: {keep_best.best_epoch:.0f} (validation macro F1 at threshold 0.5 = {keep_best.best_f1:.3f})")
    hist = pd.DataFrame([h for h in trainer.state.log_history if "eval_macro_f1" in h])
    hist.to_csv(os.path.join(RES_DIR, "finetune_history_multilabel.csv"), index=False)
    print(hist[["epoch", "eval_loss", "eval_macro_f1", "eval_micro_f1"]])
    sig = lambda x: 1 / (1 + np.exp(-x))
    evaluate("finetuned_bert", sig(trainer.predict(ds_va).predictions), sig(trainer.predict(ds_te).predictions))
elif os.path.exists(FT_VAL) and os.path.exists(FT_TEST):
    print("No GPU: loading the saved fine-tuning probabilities")
    evaluate("finetuned_bert", np.load(FT_VAL), np.load(FT_TEST))
else:
    print("No GPU and no saved probabilities: multi-label fine-tuning skipped (run on Colab with a GPU).")
''')

md(r'''
## 9 - Comparative evaluation

The best model is chosen by the **validation** macro F1. Paired bootstrap on test to check whether the
differences between the best model and the rest are significant (same criterion as the basic project).
''')

code(r'''
res = pd.read_csv(RESULTS_FILE)
cols = ["model", "threshold", "val_macro_f1", "test_macro_f1", "test_macro_f1_ci_low", "test_macro_f1_ci_high",
        "test_micro_f1", "test_samples_f1", "test_subset_acc", "test_hamming", "test_top1_hit", "test_labels_per_project"]
print(res[cols].sort_values("val_macro_f1", ascending=False).round(3).to_string(index=False))

trained = res[res["threshold"] != "-"]
best_row = trained.sort_values("val_macro_f1", ascending=False).iloc[0]
BEST, BEST_THR = best_row["model"], best_row["threshold"]
print(f"\nBest configuration on validation: {BEST} with {BEST_THR} thresholds")

thr_all = json.load(open(THR_FILE))
def test_pred(name, kind):
    prob = np.load(f"{PRED_DIR}/{name}_test.npy")
    t = thr_all[name]["global"] if kind == "global" else np.array([thr_all[name]["per_class"][c] for c in classes])
    return binarize(prob, t)

def paired(a, b, n_boot=1000, seed=SEED):
    Pa, Pb = test_pred(*a), test_pred(*b)
    rng = np.random.default_rng(seed); d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(Y_te), len(Y_te))
        d.append(macro(Y_te[i], Pa[i]) - macro(Y_te[i], Pb[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{a[0]} ({a[1]}) - {b[0]} ({b[1]}): {np.mean(d):+.3f} [95% CI {lo:+.3f}, {hi:+.3f}]"
          + ("  -> significant" if lo > 0 or hi < 0 else "  -> NOT significant"))

for _, r in trained.sort_values("val_macro_f1", ascending=False).iterrows():
    if (r["model"], r["threshold"]) != (BEST, BEST_THR):
        paired((BEST, BEST_THR), (r["model"], r["threshold"]))
''')

code(r'''
# Test macro F1 of every model, global vs per-class thresholds
piv = trained.pivot_table(index="model", columns="threshold", values="test_macro_f1")
piv = piv.loc[piv.max(axis=1).sort_values().index]
ax = piv.plot.barh(figsize=(8, 4.5))
for name in ["single_label_logreg_tfidf", "most_frequent"]:
    if name in set(res["model"]):
        ax.axvline(res.loc[res["model"] == name, "test_macro_f1"].iloc[0], ls="--", color="gray")
ax.set_xlabel("Test macro F1 (multi-label)"); ax.set_title("Multi-label models (dashed: reference points)")
plt.savefig(FIG_DIR + "/ml_model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
''')

code(r'''
# Best model: per-class F1 (single-label vs multi-label view) and number of predicted labels
P_best = test_pred(BEST, BEST_THR)
f1_c = pd.Series(f1_score(Y_te, P_best, average=None, zero_division=0), index=classes)
n_pos = pd.Series(Y_tr.sum(0), index=classes)
per_class = pd.DataFrame({"F1": f1_c, "train positives": n_pos,
                          "threshold": [thr_all[BEST]["per_class"][c] if BEST_THR == "per-class" else thr_all[BEST]["global"] for c in classes]})
print(per_class.sort_values("F1").round(3).to_string())
per_class.to_csv(os.path.join(RES_DIR, "per_class_best.csv"))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].scatter(n_pos, f1_c)
axes[0].set_xscale("log"); axes[0].set_xlabel("Positive projects in train (multi-label)"); axes[0].set_ylabel("Test F1")
axes[0].set_title(f"Per-class F1 ({BEST}, {BEST_THR})")
k = np.arange(1, max(Y_te.sum(1).max(), P_best.sum(1).max()) + 1)
axes[1].bar(k - 0.2, [np.sum(Y_te.sum(1) == i) for i in k], width=0.4, label="true")
axes[1].bar(k + 0.2, [np.sum(P_best.sum(1) == i) for i in k], width=0.4, label="predicted")
axes[1].set_xlabel("Labels per project"); axes[1].set_ylabel("Test projects"); axes[1].legend()
axes[1].set_title("How many labels are predicted?")
plt.tight_layout()
plt.savefig(FIG_DIR + "/ml_best_model.png", dpi=150, bbox_inches="tight")
plt.show()
''')

code(r'''
# Multi-label view vs single-label view of the same question
# single-label "relaxed accuracy" (basic project) = the single prediction is one of the project's categories
# multi-label top-1 hit = the most probable class is one of the project's categories
summary = res[["model", "threshold", "test_top1_hit", "test_micro_f1", "test_macro_f1", "test_subset_acc"]]
print(summary.sort_values("test_top1_hit", ascending=False).round(3).to_string(index=False))
''')

md(r'''
## 10 - Save everything to Google Drive

Every result is already written to `OUT_DIR` (on Colab, `MyDrive/proyectoTD_out/extension/`) as it is
computed: `results/results_multilabel.csv`, `results/thresholds.json`, `results/per_class_best.csv`,
`results/top_cooccurrences.csv`, `results/probs/*.npy` and `figures/*.png`. This cell lists them and,
on Colab, also zips them and downloads `extension_results.zip` (keep the tab open until it finishes).
''')

code(r'''
for root, _, files in os.walk(OUT_DIR):
    if "ft_multilabel" in root:
        continue
    for f in sorted(files):
        fp = os.path.join(root, f)
        print(f"{os.path.relpath(fp, OUT_DIR):55s} {os.path.getsize(fp) / 1024:8.1f} KB")

if IN_COLAB:
    import shutil
    zip_path = shutil.make_archive("/content/extension_results", "zip", OUT_DIR)
    shutil.copy(zip_path, os.path.join(os.path.dirname(OUT_DIR), "extension_results.zip"))   # copy in Drive too
    from google.colab import files
    files.download(zip_path)
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 4}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Extension_Multilabel.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("OK", out, len(cells), "cells")
