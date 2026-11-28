# What this project does, step by step

This document explains the project without assuming knowledge of the techniques. The technical
report, with every table and figure, is in the [README](../README.md), and the code is in
[`ProyectoTD.ipynb`](../ProyectoTD.ipynb). (A Spanish version is available in
[`explicacion_practica.md`](explicacion_practica.md).)

---

## 1. The question we are trying to answer

The European Commission funded more than 35,000 research projects under the **Horizon 2020 (H2020)**
programme. Each project has an **abstract** written in English and one or more **thematic
categories** assigned by CORDIS, the service that publishes these data.

The question is:

> **Can a computer read a project's abstract and guess which scientific area it belongs to?**

This is a **text classification** problem: the input is a text and the output is a category chosen
from a closed list. Since the list has many categories, it is called **multi-class** classification.

## 2. The data

We use two Excel files:

| File | Content |
|---|---|
| `projects.xlsx` | One row per project (35,378 in total): title, abstract, dates, cost, coordinating country, thematic codes, etc. |
| `SciVocCodes.xlsx` | The "dictionary" of thematic codes: for each code, its path in the hierarchy. |

### The EuroSciVoc hierarchy

The categories form a tree, like the folders on a computer. For example:

```
natural sciences                      ← level 1 (6 branches used in these data)
└── physical sciences                 ← level 2 (39 categories used in these data)
    └── optics                        ← level 3
        └── laser physics             ← level 4 ...
```

A project can have several codes, and each code can sit at a different level of the tree.

## 3. How we build the "right answer" (the label)

So that every group in the course solves the same problem, the assignment fixes two rules:

1. **We predict level 2** of the tree. Each code is walked "up" the tree to its level-2 ancestor. For
   example, *laser physics* becomes *physical sciences*.
2. **One label per project**: we keep the **first** code of the project that reaches level 2.

Projects without any valid code are discarded. **31,951 of 35,378 (90.31 %)** remain, which is exactly
the control figure given in the assignment. This leaves **39 level-2 categories** and **6 level-1**
categories.

**Careful: this simplifies reality.** Many projects truly belong to several areas, for example an AI
project applied to medicine. Since we keep only the first one, the model sometimes "fails" when it has
actually chosen another correct area of the same project. We measure this later.

## 4. A first look at the data (exploratory analysis)

Before training anything we look at the data:

- **Very unbalanced classes.** The largest category (*biological sciences*) has about 3,500 projects,
  and the smallest (*other medical sciences*) only 9.
- **Abstract length:** about 265 words on average (median 276).
- **By year and country:** almost all projects start between 2015 and 2021, and the countries that
  coordinate the most are the United Kingdom, Spain, Germany, France and Italy.
- **Most frequent words and word cloud**, and the typical words of some categories (for example
  *cell*, *protein* in biology; *data*, *system* in computer science).

### The minimum reference (baseline)

A "dumb classifier" that always answers the most frequent category is right **10.8 %** of the time at
level 2, but its **macro F1** (explained in section 7) is almost **0**. Any useful model has to beat
this clearly.

## 5. Splitting the data: train, tune and examine

We split the projects at random into three groups, keeping the proportion of each category:

| Group | Projects | What it is for |
|---|---|---|
| **Training** (70 %) | 22,365 | The model learns here. |
| **Validation** (15 %) | 4,793 | To choose the model's settings (hyperparameters). |
| **Test** (15 %) | 4,793 | The "final exam". Used only once, at the end. |

The golden rule is that **nothing from the test set is used to make decisions**. If it were, the
results would look better than they really are. For the same reason, everything that is "learned"
from the data (the vocabulary, the word weights, the embeddings, the scalers) is computed **with the
training group only**.

We use a **fixed seed** (`42`) so anyone gets exactly the same split.

## 6. Turning text into numbers (representations)

Models do not understand words, only numbers. We tried three ways of turning each abstract into a
vector of numbers.

### 6.1 TF-IDF: counting words cleverly

1. **Text cleaning** with spaCy: we lowercase everything, remove punctuation, numbers and empty words
   (*the*, *of*...), and reduce each word to its base form (*networks* → *network*, lemmatization).
2. Each abstract becomes a vector with one position per vocabulary word. The value is high if the word
   appears a lot **in that abstract** but rarely **in the rest** (this rewards distinctive words such
   as *photovoltaic* and penalizes words that appear everywhere, such as *project*).
3. We remove words that appear in fewer than 5 abstracts (typos) or in more than half of them (filler).

### 6.2 Word2Vec: words as points on a map

Word2Vec learns a vector of 200 numbers per word, so that words that appear in similar contexts end
up close together. We **trained it on our own abstracts** and it works: the words closest to
*cancer* are *tumour*, *breast*, *prostate*...

The vector of an abstract is the **mean** of the vectors of its words. Words the model does not know
are ignored (only 3 % of them, and almost no abstract ends up empty).

### 6.3 Frozen BERT: a language model that "reads" the whole sentence

BERT is a neural network already trained by Google on a huge amount of text. Unlike Word2Vec, it
understands each word **in its context**. We give it the original abstract (not cleaned), take the
vector it produces for each word piece and average them (*mean pooling*). This gives 768 numbers per
abstract. BERT only accepts 512 word pieces, so longer texts are cut, but this affects only 0.09 % of
the abstracts.

Here BERT is **frozen**: we use it as it is, without changing it.

## 7. The classifying models

With each of the three representations we train two types of model:

- **Logistic regression** (scikit-learn): a simple and robust linear model. We tune the regularization
  `C` and whether small classes get more weight (`class_weight`).
- **Neural network (MLP)** in PyTorch: one hidden layer, with *dropout* against overfitting and
  *early stopping*, i.e. it stops when it no longer improves on validation. We tune the size of the
  layer and the dropout.

We also **fine-tune BERT** with Hugging Face. This time BERT's weights **are retrained** for our task.
It needs a GPU, so it was run on Google Colab.

### How do we measure whether a model is good?

- **Accuracy:** the percentage of correct answers. It is misleading when classes are unbalanced.
- **Macro F1:** a score (F1) is computed for **each** category and then averaged, so all 39 count the
  same. It is our main metric.
- **95 % confidence interval** by *bootstrap*: we repeat the computation 1,000 times on resamples of
  the test set to see how much the score "wobbles". If two models differ by less than the score
  wobbles, **we cannot say that one is better**.

## 8. What comes out

| Model | Test macro F1 (level 2) |
|---|---|
| Logistic regression + TF-IDF | **0.38** |
| Fine-tuned BERT (Colab) | 0.37 |
| MLP + TF-IDF | 0.33 |
| MLP + Word2Vec | 0.32 |
| Logistic regression + Word2Vec | 0.30 |
| Logistic regression + frozen BERT | 0.30 |
| MLP + frozen BERT | 0.29 |
| Always the majority class | 0.005 |

*(The exact figures and their confidence intervals are in the README.)*

**Main takeaways:**

1. **The simplest model ties with the most expensive one.** Logistic regression with TF-IDF and
   fine-tuned BERT are statistically indistinguishable. Fine-tuning gets more projects right (higher
   accuracy: 58 % vs. 50 %), but it does not improve on the small categories.
2. **TF-IDF beats Word2Vec and frozen BERT.** To decide a project's area, specific technical words
   (*photovoltaic*, *neuron*...) are the best clue, and TF-IDF keeps them as they are.
3. **Small categories are the hard ones.** Categories with few examples have a low F1.
4. **Many errors are not real errors:**
   - About **35 %** of the errors happen between "sibling" categories, i.e. in the same level-1
     branch. By chance it would be 22 %.
   - About **half** of the errors predict **another category that the project also has**. If any of
     the project's categories counts as correct, logistic regression goes from 50 % to 75 % correct.
5. **With 6 categories (level 1) everything goes up** (macro F1 ≈ 0.62), and TF-IDF is still the best
   representation with logistic regression.

## 9. Conclusions in one sentence

> A linear model on TF-IDF classifies H2020 projects as well as a fine-tuned BERT, and much of what
> looks like error is explained by projects belonging to several areas at once while we only accept one.

## 10. The extension: predicting all the areas of a project

The assignment proposes an optional **extension**. We chose **multi-label classification**: instead
of one area per project, the model predicts **all** the areas the project belongs to. This attacks
directly the problem we found in section 8: half of the "errors" were another correct area.

- A project has **2.2 areas on average**, and only **32 %** have just one.
- Each model now gives a probability for each of the 39 areas, and an area is predicted when its
  probability passes a **threshold** chosen on the validation group.
- With the same simple model (logistic regression + TF-IDF), the macro F1 measured against all the
  project's areas goes from **0.38** (one label) to **0.57** (several labels), and the most probable
  area is correct for **81 %** of the projects.
- TF-IDF is again the best representation. The fine-tuned BERT gets the exact set of areas right more
  often than any other model, but it is weaker on the small areas.

The notebook is [`extension/Extension_Multilabel.ipynb`](../extension/Extension_Multilabel.ipynb) and
the details are in section 7 of the README.

## 11. Future work

- **Train the multi-label BERT for longer**, with extra weight for the rare areas.
- **Hierarchical classification:** predict level 1 first and then level 2 within that branch.
- **Zero-shot with an LLM:** ask a language model to classify without training it.
- **Metadata vs. text:** see how much can be guessed from the cost, the country or the duration alone.
- **Other contextual models**, such as SciBERT, specialized in scientific texts.
