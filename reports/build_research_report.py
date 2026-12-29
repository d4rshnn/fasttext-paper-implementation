"""Build the five-page fastText project report from checked-in result artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import pymupdf as fitz

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
RESULTS = ROOT / "experiments" / "results"
FIGURES = REPORTS / "figures"
OUTPUT = REPORTS / "FastText_Research_Report_Darshan_Mahale.pdf"
NAVY = "#17324D"
TEAL = "#168C88"
GOLD = "#D49B35"
GRAY = "#5F6B75"
PALE = "#EEF3F6"


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def read_csv(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def make_figures() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = read_csv("optimization_runs.csv")
    controlled = [r for r in rows if float(r["learning_rate"]) == 0.1 and
                  int(r["epochs"]) == 5 and
                  ((r["feature_config"] == "unigram" and int(r["hash_space_size"]) == 50000) or
                   (r["feature_config"] == "unigram_bigram" and int(r["hash_space_size"]) == 100000))]
    series = {}
    for feature in ("unigram", "unigram_bigram"):
        vals = {int(r["embedding_dim"]): 100 * float(r["validation_accuracy"])
                for r in controlled if r["feature_config"] == feature}
        series[feature] = vals
    dims = sorted(series["unigram"])
    if dims != [10, 25, 50, 100] or sorted(series["unigram_bigram"]) != dims:
        raise ValueError("Expected the four recorded controlled IMDb dimension settings")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.6, 3.15), dpi=190)
    ax.plot(dims, [series["unigram"][d] for d in dims], marker="o", linewidth=2.5,
            color=TEAL, label="Unigram")
    ax.set(xlabel="Embedding dimension", ylabel="Validation accuracy (%)",
           title="IMDb accuracy by embedding dimension")
    ax.set_xticks(dims)
    ax.set_ylim(50, 68)
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "imdb_accuracy_by_dimension.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.15), dpi=190)
    x = np.arange(len(dims))
    width = .34
    ax.bar(x - width / 2, [series["unigram"][d] for d in dims], width,
           label="Unigram", color=TEAL)
    ax.bar(x + width / 2, [series["unigram_bigram"][d] for d in dims], width,
           label="Unigram + bigram", color=GOLD)
    ax.set(xlabel="Embedding dimension", ylabel="Validation accuracy (%)",
           title="IMDb feature comparison (LR 0.1, 5 epochs)")
    ax.set_xticks(x, [str(d) for d in dims])
    ax.set_ylim(0, 70)
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "imdb_feature_comparison.png", bbox_inches="tight")
    plt.close(fig)

    ag = read_json("ag_news_final_holdout.json")
    fig, ax = plt.subplots(figsize=(8.0, 2.5), dpi=190)
    labels = ["This implementation\nAG News holdout", "Paper Table 1\nAG unigram"]
    values = [100 * ag["accuracy"], 91.5]
    bars = ax.barh(labels, values, color=[TEAL, NAVY], height=.52)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("AG News: recorded result and paper reference")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(value + 1.4, bar.get_y() + bar.get_height() / 2, f"{value:.2f}%" if value < 60 else f"{value:.1f}%",
                va="center", color=NAVY, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "ag_news_paper_comparison.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12.2, 2.25), dpi=190)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 2.25)
    ax.axis("off")
    steps = ["Input\ntext", "Preprocess", "Uni/bi-gram\nfeatures", "BLAKE2b\nhashing",
             "Embedding\nlookup", "Average\nembeddings", "Linear\nclassifier", "Softmax", "Predicted\nclass"]
    xs = np.linspace(.72, 11.5, len(steps))
    for i, (xpos, label) in enumerate(zip(xs, steps)):
        ax.text(xpos, 1.12, label, ha="center", va="center", color=NAVY,
                fontsize=8.3, fontweight="bold",
                bbox={"boxstyle": "round,pad=.45", "facecolor": "#EEF3F6",
                      "edgecolor": TEAL if i in (2, 5) else "#B9C8D2", "linewidth": 1.2})
        if i < len(steps) - 1:
            ax.annotate("", (xs[i + 1] - .48, 1.12), (xpos + .48, 1.12),
                        arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": 1.4})
    fig.tight_layout(pad=.1)
    fig.savefig(FIGURES / "fasttext_architecture.png", bbox_inches="tight", transparent=False)
    plt.close(fig)


CSS = """
body { font-family: sans-serif; color: #24323e; font-size: 9.1pt; line-height: 1.26; }
h1 { color: #17324D; font-size: 25pt; line-height: 1.08; margin: 0 0 12pt 0; }
h2 { color: #17324D; font-size: 15pt; margin: 0 0 8pt 0; }
h3 { color: #168C88; font-size: 10.2pt; margin: 9pt 0 3pt 0; }
p { margin: 0 0 6pt 0; }
ul { margin: 2pt 0 6pt 14pt; padding: 0; }
li { margin: 0 0 3pt 0; }
.kicker { color: #168C88; font-size: 8pt; font-weight: bold; letter-spacing: 1.1pt; }
.author { color: #5F6B75; font-size: 12pt; margin: 0 0 18pt 0; }
.rule { border-top: 2px solid #168C88; margin: 10pt 0 13pt 0; }
.callout { background: #EEF3F6; padding: 8pt 10pt; border-left: 3px solid #168C88; margin: 5pt 0 8pt 0; }
.small { font-size: 8pt; color: #5F6B75; }
.tiny { font-size: 7.3pt; color: #5F6B75; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 7pt 0; }
th { background: #17324D; color: white; text-align: left; padding: 5pt; font-size: 8pt; }
td { border-bottom: .5pt solid #D5DEE4; padding: 5pt; font-size: 8.2pt; vertical-align: top; }
.caption { text-align: center; color: #5F6B75; font-size: 7.5pt; margin: 1pt 0 5pt 0; }
.metric { color: #168C88; font-size: 20pt; font-weight: bold; }
.ref { font-size: 7.7pt; margin-bottom: 4pt; }
"""


def image(path: str, width: str, height: str) -> str:
    return f'<img src="figures/{path}" style="width:{width}; height:{height}; object-fit:contain;">'


def pages() -> list[str]:
    base = "<div class='kicker'>INDEPENDENT RESEARCH IMPLEMENTATION</div>"
    p1 = f"""{base}<div class='rule'></div>
<h1>A PyTorch Implementation of fastText for Efficient Text Classification</h1>
<div class='author'>Darshan Mahale</div>
<h2>Introduction and problem statement</h2>
<p>Text classification assigns categories or labels to documents, reviews, and messages. It underpins sentiment analysis, news routing, spam filtering, and many support workflows. The practical challenge is to learn useful decision boundaries while keeping training and prediction affordable as datasets and label spaces grow.</p>
<p>Traditional bag-of-words linear models are fast but can miss useful feature interactions. Deep architectures can model richer context, though their sequential or multi-layer computation can increase training cost and deployment complexity. Joulin et al. (2016) study a deliberately shallow alternative: represent a document with word and word n-gram features, average their low-dimensional embeddings, then classify with a linear layer.</p>
<div class='callout'><b>Project objective.</b> Independently implement the fastText-style averaged-feature classifier in PyTorch and investigate how feature choices and optimization settings affect IMDb sentiment and AG News classification. This is an implementation study inspired by the paper, not an exact reproduction.</div>
<h3>Research reference</h3>
<p class='small'>Joulin, A., Grave, E., Bojanowski, P., and Mikolov, T. (2016). <i>Bag of Tricks for Efficient Text Classification.</i> arXiv:1607.01759. <a href='https://arxiv.org/abs/1607.01759'>Open the paper</a>.</p>"""

    p2 = f"""<h2>Paper and implemented methodology</h2>
<p>The paper's central classifier is a bag-of-features model. Unigrams and optional word n-grams are mapped into a low-dimensional space; feature embeddings are averaged to form a document vector, then a linear output layer produces class scores. Softmax yields class probabilities. For large output spaces, the paper also describes Huffman-tree hierarchical softmax, which replaces a full class decision with a sequence of binary decisions.</p>
{image('fasttext_architecture.png', '100%', '86pt')}<div class='caption'>Figure 1. Implemented text-to-class processing path.</div>
<h3>Implementation details and distinctions</h3>
<ul><li>PyTorch embedding lookup and masked mean pooling, followed by one linear classifier and cross-entropy.</li>
<li>Lowercasing, HTML cleanup, and word tokenization; contiguous unigrams and bigrams are optional bag features.</li>
<li>Stable keyed BLAKE2b feature hashing replaces the original fastText hashing. Project hash spaces are smaller than the paper's 10M/100M settings.</li>
<li>Training uses sequential minibatch SGD with linear learning-rate decay, rather than asynchronous multicore SGD.</li>
<li>A deterministic Huffman hierarchical-softmax alternative is implemented. The reported IMDb and AG News experiments use ordinary Softmax.</li></ul>
<div class='callout'><b>Scope.</b> The architecture follows the paper's shallow averaged-feature idea, while hashing, training, and benchmark setup are independent adaptations.</div>"""

    ui = read_json("corrected_initial_unigram_test.json")
    bi = read_json("corrected_initial_unigram_bigram_test.json")
    imdb = read_json("imdb_final_holdout.json")
    ag = read_json("ag_news_final_holdout.json")
    p3 = f"""<h2>Experimental setup and results</h2>
<p><b>IMDb:</b> binary sentiment classification. Initial unigram and unigram-plus-bigram references use the canonical test split and are exploratory (10 dimensions, LR 0.1, five epochs; 50K and 100K hash bins, respectively). A 39-run sweep varied embedding dimensions, learning rates, epochs, feature variants, and hash sizes on a fixed follow-up train/validation split. Validation selected 100 dimensions, LR 0.5, five epochs, and 50K unigram hash bins. The selected model was then evaluated on the 4,957-example follow-up holdout.</p>
<p><b>AG News:</b> four-class news classification. The final selection grid used a separate train/validation split; the chosen 10-dimensional unigram model used LR 0.5, five epochs, and 1M hash bins. Its final holdout contains 24,000 examples.</p>
<table><tr><th>Experiment / split</th><th>Accuracy</th><th>Macro F1</th><th>Notes</th></tr>
<tr><td>IMDb unigram / initial canonical test</td><td>{ui['accuracy']*100:.2f}%</td><td>{ui['f1_macro']*100:.2f}%</td><td>Exploratory reference</td></tr>
<tr><td>IMDb unigram + bigram / initial canonical test</td><td>{bi['accuracy']*100:.2f}%</td><td>{bi['f1_macro']*100:.2f}%</td><td>Exploratory reference</td></tr>
<tr><td>IMDb optimized / follow-up holdout</td><td>{imdb['accuracy']*100:.2f}%</td><td>{imdb['f1_macro']*100:.2f}%</td><td>Best validation: {imdb['best_validation_accuracy']*100:.2f}%</td></tr>
<tr><td>AG News / follow-up holdout</td><td>{ag['accuracy']*100:.2f}%</td><td>{ag['f1_macro']*100:.2f}%</td><td>Paper AG unigram: 91.5%</td></tr></table>
<h3>Run and split protocol</h3>
<p>Follow-up runs used CPU, seed 17, batch size 128, and ordinary Softmax. The IMDb follow-up partitions contain 17,346 train / 2,478 validation / 4,957 holdout examples; AG News uses 84,000 / 12,000 / 24,000. Each candidate was selected on validation before its follow-up holdout evaluation. The holdouts are fresh for those run series, with earlier exploratory source exposure disclosed below.</p>
<p class='small'>The initial IMDb test and follow-up holdout have different split histories and sizes, so their scores are not a controlled before/after comparison. Follow-up holdout source examples appeared in earlier exploratory project runs; this exposure is documented in the validation protocol.</p>
<div class='callout'><b>Interpretation.</b> The AG News result is substantially below the paper's Table 1 unigram benchmark. Dataset and implementation differences mean this is not an exact reproduction and the gap cannot be attributed to one factor.</div>"""

    p4 = f"""<h2>Experiment analysis and discussion</h2>
<p>Figures use values from the stored experiment CSV/JSON files. IMDb dimension plots show validation accuracy for the controlled LR 0.1, five-epoch settings; the feature comparison uses the same settings at each dimension.</p>
<table><tr><td style='width:50%; border:0; padding:2pt'>{image('imdb_accuracy_by_dimension.png','100%','132pt')}<div class='caption'>Figure 2. Unigram accuracy rises across tested dimensions: 54.68% at 10-D to 64.89% at 100-D.</div></td>
<td style='width:50%; border:0; padding:2pt'>{image('imdb_feature_comparison.png','100%','132pt')}<div class='caption'>Figure 3. Unigram vs. unigram + bigram validation accuracy at matched settings.</div></td></tr></table>
{image('ag_news_paper_comparison.png','100%','125pt')}<div class='caption'>Figure 4. AG News holdout result vs. the paper's reported unigram score; protocols differ.</div>
<ul><li>Higher embedding dimensions aligned with higher IMDb validation accuracy in the tested settings.</li>
<li>Bigrams did not consistently improve results; at matched dimension/LR/epochs, unigram validation accuracy was higher in the recorded sweep.</li>
<li>Hash-space capacity and implementation choices may affect results, but this experiment does not isolate their causal effects.</li>
<li>The AG News score remains far below the paper reference. The experiments made representation and optimization trade-offs visible without establishing a single explanation.</li></ul>"""

    p5 = """<h2>Applications, limitations, and conclusion</h2>
<h3>Potential applications</h3>
<p>A validated classifier based on this work could support automated customer-support ticket routing, news categorization and aggregation, spam/message classification, or student-feedback grouping. A future deployment could expose predictions through a FastAPI backend and present trends in a dashboard. These are proposed applications; no such product integration is claimed as completed.</p>
<h3>Limitations</h3>
<ul><li>Compact hash spaces, independent preprocessing and hashing, and sequential minibatch training differ from the original implementation.</li>
<li>Follow-up experiments use a single seed. IMDb's original canonical test set was already explored; both follow-up holdouts have disclosed historical source exposure.</li>
<li>AG News accuracy is substantially below the paper benchmark; further investigation is needed before any reproduction claim.</li>
<li>Hierarchical Softmax is implemented but was not benchmarked on the reported datasets.</li>
<li>Inference timings cover model forward passes only, excluding tokenization and feature construction.</li></ul>
<div class='callout'><b>Conclusion.</b> This project independently implements and investigates fastText's efficient averaged-feature approach. It documents a measurable IMDb validation/holdout result and a clear AG News benchmark gap, while keeping paper results distinct from project results. It is not a complete reproduction of every benchmark in the original paper.</div>
<h3>References</h3>
<p class='ref'>[1] Joulin, A., Grave, E., Bojanowski, P., and Mikolov, T. (2016). <i>Bag of Tricks for Efficient Text Classification.</i> <a href='https://arxiv.org/abs/1607.01759'>arXiv:1607.01759</a>.</p>
<p class='ref'>[2] IMDb dataset: <a href='https://huggingface.co/datasets/stanfordnlp/imdb'>stanfordnlp/imdb</a>. AG News dataset: <a href='https://huggingface.co/datasets/fancyzhx/ag_news'>fancyzhx/ag_news</a>.</p>
<p class='tiny'>Project artifacts: experiment outputs and validation protocol are stored in the repository under experiments/.</p>"""
    return [p1, p2, p3, p4, p5]


def build() -> None:
    make_figures()
    doc = fitz.open()
    width, height = fitz.paper_size("a4")
    margin_x, top, bottom = 48, 45, 40
    for number, body in enumerate(pages(), start=1):
        page = doc.new_page(width=width, height=height)
        page.draw_line((margin_x, 30), (width - margin_x, 30), color=(.09, .20, .30), width=.7)
        page.insert_text((margin_x, 22), "FASTTEXT  |  RESEARCH REPORT", fontsize=7.5,
                         fontname="helv", color=(.09, .20, .30))
        page.draw_line((margin_x, height - 28), (width - margin_x, height - 28),
                       color=(.75, .80, .83), width=.5)
        page.insert_text((width - margin_x - 40, height - 17), f"{number} / 5",
                         fontsize=7.5, fontname="helv", color=(.37, .42, .46))
        rect = fitz.Rect(margin_x, top, width - margin_x, height - bottom)
        spare, scale = page.insert_htmlbox(rect, body, css=CSS, scale_low=1.0,
                                           archive=fitz.Archive(str(REPORTS)))
        if spare < 0 or scale < .999:
            raise ValueError(f"Page {number} overflowed: spare={spare}, scale={scale}")
    doc.set_metadata({"title": "A PyTorch Implementation of fastText for Efficient Text Classification",
                      "author": "Darshan Mahale", "subject": "Research implementation report"})
    doc.save(OUTPUT, garbage=4, deflate=True)
    doc.close()
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    build()
