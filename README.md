# Bag of Tricks for Efficient Text Classification

An independently implemented, CPU-compatible PyTorch research project based on Armand Joulin, Edouard Grave, Piotr Bojanowski, and Tomas Mikolov (2016), [*Bag of Tricks for Efficient Text Classification*](https://arxiv.org/abs/1607.01759).

This repository implements the paper's shallow averaged-feature classifier, word n-grams, deterministic feature hashing, SGD training, evaluation, and optional Huffman hierarchical softmax. It prepares IMDb and provides two experiment configurations. **Full IMDb training and benchmark experiments have not been run.** The user starts them manually after review.

## Research motivation

The paper studies a simple text classifier that can scale to large corpora and output spaces. It represents a document as a normalized bag of word and n-gram features, embeds and averages those features, and predicts labels with a linear output layer. The paper reports strong sentiment classification results with 10 hidden units and 5 epochs; adding bigrams improves several benchmarks. Its large-scale tag-prediction experiment uses hierarchical softmax to reduce the cost of large output spaces.

## Paper benchmark context

The paper's Table 1 reports eight classification datasets: AG, Sogou, DBpedia, Yelp Polarity, Yelp Full, Yahoo Answers, Amazon Full, and Amazon Polarity. It uses a 10-dimensional hidden representation and 5 epochs, with learning rate selected on validation from `{0.05, 0.1, 0.25, 0.5}`. For AG, the paper reports 91.5% test accuracy with unigrams and 92.5% with bigrams. Its hashing discussion specifies 10M bins for a bigram-only setup and 100M otherwise. Our lower hash spaces are memory-conscious adaptations.

IMDb is also present in the paper's Table 3, which compares results under Tang et al.'s Yelp/IMDb protocol; the paper reports 45.2% for fastText on its IMDb column. That is a different dataset protocol from the binary `stanfordnlp/imdb` benchmark used here. Our IMDb results are independent adaptations, not reproductions of the paper's Table 3 result. The paper also discusses using n-grams up to 5 for the Tang comparison; our runs use unigrams and bigrams only. See the [paper](https://arxiv.org/abs/1607.01759) for its full benchmark tables and methods.

## Architecture

For a document represented by normalized sparse feature vector `x`, the model computes:

```text
h = A x
z = B h
P(y | x) = softmax(z)
L = -log P(y_true | x)
```

`A` is the feature embedding table, `h` is the mean of the embeddings for a document's non-padding feature IDs, `B` is the class output matrix, and `z` contains class scores. The input can contain unigrams and word n-grams. The implementation has no convolutional, recurrent, attention, or extra nonlinear hidden layer.

```mermaid
flowchart LR
    X[Document tokens] --> F[Unigram and n-gram features]
    F --> A[Feature ID lookup in A]
    A --> H[Mean feature embedding h]
    H --> B[Linear classifier B]
    B --> Z[Class scores z]
    Z --> S[Softmax probabilities]
    S --> L[Cross-entropy / negative log-likelihood]
```

The implementation uses mini-batch SGD and linearly decays the learning rate across updates. The paper describes asynchronous multicore SGD; this project uses ordinary PyTorch SGD for a simpler reproducible CPU workflow. IMDb's primary experiment uses ordinary softmax. Hierarchical softmax is provided separately as an alternative output layer.

## N-grams and feature hashing

Tokenization lowercases text, removes HTML markup, unescapes HTML entities, and keeps alphanumeric words with internal apostrophes. Contiguous unigrams and higher word n-grams are additional bag features, not a change to the classifier architecture.

Feature hashing uses keyed BLAKE2b rather than Python's process-randomized `hash()`. The configured hash size controls the available feature bins. Collisions intentionally map multiple features to one embedding row; repeated features remain repeated in the bag and therefore affect the normalized average. ID zero is reserved for padding.

The paper gives hashing spaces of 10M bins for a bigram-only setup and 100M otherwise. This small IMDb implementation uses 50K bins for unigrams and 100K for unigram-plus-bigram features to keep CPU and memory requirements modest. This is an implementation adaptation, not a reproduction of the paper's large-scale hash space.

## Hierarchical softmax

`src/hierarchical_softmax.py` builds a deterministic Huffman tree from positive class frequencies. Each internal node makes a binary logistic decision; a class probability is the product along its root-to-leaf path. Training computes only nodes along each target path, with per-example cost proportional to `h` times that path's depth (average depth is logarithmic for balanced class frequencies). Full-distribution probability calculation visits all internal nodes; this module does not implement the paper's pruned top-class tree search. For highly skewed frequencies, Huffman path lengths vary by class. The trainer supports this output method; set `"output_method": "hierarchical_softmax"` in a config to select it. The supplied IMDb configs use ordinary softmax.

## Dataset and split policy

The scripts download `stanfordnlp/imdb` from the [Hugging Face dataset page](https://huggingface.co/datasets/stanfordnlp/imdb), retaining its canonical 25,000-example train and 25,000-example test partitions. Labels are `0` (negative) and `1` (positive), balanced in both source partitions.

The prepared validation split is a reproducible, stratified 10% subset of the training partition (`seed=17`). During preparation, training rows with exact text matches in the canonical test set are excluded, and remaining duplicate training texts are deduplicated before splitting. The downloaded source has 123 training rows whose text appears in test and 96 additional duplicate training rows. The resulting default split has 22,302 training, 2,479 validation, and 25,000 test examples, with no exact-text overlap across the three prepared splits. Raw and processed data stay local and are ignored by Git.

## Repository structure

```text
configs/                 unigram and unigram-plus-bigram configurations
data/                    download instructions and ignored local data
experiments/             explicit experiment runner and result comparison
reports/                 detailed implementation and experiment report
src/                     preprocessing, features, model, training, evaluation
scripts/                 data, training, and evaluation command-line tools
tests/                   unit, gradient, and tiny synthetic training checks
```

## Installation

Use Python 3.10 or newer. From the repository root:

```bash
python -m pip install -r requirements.txt
```

Dependencies are PyTorch, NumPy, scikit-learn, Hugging Face `datasets`, and pytest. The core model does not depend on the official fastText package.

## Download and prepare IMDb

```bash
python scripts/download_data.py
python scripts/prepare_data.py
```

The first command saves `data/raw/train.jsonl` and `data/raw/test.jsonl`. The second writes `data/processed/train.jsonl`, `validation.jsonl`, and `test.jsonl`. To change the validation split seed or fraction:

```bash
python scripts/prepare_data.py --validation-size 0.1 --seed 17
```

The optional `--limit-per-split N` creates smaller, stratified splits for a later manual run. This option is for compute planning and does not replace the full prepared data unless requested.

## Experiment configurations

`configs/unigram.json` and `configs/unigram_bigram.json` share the model dimensions, SGD settings, seed, and data split; they differ in n-gram range and hash-space size. The 10-dimensional embedding and 5 epochs follow the paper's sentiment reference. Learning rate `0.1` is one of the values the paper evaluated (`0.05`, `0.1`, `0.25`, `0.5`); it is a fixed reproducible setting here, not a validation-set hyperparameter search. Batch size 128 and the smaller hash spaces are practical PyTorch adaptations. `dataset_subset_size` may be set to an integer to stratify-cap training records; `null` uses all prepared training data.

## Follow-up optimization protocol

The first IMDb results were evaluated on the canonical 25K test split, then inspected. They are retained as exploratory baseline results and are not an untouched final holdout. A new split from the canonical training source was created with seed `202604`: 17,346 train, 2,478 validation, and 4,957 final-holdout reviews. It is text-disjoint after filtering duplicate reviews. Fresh optimization runs read train and validation only; validation accuracy selects the best epoch and configuration. The final-holdout split is evaluated only after selection. Some reviews in that new holdout were present in earlier exploratory training runs, so the final holdout is fresh for the follow-up runs but not pristine across the entire project history.

The reproducible sweep tested 39 IMDb configurations. The one-factor grid covered embedding dimensions 10, 25, 50, and 100; learning rates 0.01, 0.05, 0.1, 0.25, and 0.5; epochs 5, 10, and 15; unigram and unigram-plus-bigram features; and the configured hash-space variants. A targeted second pass checked learning-rate, epoch, and hash-size interactions at 100 dimensions. All runs used seed 17 and batch size 128. Every completed run, including weaker settings, is in [`optimization_runs.csv`](experiments/results/optimization_runs.csv).

The selected IMDb configuration is unigram, 100 dimensions, learning rate 0.5, five epochs, 50K hash bins. It was selected by validation accuracy (67.76%, macro F1 67.73%, best epoch 4). On the reserved 4,957-example final holdout it scored 67.24% accuracy, 67.28% macro precision, 67.23% macro recall, and 67.21% macro F1. The confusion matrix, timing, and run metadata are in [`imdb_final_holdout.json`](experiments/results/imdb_final_holdout.json). Training took 12.97 seconds; model-forward inference took 0.313 seconds (15,829 examples/second). The timing excludes tokenization and feature construction.

The initial reference runs were repeated after correcting the final learning-rate decay update. On the original canonical 25K test split, the corrected unigram baseline scored 55.37% accuracy and 55.34% macro F1; the corrected unigram-plus-bigram baseline scored 53.07% and 52.88%. These remain exploratory results on the previously inspected test split. The schedule correction changed accuracy by only 0.004 percentage points for each baseline (opposite directions); it did not change their ranking. Original and corrected outputs are preserved in `experiments/results/`.

![IMDb validation sweep plot](experiments/results/imdb_optimization.png)

## AG News reference experiment

AG is one of the paper's Table 1 benchmarks. The Hugging Face AG News data has 120K training and 7.6K test examples, with four balanced labels. For a separate adaptation, we created a 70/10/20 train/validation/final-holdout split from its canonical training set and selected among the paper's learning-rate candidates at 10 dimensions and 5 epochs. The validation winner used unigrams, learning rate 0.5, and 1M hash bins (53.88% validation accuracy). Its 24K final holdout result was 54.82% accuracy, 54.54% macro precision, 54.82% macro recall, and 54.61% macro F1. Training took 19.26 seconds; inference took 0.152 seconds (157,790 examples/second).

This AG News result is far below the paper's 91.5% unigram Table 1 result and is not an exact reproduction. The implementation uses much smaller hashing space, its own preprocessing and SGD schedule, and a new held-out partition. The new holdout was not included in its final training run, but its reviews had appeared in earlier exploratory AG News runs. The earlier 100K-hash AG News test score was evaluated before additional validation checks; it is retained only as exploratory and is not used as the final AG News result. Details and all candidate runs are in `experiments/results/ag_news_*.csv` and the AG News JSON result files.

## Manual training

Training is opt-in and only starts when you run a command below:

```bash
python scripts/train.py --config configs/unigram.json
python scripts/train.py --config configs/unigram_bigram.json
```

Checkpoints are written to `checkpoints/unigram.pt` and `checkpoints/unigram_bigram.pt`. Each checkpoint includes model weights, feature mapping, labels, configuration, and training/validation loss history. No checkpoint is committed to Git.

To explicitly run both experiments and test evaluations in sequence, use:

```bash
python experiments/run_experiments.py
```

This runner invokes the training scripts. It is not run during repository setup or verification.

## Manual evaluation and comparison

After training, evaluate a checkpoint on test or validation data:

```bash
python scripts/evaluate.py --checkpoint checkpoints/unigram.pt --split test
python scripts/evaluate.py --checkpoint checkpoints/unigram_bigram.pt --split test
```

Results default to `experiments/results/<checkpoint>_<split>.json`; pass `--output path.csv` to write CSV. Metrics include accuracy, macro precision, macro recall, macro F1, confusion matrix, elapsed model-forward time, and examples per second. Inference timing excludes tokenization and feature construction.

Compare saved result files with:

```bash
python experiments/compare_results.py
```

The comparison command expects both default test result JSON files and reports whichever metrics they contain. No fabricated or placeholder benchmark values are stored in the repository.

To run the full validation-only IMDb sweep and produce its plot:

```bash
python scripts/prepare_optimization_splits.py
python experiments/run_optimization.py
python experiments/plot_results.py
```

The runner does not read either test or final-holdout files. For the AG News reference experiment, download and prepare its source with:

```bash
python scripts/download_data.py --dataset ag_news
python scripts/prepare_data.py --raw-dir data/raw/ag_news --output-dir data/processed/ag_news
python experiments/run_optimization.py --grid configs/ag_news_reference_grid.json --data-dir data/processed/ag_news --checkpoint-dir checkpoints/ag_news --output experiments/results/ag_news_runs.csv
```

The follow-up AG News selection grid uses the secondary holdout protocol documented in `experiments/VALIDATION_PROTOCOL.md`.

For the complete audit, paper-method comparison, controlled sweep tables, holdout disclosures, and final confusion matrices, see [reports/research_report.md](reports/research_report.md).

## Tests

Run the lightweight test suite with:

```bash
python -m pytest
```

Tests cover text normalization, vocabulary construction, n-grams, deterministic hashing and collisions, embedding averaging, softmax normalization, loss and gradient flow, Huffman paths and probabilities, evaluation serialization, and tiny synthetic SGD updates. The synthetic update test is a correctness check, not a research result.

## Limitations and deviations

- The trainer is single-process PyTorch mini-batch SGD, not the paper's asynchronous multicore implementation.
- The chosen tokenizer and BLAKE2b hashing are deterministic, practical replacements for the paper's implementation details.
- The feature hash spaces are intentionally much smaller than the paper's large-scale settings; collision behavior may therefore differ.
- Hierarchical softmax is implemented and tested as an alternative module, but the primary IMDb trainer uses ordinary softmax.
- Only IMDb data preparation is included. The YFCC100M experiment and massive dataset are outside scope.
- IMDb and AG News experiments are complete as described above. The YFCC100M tag-prediction experiment and the paper's large-scale asynchronous multicore setup were not run.

