# Bag of Tricks for Efficient Text Classification

An independently implemented, CPU-compatible PyTorch research project based on Armand Joulin, Edouard Grave, Piotr Bojanowski, and Tomas Mikolov (2016), [*Bag of Tricks for Efficient Text Classification*](https://arxiv.org/abs/1607.01759).

This repository implements the paper's shallow averaged-feature classifier, word n-grams, deterministic feature hashing, SGD training, evaluation, and optional Huffman hierarchical softmax. It prepares IMDb and provides two experiment configurations. **Full IMDb training and benchmark experiments have not been run.** The user starts them manually after review.

## Research motivation

The paper studies a simple text classifier that can scale to large corpora and output spaces. It represents a document as a normalized bag of word and n-gram features, embeds and averages those features, and predicts labels with a linear output layer. The paper reports strong sentiment classification results with 10 hidden units and 5 epochs; adding bigrams improves several benchmarks. Its large-scale tag-prediction experiment uses hierarchical softmax to reduce the cost of large output spaces.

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
- Full IMDb training and benchmark experiments have not been run. No accuracy or runtime claims are made for this implementation.

