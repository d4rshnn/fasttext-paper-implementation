# Bag of Tricks for Efficient Text Classification

An educational PyTorch implementation of the shallow fastText text classifier from Joulin et al. (2016), *Bag of Tricks for Efficient Text Classification*. The project focuses on the paper's averaged bag-of-features model, word n-grams, feature hashing, and optional Huffman hierarchical softmax.

Paper: <https://arxiv.org/abs/1607.01759>

The implementation and experiment pipeline are being built in staged commits. The intended experiments use the standard IMDb train/test partitions, with validation carved only from the training partition. No model training or benchmark results are run or reported as part of repository setup.

## Model

For a document's normalized bag-of-features vector `x`, feature embedding matrix `A`, and class matrix `B`, the classifier is `h = A x`, `z = B h`, and `P(y|x) = softmax(z)`. In the concrete sparse-input implementation, `h` is the mean of the embeddings for the document's feature IDs. This is the paper's low-rank linear classifier; there are no convolutional, recurrent, or attention layers.

## Status

See the source modules, configurations, tests, and data instructions as they are added. Training commands and implementation notes will be documented here before completion. Full IMDb training and experiments are intentionally left for the user to run.

