# Research Report: A PyTorch Implementation of FastText

## Abstract

This report audits and evaluates an independent PyTorch implementation of the shallow fastText text classifier from Joulin et al. (2016). The implementation embeds hashed word features, averages them, and uses a linear softmax classifier trained with SGD. It also contains a Huffman hierarchical-softmax alternative. A 39-run IMDb validation sweep selected 100-dimensional unigram features with learning rate 0.5, five epochs, and a 50,000-bin hash space. That model reached 67.76% validation accuracy and 67.24% accuracy on a separately reserved 4,957-review holdout. A paper-related AG News experiment selected a 10-dimensional unigram model and reached 54.82% on a 24,000-example holdout. These are independent results from this implementation, not exact reproductions of the paper's benchmarks.

## 1. Introduction

The paper *Bag of Tricks for Efficient Text Classification* proposes a low-rank linear text classifier: represent a document as a normalized bag of word features, embed and average those features, then map the resulting representation to class scores. Word n-grams add local order information without introducing a deep sequence model. For large class spaces, a Huffman tree can replace a full softmax.

This repository began with a binary IMDb adaptation. The follow-up audit checked the mathematics, preprocessing, splitting, optimization, hierarchical softmax, and metrics, then added controlled validation experiments and a separate AG News benchmark experiment.

## 2. Paper methodology and fidelity

The paper's Section 3.1 Table 1 reports eight classification datasets: AG, Sogou, DBpedia, Yelp Polarity, Yelp Full, Yahoo Answers, Amazon Full, and Amazon Polarity. It uses 10 hidden units and five epochs; learning rate is selected on validation from `{0.05, 0.1, 0.25, 0.5}`. Table 1 reports AG accuracy of 91.5% with unigrams and 92.5% with bigrams. The paper's Section 2.2 specifies 10M hash bins for a bigram-only feature space and 100M otherwise.

IMDb is not among those eight Table 1 datasets, but it does appear in Table 3's comparison following Tang et al. (2015). The paper reports 45.2% for fastText in that table's IMDb column and says hyperparameters are chosen on validation. That IMDb task/protocol is not the binary 25K/25K Hugging Face `stanfordnlp/imdb` benchmark used here. The paper also discusses n-grams up to five for its Tang comparison; this repository evaluates unigrams and bigrams. The IMDb results below are independent adaptations, not reproductions of Table 3.

The AG News experiment is closer to one of the paper's Table 1 benchmark tasks, but still differs in implementation and evaluation setup. In particular, our hash spaces are much smaller than the paper's, and we use a single-process PyTorch trainer rather than its asynchronous multicore implementation. We do not claim exact benchmark reproduction.

## 3. Methodology

### 3.1 Architecture

For normalized document feature vector `x`, embedding matrix `A`, and output matrix `B`:

```text
h = A x
z = B h
P(y | x) = softmax(z)
L = -log P(y_true | x)
```

The implementation represents `A x` by looking up each feature ID and taking the mean of all non-padding feature embeddings. Repeated features remain repeated and therefore contribute their counts to the mean. A single `Linear` layer produces class logits; `torch.nn.functional.cross_entropy` applies log-softmax and negative log-likelihood. There are no hidden nonlinear, convolutional, recurrent, or attention layers.

### 3.2 Optimization

The trainer uses PyTorch SGD. Its learning rate starts at the configured value and decays linearly to zero at the final minibatch update. It evaluates validation loss, accuracy, macro precision, macro recall, and macro F1 after every epoch. The saved checkpoint contains the state from the epoch with the best validation accuracy, with the earliest epoch retained on ties.

Training duration is wall-clock time for feature construction, training, and validation, stopping before checkpoint serialization. Inference time measures padded model-forward batches; tokenization and feature construction are excluded. Timings are machine-specific.

### 3.3 Features and hashing

Text is HTML-unescaped, stripped of markup, lowercased, and tokenized into alphanumeric words with internal apostrophes. Contiguous unigrams and bigrams are additional bag features. A keyed BLAKE2b hash maps them deterministically to IDs from 1 through the configured hash size; zero is reserved for padding. Hash collisions share embedding rows.

The IMDb sweep used 25K, 50K, 100K, and (in refinement) 200K bins. AG News used 100K/200K in its first grid and 1M/2M in its fresh selection grid. These are memory-conscious adaptations, not the paper's 10M/100M settings.

### 3.4 Hierarchical softmax

`HuffmanTree` deterministically merges class frequencies and stores each class's root-to-leaf internal-node/branch sequence. Each branch uses a binary logistic probability. The loss computes logits only for target-path nodes and sums their binary cross-entropies, averaged across examples. Tests verify tree construction, path prefix-freeness, probability normalization, loss gradients, and that path loss does not call the dense all-node projection. Full class-distribution calculation still visits all internal nodes; the implementation does not include the paper's pruned top-class tree search. IMDb and AG News experiments used ordinary softmax; hierarchical softmax was not experimentally evaluated.

## 4. Audit findings and corrections

1. **Linear learning-rate endpoint:** The original scheduler began at the configured rate but left the final update at a small positive rate. It now reaches zero on the last update. Regression tests check the first, middle, and final update values.
2. **Hierarchical-softmax path cost:** The original loss formed logits for every internal tree node, defeating path-based training complexity. It now projects only the nodes on each target path. Probability normalization and gradient tests pass.
3. **Best epoch and provenance:** The trainer now retains the best-validation checkpoint and records best epoch, validation macro metrics, and training duration. Evaluation JSON includes training configuration and provenance.
4. **Dataset duplicates:** IMDb preparation removes exact training texts also present in the canonical test split and deduplicates the remaining training source before validation splitting. The prepared original split has no exact text overlap.
5. **Metrics:** Accuracy, macro precision, macro recall, macro F1, and confusion matrices were recomputed from stored confusion matrices. They match the result JSON values.

The initial reference models were rerun after the scheduler correction on the same original train/validation/test partitions. Corrected unigram test accuracy is 55.372%, versus 55.368% in the earlier output; corrected bigram test accuracy is 53.072%, versus 53.076%. Each change is 0.004 percentage points in magnitude and the ranking is unchanged. The corrected outputs replace the old outputs for reference. Original run durations were not recorded, so they remain unavailable.

## 5. Datasets and split protocol

### 5.1 IMDb

The source is [stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb), with canonical 25,000-review train and test partitions. The initial prepared split has 22,302 train, 2,479 validation, and 25,000 test reviews after excluding 123 training rows that match test text and 96 duplicate training rows. Its original test metrics were inspected in the initial experiments; that canonical test is labeled exploratory, not untouched.

For follow-up tuning, a fixed split was generated from the canonical training source with seed 202604: 17,346 train, 2,478 validation, and 4,957 final holdout reviews. Text is disjoint across these splits. The optimization runner reads only train and validation. It does not load the canonical test or final holdout. The final holdout was evaluated only after validation-based selection. Some of its source reviews appeared in earlier exploratory training runs, so it is reserved from the new run series but is not pristine across the entire project history. This historical exposure is disclosed rather than hidden.

### 5.2 AG News

The source is [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news), containing 120,000 canonical training and 7,600 canonical test examples across four balanced labels. An initial 108,000/12,000 train/validation split supported an exploratory grid. That grid's 100K-hash model was evaluated on the canonical test before additional hash-space checks, so that score is retained as exploratory only.

A second fixed split from the canonical training source (seed 202604) has 84,000 train, 12,000 validation, and 24,000 final holdout examples. The fresh selection grid reads train and validation; the selected model is evaluated once on the 24K holdout. As with IMDb, earlier exploratory models had trained on the full source training partition, so the final holdout is fresh for the new model fit but has historical project exposure.

## 6. Experimental setup

All IMDb candidates use seed 17, batch size 128, CPU, ordinary softmax, and the same fixed follow-up train/validation split. The first sweep evaluates one factor at a time around a 10-dimensional, 0.1 learning-rate, 5-epoch reference. It tests dimensions `{10, 25, 50, 100}`, learning rates `{0.01, 0.05, 0.1, 0.25, 0.5}`, epochs `{5, 10, 15}`, both feature variants, and their initial hash sizes. A targeted refinement then checks interactions around 100 dimensions for both feature variants. The combined sweep contains 39 completed rows; no candidate was discarded.

AG News first used the 10-dimensional/five-epoch paper reference with learning rates `{0.05, 0.1, 0.25, 0.5}`, both feature variants, and small hash spaces. A two-run hash refinement checked 1M unigrams and 2M unigram-plus-bigram bins. A fresh-split selection grid repeated the paper learning-rate candidates with those larger hash spaces before the reserved-holdout evaluation.

## 7. Results

### 7.1 Corrected initial IMDb references

These are the original canonical 25K test split and remain exploratory because they were used in the initial results review.

| Features | Dimensions | Learning rate | Epochs | Hash bins | Accuracy | Macro P | Macro R | Macro F1 | Train time | Inference time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unigram | 10 | 0.1 | 5 | 50K | 55.37% | 55.39% | 55.37% | 55.34% | 11.88 s | 0.468 s | 53,464/s |
| Unigram + bigram | 10 | 0.1 | 5 | 100K | 53.07% | 53.12% | 53.07% | 52.88% | 20.24 s | 0.716 s | 34,905/s |

Corrected confusion matrices, rows actual `[negative, positive]` and columns predicted `[negative, positive]`:

```text
Unigram:             [[6593, 5907], [5250, 7250]]
Unigram + bigram:    [[5827, 6673], [5059, 7441]]
```

### 7.2 IMDb validation sweep

The first sweep and refinement results are all retained in `experiments/results/optimization_runs.csv`. The strongest rows are:

| Features | Dimensions | LR | Max epochs | Hash bins | Best epoch | Validation accuracy | Macro F1 | Training time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unigram | 100 | 0.5 | 5 | 50K | 4 | 67.76% | 67.73% | 12.97 s |
| Unigram | 100 | 0.1 | 15 | 50K | 12 | 67.43% | 67.38% | 29.87 s |
| Unigram | 100 | 0.25 | 5 | 50K | 4 | 67.03% | 66.96% | 13.13 s |
| Unigram | 100 | 0.1 | 5 | 100K | 5 | 66.87% | 66.75% | 13.76 s |
| Unigram + bigram | 100 | 0.5 | 5 | 100K | 4 | 65.01% | 65.00% | 25.35 s |

At the reference learning rate/epoch setting, validation accuracy rose with embedding size from 54.68% (10 dimensions) to 64.89% (100 dimensions) for unigrams, and from 54.28% to 62.83% for unigram-plus-bigram. At 10 dimensions, increasing learning rate improved validation scores over the tested range for both variants. Increasing epochs helped the 10-dimensional runs modestly, with best epochs before the maximum in several runs. More hash bins helped 10-dimensional unigram results from 25K to 100K; the bigram 200K run did not improve. These are observed associations in one fixed-seed sweep, not causal claims.

![IMDb hyperparameter validation sweeps](../experiments/results/imdb_optimization.png)

### 7.3 Final IMDb holdout

The configuration was frozen using validation before this evaluation.

| Split | Examples | Accuracy | Macro precision | Macro recall | Macro F1 | Train time | Inference time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| New final holdout | 4,957 | 67.24% | 67.28% | 67.23% | 67.21% | 12.97 s | 0.313 s | 15,829/s |

```text
Confusion matrix, rows actual [negative, positive], columns predicted [negative, positive]:
[[1590, 878],
 [746, 1743]]
```

This holdout is not directly comparable to the exploratory canonical 25K test results because its split and sample count differ. It was not used to tune the selected configuration.

### 7.4 AG News reference experiment

On the fresh AG News validation split, the best of eight candidates was 10-dimensional unigram at learning rate 0.5, five epochs, and 1M hash bins: 53.88% validation accuracy and 53.70% macro F1. It took 19.26 seconds to train and validate. The 24K final holdout result was:

| Split | Examples | Accuracy | Macro precision | Macro recall | Macro F1 | Inference time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| New final holdout | 24,000 | 54.82% | 54.54% | 54.82% | 54.61% | 0.152 s | 157,790/s |

```text
Confusion matrix, rows/columns in labels 0, 1, 2, 3 order:
[[2983, 1029,  981, 1007],
 [ 814, 4117,  448,  621],
 [1019,  675, 3145, 1161],
 [ 906,  894, 1289, 2911]]
```

The paper reports 91.5% AG unigram and 92.5% AG bigram accuracy. Our 54.82% result is much lower and is not a reproduction. The independent preprocessing, compact hashes, training protocol, and source/split differences prevent attributing the gap to a single cause. The earlier 100K-hash AG test result (58.09%) is exploratory and is not the final result because additional validation experiments followed it.

## 8. Discussion

The IMDb sweep found the clearest validation gains from increasing embedding dimension and, for the tested unigram setting, using a larger learning rate. Unigrams outperformed unigram-plus-bigram at the best tested settings. Added bigrams did not consistently improve results as they did in the paper's benchmark summary. The small hash-space sweep suggests collisions/feature capacity may matter, but it does not isolate hashing from all other implementation differences.

The final IMDb holdout score is close to its selected validation score (67.24% versus 67.76%). The AG News score is far below the paper's Table 1 result. These findings indicate that faithful architecture alone does not guarantee paper-level benchmark results; our tokenizer, hash function/space, batch SGD schedule, dataset protocol, and run count differ. We do not claim a causal diagnosis or exact reproduction.

## 9. Limitations

- One seed and one prepared split per follow-up dataset; no variance or significance estimates.
- The initial canonical IMDb test set was already evaluated. It remains exploratory; the new final holdout was held out from the new sweep but its source reviews had appeared in earlier exploratory training.
- AG News also has historical source exposure from the first exploratory run before its secondary holdout was prepared.
- Hash spaces are much smaller than the paper's; feature collisions and representation quality can differ substantially.
- Tokenization and hashing do not exactly match the original fastText code.
- SGD is sequential mini-batch PyTorch SGD, not asynchronous multicore SGD.
- Full-distribution hierarchical-softmax probabilities are dense; paper-style pruned top-class inference is not implemented. No hierarchical-softmax benchmark was run.
- YFCC100M and the paper's large-scale tag-prediction experiment were not run.
- The reported inference times exclude tokenization/feature construction and depend on this machine.
- AG News performance is substantially below the paper result and needs further investigation before any benchmark-reproduction claim.

## 10. Conclusion

The audited implementation now has a corrected linear decay endpoint, path-sparse hierarchical-softmax training, best-validation checkpointing, full validation metrics, and reproducible experiment records. The validation sweep and final holdout evaluation are complete for IMDb and AG News, with every candidate retained. The results are scientifically distinguishable from the paper's original figures: IMDb uses a different binary dataset protocol, and AG News performance is well below the paper's Table 1 result. This repository is a reproducible independent implementation and experiment, not a complete reproduction of the original research.

## References

1. Armand Joulin, Edouard Grave, Piotr Bojanowski, and Tomas Mikolov. 2016. [Bag of Tricks for Efficient Text Classification](https://arxiv.org/abs/1607.01759).
2. [stanfordnlp/imdb dataset card](https://huggingface.co/datasets/stanfordnlp/imdb).
3. [fancyzhx/ag_news dataset card](https://huggingface.co/datasets/fancyzhx/ag_news).
4. Duyu Tang, Bing Qin, and Ting Liu. 2015. Document modeling with gated recurrent neural network for sentiment classification. EMNLP.
