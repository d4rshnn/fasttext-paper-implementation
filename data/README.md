# IMDb data

The preparation scripts use the public `stanfordnlp/imdb` dataset from the Hugging Face Hub. Downloaded source data and generated JSONL splits are deliberately excluded from Git. Run `python scripts/download_data.py` followed by `python scripts/prepare_data.py`; see the root README for options and the exact split policy. Preparation retains the canonical test partition, removes training rows with exact text matches in test, and deduplicates remaining training text before its seeded stratified validation split, preventing exact-review leakage across fit and evaluation partitions.

