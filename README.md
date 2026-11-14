# GPT from scratch

A GPT-2-style language model built step by step in PyTorch, as a learning project. The core pieces (tokenizer, embeddings, positional encoding, causal self-attention) are written by hand to understand how they work. PyTorch handles tensors, autograd and the standard layers.


## Data

**Training data:** [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), Common Crawl snapshot `CC-MAIN-2013-20`: 14 parquet files, 32.6 GB, 11,002,672 documents of educational web text.

**Tokenizer training text:** [BookCorpusOpen](https://huggingface.co/datasets/lucadiliello/bookcorpusopen), 3.94 GB, used only for the hand-written BPE exercise.

### Tokenized shards

The FineWeb-Edu text is tokenized with tiktoken's `gpt2` encoding (50,257 tokens) and saved to `tokens/` as numpy arrays:

- 115 shards, `tokenized_1.npy` to `tokenized_115.npy`, about 100M tokens each
- `uint16` dtype (2 bytes per token; the largest ID is 50256), about 23 GB in total
- each document starts with the `<|endoftext|>` token (ID 50256)
- `tokenized_1.npy` is held out for validation

`get_batch` memory-maps a shard and samples random 1,024-token windows. `x` is each window and `y` is the same window shifted by one token, converted to `int64` for PyTorch.

## Model

Current configuration:

| | |
|---|---|
| Vocabulary | 50,257 (GPT-2 BPE) |
| Embedding size (`d_model`) | 512 |
| Context length | 1,024 tokens |
| Position information | sinusoidal encoding (fixed, not learned) |

## Setup

Python 3.11 with:

```
pip install torch numpy tiktoken datasets huggingface_hub
```
