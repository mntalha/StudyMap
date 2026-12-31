**Inside one block** (pre-norm, as in GPT-2)

- **Attention**: each token makes a query, a key and a value. Query · key = how much to look; the mask hides later words. 12 heads look in 12 ways.
- **Add**: the input is added back (residual), twice.
- **Feed-forward**: 768 → 3072 → 768, the same for every token.