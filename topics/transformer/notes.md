**From a sentence to the next word** (GPT-2, trained)

1. **Text → Tokenizer**: the sentence becomes pieces, each with an id.
2. **Embedding**: each id picks its vector (768 numbers).
3. **Positions**: added, so the order is known.
4. **Transformer block ×12**: attention looks at *earlier* tokens; the feed-forward works on each token alone; skips keep the input.
5. **LM head**: a score for every word → the next word.
6. **Loss**: −log(chance of the right next word) at every position. **Backward** sends its gradient back through every block.

**From my earlier notes**

- **Training**: the loss takes the LM head's **logits**; softmax happens inside cross-entropy. The targets are the input shifted left by one:
$$\mathcal{L} = -\frac1T\sum_t \log p(x_{t+1}\mid x_{\le t})$$
- **Inference**: softmax on the last position's logits, then sample the next token.
- **Weight tying**: GPT-2 reuses the token embedding ($50257\times768$) as the LM head's weights, which saves about 38M parameters.
