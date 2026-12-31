A lookup table: row *i* is the learned vector for token *i*.

- **Here:** 50,257 tokens × 128 · (B, T) → (B, T, 128)
- **Between:** Tokenizer → *Token embedding* → Join: image, words, state
- **Code:** `x = table[ids]  # (B, T) → (B, T, d)`
- **Watch:** Its table is often shared with the LM head (tied weights).
