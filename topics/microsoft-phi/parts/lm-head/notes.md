Turns each token’s vector into a score for every word in the vocabulary; the highest score is the guess for the next token.

- **Here:** 50,257 scores · (B, 196+T, 192) → (B, 196+T, 50257)
- **Between:** RMSNorm → *LM head* → Loss
- **Code:** `logits = x @ W.T  # (B, T, d) → (B, T, vocab)`
- **Watch:** Often the embedding table reused (tied).
