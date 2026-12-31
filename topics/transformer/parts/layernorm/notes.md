Rescales each token’s vector to mean 0, spread 1, then a learned scale and shift.

- **Here:** (B, T, 768) → (B, T, 768)
- **Between:** Transformer block → *LayerNorm* → LM head
- **Code:** `y = (x − x.mean(−1)) / √(x.var(−1) + ε) · γ + β`
- **Watch:** Per token (over the features), not over the batch like BatchNorm.
