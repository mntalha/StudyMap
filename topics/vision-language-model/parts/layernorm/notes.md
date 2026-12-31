Rescales each token’s vector to mean 0, spread 1, then a learned scale and shift.

- **Here:** (B, 16+T, 192) → (B, 16+T, 192)
- **Between:** Language model → *LayerNorm* → LM head
- **Code:** `y = (x − x.mean(−1)) / √(x.var(−1) + ε) · γ + β`
- **Watch:** Per token (over the features), not over the batch like BatchNorm.
