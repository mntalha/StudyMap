Rescales each token’s vector to mean 0, spread 1, then a learned scale and shift.

- **Here:** (B, 101) → (B, 101)
- **Between:** Observations → *Normalize* → Linear 512
- **Code:** `y = (x − x.mean(−1)) / √(x.var(−1) + ε) · γ + β`
- **Watch:** Per token (over the features), not over the batch like BatchNorm.
