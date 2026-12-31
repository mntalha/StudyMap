Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 64 · (B, 80) → (B, 64)
- **Between:** Join → *Self-model* → Confidence
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
