Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 1 · (B, 64) → (B, 1)
- **Between:** Self-model → *Confidence* → How sure
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
