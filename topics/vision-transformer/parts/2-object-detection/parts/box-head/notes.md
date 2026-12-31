Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 4 · (B, 3, 64) → (B, 3, 4)
- **Between:** Take the queries → *Box head* → Sigmoid
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
