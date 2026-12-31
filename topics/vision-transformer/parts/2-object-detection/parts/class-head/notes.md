Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 3 · (B, 3, 64) → (B, 3, 3)
- **Between:** Take the queries → *Class head* → Detection loss
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
