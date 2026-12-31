Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 520 · (B, 10, 128) → (B, 10, 520)
- **Between:** Feed-forward → *Next-token scores* → Next-token loss
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
