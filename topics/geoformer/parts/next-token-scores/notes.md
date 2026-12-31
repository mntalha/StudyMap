Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 230 · (B, 18, 96) → (B, 18, 230)
- **Between:** Feed-forward → *Next-token scores* → Next-token loss
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
