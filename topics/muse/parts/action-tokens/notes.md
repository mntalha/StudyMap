Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 128 · (B, 9, 16) → (B, 9, 128)
- **Between:** Controller actions → *Action tokens* → Join: frames and actions
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
