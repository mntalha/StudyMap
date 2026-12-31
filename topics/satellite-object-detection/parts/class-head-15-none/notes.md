Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 16 · (B, 1024, 128) → (B, 1024, 16)
- **Between:** Grid → tokens → *Class head (15 + none)* → end
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
