Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 5 · (B, 1024, 128) → (B, 1024, 5)
- **Between:** Grid → tokens → *Rotated box head* → end
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
