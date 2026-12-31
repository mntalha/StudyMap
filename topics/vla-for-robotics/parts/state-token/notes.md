Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 128 · (B, 1, 2) → (B, 1, 128)
- **Between:** Robot position → *State token* → Join: image, words, state
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
