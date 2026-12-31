Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** (B, 80) → (B, 7)
- **Between:** Join → *Action (7 moves)* → end
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
