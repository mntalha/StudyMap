Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 1,024 · (B, 73, 128) → (B, 73, 1024)
- **Between:** Masked refinement → *Next-frame tokens* → end
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
