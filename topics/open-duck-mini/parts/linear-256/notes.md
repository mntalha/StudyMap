Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** (B, 512) → (B, 256)
- **Between:** SiLU → *Linear 256* → SiLU 2
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
