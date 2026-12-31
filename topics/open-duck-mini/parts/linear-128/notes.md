Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** (B, 256) → (B, 128)
- **Between:** SiLU 2 → *Linear 128* → SiLU 3
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
