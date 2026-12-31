Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** (B, 101) → (B, 512)
- **Between:** Normalize → *Linear 512* → SiLU
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
