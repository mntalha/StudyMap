Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 192 · (B, 196, 128) → (B, 196, 192)
- **Between:** SigLIP-2 vision encoder → *Projector 1* → GELU
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
