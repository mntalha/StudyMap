Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 64 · (B, 1, 2) → (B, 1, 64)
- **Between:** Prompt: a click → *Prompt token* → Join: prompt, frame
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
