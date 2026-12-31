Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** → 64 · (B, 1568) → (B, 64)
- **Between:** Flatten → *Carrier (a GRU in the paper)* → Global workspace, Join
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
