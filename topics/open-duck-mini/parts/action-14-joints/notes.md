Multiplies by a learned matrix and adds a bias: each output is a weighted sum of all inputs.

- **Here:** (B, 128) → (B, 14)
- **Between:** SiLU 3 → *Action (14 joints)* → Joint targets, PPO loss
- **Code:** `y = x @ W.T + b`
- **Watch:** Acts on the last axis only: (…, d_in) → (…, d_out).
