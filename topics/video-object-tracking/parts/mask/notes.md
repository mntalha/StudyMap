Squeezes each number into 0…1, e.g. box coordinates or yes/no.

- **Here:** (B, 1, 16, 16) → (B, 1, 16, 16)
- **Between:** Mask head → *Mask* → Memory encoder
- **Code:** `y = 1 / (1 + exp(−x))`
- **Watch:** Saturates: far from 0 the gradient almost vanishes.
