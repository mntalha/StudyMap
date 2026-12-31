Squeezes each number into 0…1, e.g. box coordinates or yes/no.

- **Here:** (B, 1) → (B, 1)
- **Between:** Confidence → *How sure* → end
- **Code:** `y = 1 / (1 + exp(−x))`
- **Watch:** Saturates: far from 0 the gradient almost vanishes.
