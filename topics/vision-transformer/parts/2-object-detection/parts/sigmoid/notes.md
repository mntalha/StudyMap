Squeezes each number into 0…1, e.g. box coordinates or yes/no.

- **Here:** (B, 3, 4) → (B, 3, 4)
- **Between:** Box head → *Sigmoid* → Detection loss
- **Code:** `y = 1 / (1 + exp(−x))`
- **Watch:** Saturates: far from 0 the gradient almost vanishes.
