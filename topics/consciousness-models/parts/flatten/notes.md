Lays everything out as one long row per sample.

- **Here:** (B, 32, 7, 7) → (B, 1568)
- **Between:** Conv2d 2 → *Flatten* → Carrier (a GRU in the paper)
- **Code:** `y = x.flatten(1)`
- **Watch:** The next Linear must match this length.
