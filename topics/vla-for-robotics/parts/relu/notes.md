Keeps positives, sets negatives to 0.

- **Here:** (B, 64, 32, 32) → (B, 64, 32, 32)
- **Between:** Conv2d → *ReLU* → Conv2d 2
- **Code:** `y = x.clamp(min=0)`
- **Watch:** Gradient is 0 for negatives: a unit can “die”.
