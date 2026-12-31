Normalizes each channel with the batch’s mean and spread, then a learned scale and shift.

- **Here:** (B, 64, 64, 64) → (B, 64, 64, 64)
- **Between:** Strip block → *BatchNorm2d* → Downsample
- **Code:** `y = (x − mean_c) / √(var_c + ε) · γ + β`
- **Watch:** Training uses batch statistics; inference uses running averages.
