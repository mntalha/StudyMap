What its code does, step by step:

1. a long thin filter: 1×19 across…; …and 19×1 down, one per channel
2. together they see long objects: ships, bridges, runways
3. reweight the features, add the input (residual)

- **Here:** (B, 64, 64, 64) → (B, 64, 64, 64)
- **Between:** Stem → *Strip block* → BatchNorm2d
- **Code:** `out = x + x * torch.sigmoid(h)`
