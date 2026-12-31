What its code does, step by step:

1. a long thin filter: 1×19 across…; …and 19×1 down, one per channel
2. together they see long objects: ships, bridges, runways
3. reweight the features, add the input (residual)

- **Here:** (B, 128, 32, 32) → (B, 128, 32, 32)
- **Between:** Downsample → *Strip block 2* → Grid → tokens
- **Code:** `out = x + x * torch.sigmoid(h)`
