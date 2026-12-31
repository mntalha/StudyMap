Your own code block.

- **Here:** (B, 256) → (B, 256)
- **Between:** Linear 256 → *SiLU 2* → Linear 128
- **Code:** `out = x * torch.sigmoid(x)`
