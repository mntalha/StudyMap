Your own code block.

- **Here:** (B, 512) → (B, 512)
- **Between:** Linear 512 → *SiLU* → Linear 256
- **Code:** `out = x * torch.sigmoid(x)`
