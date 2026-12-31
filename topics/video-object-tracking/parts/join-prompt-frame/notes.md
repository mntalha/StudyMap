Joins tensors one after the other along one axis.

- **Here:** (B, 1, 64) + (B, 256, 64) → (B, 257, 64)
- **Between:** Prompt token, Memory attention → *Join: prompt, frame* → Mask decoder
- **Code:** `y = torch.cat([a, b], dim)`
- **Watch:** The other axes must match.
