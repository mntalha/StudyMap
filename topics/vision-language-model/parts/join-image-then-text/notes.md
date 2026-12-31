Joins tensors one after the other along one axis.

- **Here:** (B, 16, 192) + (B, T, 192) → (B, 16+T, 192)
- **Between:** Projector, Token embedding → *Join: image, then text* → Positions
- **Code:** `y = torch.cat([a, b], dim)`
- **Watch:** The other axes must match.
