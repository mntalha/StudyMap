Joins tensors one after the other along one axis.

- **Here:** (B, 196, 192) + (B, T, 192) → (B, 196+T, 192)
- **Between:** Projector 2, Token embedding → *Join: image, then text* → Positions
- **Code:** `y = torch.cat([a, b], dim)`
- **Watch:** The other axes must match.
