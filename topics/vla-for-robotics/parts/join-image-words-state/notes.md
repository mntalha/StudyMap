Joins tensors one after the other along one axis.

- **Here:** (B, 64, 128) + (B, T, 128) + (B, 1, 128) → (B, 64+T+1, 128)
- **Between:** Grid → tokens, Token embedding, State token → *Join: image, words, state* → Positions
- **Code:** `y = torch.cat([a, b], dim)`
- **Watch:** The other axes must match.
