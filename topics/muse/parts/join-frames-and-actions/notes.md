Joins tensors one after the other along one axis.

- **Here:** (B, 64, 128) + (B, 9, 128) → (B, 73, 128)
- **Between:** Frame tokenizer (ViT-VQGAN), Action tokens → *Join: frames and actions* → Positions
- **Code:** `y = torch.cat([a, b], dim)`
- **Watch:** The other axes must match.
