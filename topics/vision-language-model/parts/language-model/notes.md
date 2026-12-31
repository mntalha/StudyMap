N identical blocks. Each: LayerNorm → multi-head attention (tokens look at each other) → add back; LayerNorm → feed-forward (each token alone) → add back.

- **Here:** ×4 layers · 6 heads · width 192 · MLP 768 · masked · (B, 16+T, 192) → (B, 16+T, 192)
- **Between:** Positions → *Language model* → LayerNorm
- **Code:** `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`
- **Watch:** Same shape in and out, so the blocks stack. Head size = width ÷ heads.
