N identical blocks. Each: LayerNorm → multi-head attention (tokens look at each other) → add back; LayerNorm → feed-forward (each token alone) → add back.

- **Here:** ×2 layers · 8 heads · width 256 · MLP 1,024 · masked · (B, T, 256) → (B, T, 256)
- **Between:** Positions → *Attention blocks* → MoE feed-forward
- **Code:** `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`
- **Watch:** Same shape in and out, so the blocks stack. Head size = width ÷ heads.
