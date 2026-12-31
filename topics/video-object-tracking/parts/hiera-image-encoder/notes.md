N identical blocks. Each: LayerNorm → multi-head attention (tokens look at each other) → add back; LayerNorm → feed-forward (each token alone) → add back.

- **Here:** ×2 layers · 4 heads · width 64 · MLP 256 · (B, 256, 64) → (B, 256, 64)
- **Between:** Patch embedding → *Hiera image encoder* → Memory attention
- **Code:** `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`
- **Watch:** Same shape in and out, so the blocks stack. Head size = width ÷ heads.
