N identical blocks. Each: LayerNorm → multi-head attention (tokens look at each other) → add back; LayerNorm → feed-forward (each token alone) → add back.

- **Here:** ×2 layers · 4 heads · width 128 · MLP 512 · (B, 64+T+1, 128) → (B, 64+T+1, 128)
- **Between:** Positions → *Policy transformer* → Summary
- **Code:** `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`
- **Watch:** Same shape in and out, so the blocks stack. Head size = width ÷ heads.
