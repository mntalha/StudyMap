N identical blocks. Each: LayerNorm → multi-head attention (tokens look at each other) → add back; LayerNorm → feed-forward (each token alone) → add back.

- **Here:** ×3 layers · 4 heads · width 128 · MLP 512 · (B, 16, 128) → (B, 16, 128)
- **Between:** Image positions → *Vision encoder* → Projector
- **Code:** `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`
- **Watch:** Same shape in and out, so the blocks stack. Head size = width ÷ heads.
