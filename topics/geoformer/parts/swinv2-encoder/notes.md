N identical blocks. Each: LayerNorm → multi-head attention (tokens look at each other) → add back; LayerNorm → feed-forward (each token alone) → add back.

- **Here:** ×2 layers · 4 heads · width 96 · MLP 384 · (B, 196, 96) → (B, 196, 96)
- **Between:** Patch embedding (Swin) → *SwinV2 encoder* → Image positions
- **Code:** `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`
- **Watch:** Same shape in and out, so the blocks stack. Head size = width ÷ heads.
