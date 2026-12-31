N identical blocks. Each: LayerNorm → multi-head attention (tokens look at each other) → add back; LayerNorm → feed-forward (each token alone) → add back.

- **Here:** 1 layer · 4 heads · width 128 · MLP 512 · (B, 73, 128) → (B, 73, 128)
- **Between:** World model backbone → *Masked refinement* → Next-frame tokens
- **Code:** `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`
- **Watch:** Same shape in and out, so the blocks stack. Head size = width ÷ heads.
