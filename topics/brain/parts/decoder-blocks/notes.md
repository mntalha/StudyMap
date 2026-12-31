N identical blocks. Each: LayerNorm → multi-head attention (tokens look at each other) → add back; LayerNorm → feed-forward (each token alone) → add back.

- **Here:** ×4 layers · 6 heads · width 384 · MLP 384 · masked · (B, T, 384) → (B, T, 384)
- **Between:** Positions (RoPE) → *Decoder blocks* → Neuronal diversity FFN
- **Code:** `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`
- **Watch:** Same shape in and out, so the blocks stack. Head size = width ÷ heads.
