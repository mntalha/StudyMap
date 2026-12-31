N identical blocks. Each: LayerNorm → multi-head attention (tokens look at each other) → add back; LayerNorm → feed-forward (each token alone) → add back.

- **Here:** ×12 layers · 12 heads · width 768 · MLP 3,072 · (B, 197, 768) → (B, 197, 768)
- **Between:** Positional encoding → *Transformer block* → LayerNorm
- **Code:** `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`
- **Watch:** Same shape in and out, so the blocks stack. Head size = width ÷ heads.
