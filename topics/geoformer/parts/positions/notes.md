Adds where each token sits, because attention alone does not know the order.

- **Here:** sine · (B, 18, 96) → (B, 18, 96)
- **Between:** Token embedding → *Positions* → Decoder self-attention
- **Code:** `x = x + pe[:T]  # pe[pos, 2i] = sin(pos / 10000^(2i/d))`
- **Watch:** Without it, “dog bites man” = “man bites dog”.
