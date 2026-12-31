Adds where each token sits, because attention alone does not know the order.

- **Here:** sine · (B, 10, 128) → (B, 10, 128)
- **Between:** Token embedding → *Positions* → Decoder self-attention
- **Code:** `x = x + pe[:T]  # pe[pos, 2i] = sin(pos / 10000^(2i/d))`
- **Watch:** Without it, “dog bites man” = “man bites dog”.
