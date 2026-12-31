Adds where each token sits, because attention alone does not know the order.

- **Here:** sine · (B, T, 256) → (B, T, 256)
- **Between:** Token embedding → *Positions* → Attention blocks
- **Code:** `x = x + pe[:T]  # pe[pos, 2i] = sin(pos / 10000^(2i/d))`
- **Watch:** Without it, “dog bites man” = “man bites dog”.
