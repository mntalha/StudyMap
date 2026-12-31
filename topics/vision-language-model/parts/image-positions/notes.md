Adds where each token sits, because attention alone does not know the order.

- **Here:** sine · (B, 16, 128) → (B, 16, 128)
- **Between:** Patch embedding → *Image positions* → Vision encoder
- **Code:** `x = x + pe[:T]  # pe[pos, 2i] = sin(pos / 10000^(2i/d))`
- **Watch:** Without it, “dog bites man” = “man bites dog”.
