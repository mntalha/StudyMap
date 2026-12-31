Adds where each token sits, because attention alone does not know the order.

- **Here:** sine · (B, 196, 96) → (B, 196, 96)
- **Between:** SwinV2 encoder → *Image positions* → Cross-attention to the image
- **Code:** `x = x + pe[:T]  # pe[pos, 2i] = sin(pos / 10000^(2i/d))`
- **Watch:** Without it, “dog bites man” = “man bites dog”.
