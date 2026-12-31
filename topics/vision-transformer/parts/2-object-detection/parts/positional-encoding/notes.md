Adds where each token sits, because attention alone does not know the order.

- **Here:** sine · (B, 199, 64) → (B, 199, 64)
- **Between:** Object queries → *Positional encoding* → Transformer block
- **Code:** `x = x + pe[:T]  # pe[pos, 2i] = sin(pos / 10000^(2i/d))`
- **Watch:** Without it, “dog bites man” = “man bites dog”.
