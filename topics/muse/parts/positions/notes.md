Adds where each token sits, because attention alone does not know the order.

- **Here:** sine · (B, 73, 128) → (B, 73, 128)
- **Between:** Join: frames and actions → *Positions* → World model backbone
- **Code:** `x = x + pe[:T]  # pe[pos, 2i] = sin(pos / 10000^(2i/d))`
- **Watch:** Without it, “dog bites man” = “man bites dog”.
