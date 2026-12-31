Adds where each token sits, because attention alone does not know the order.

- **Here:** sine · (B, 196+T, 192) → (B, 196+T, 192)
- **Between:** Join: image, then text → *Positions* → Phi-4 language model
- **Code:** `x = x + pe[:T]  # pe[pos, 2i] = sin(pos / 10000^(2i/d))`
- **Watch:** Without it, “dog bites man” = “man bites dog”.
