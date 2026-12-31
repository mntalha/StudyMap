Adds where each token sits, because attention alone does not know the order.

- **Here:** sine · (B, 64+T+1, 128) → (B, 64+T+1, 128)
- **Between:** Join: image, words, state → *Positions* → Policy transformer
- **Code:** `x = x + pe[:T]  # pe[pos, 2i] = sin(pos / 10000^(2i/d))`
- **Watch:** Without it, “dog bites man” = “man bites dog”.
