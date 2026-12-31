Adds where each token sits, because attention alone does not know the order.

- **Here:** sine · (B, 197, 768) → (B, 197, 768)
- **Between:** CLS token → *Positional encoding* → Transformer block
- **Code:** `x = x + pe[:T]  # pe[pos, 2i] = sin(pos / 10000^(2i/d))`
- **Watch:** Without it, “dog bites man” = “man bites dog”.
