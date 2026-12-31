What its code does, step by step:

1. queries: from the tokens written so far
2. keys and values: from the image
3. where each token looks in the image
4. add what it saw (residual)

- **Here:** (B, 18, 96) + (B, 196, 96) → (B, 18, 96)
- **Between:** Decoder self-attention, Image positions → *Cross-attention to the image* → Feed-forward
- **Code:** `out = x + att @ v`
