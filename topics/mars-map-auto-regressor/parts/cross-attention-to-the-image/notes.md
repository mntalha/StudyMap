What its code does, step by step:

1. queries: from the tokens written so far
2. keys and values: from the image
3. where each token looks in the image
4. add what it saw (residual)

- **Here:** (B, 10, 128) + (B, 196, 128) → (B, 10, 128)
- **Between:** Decoder self-attention, Vision backbone → *Cross-attention to the image* → Feed-forward
- **Code:** `out = x + att @ v`
