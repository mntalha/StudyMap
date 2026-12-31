What its code does, step by step:

1. drop the prompt: keep the image tokens
2. back to a picture: (B, dim, 16, 16)

- **Here:** (B, 257, 64) → (B, 64, 16, 16)
- **Between:** Mask decoder → *Back to a grid* → Mask head
- **Code:** `grid = tokens.transpose(1, 2).reshape(x.shape[0], -1, side, side)`
