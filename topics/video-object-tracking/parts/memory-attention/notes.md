What its code does, step by step:

1. queries: from the tokens written so far
2. keys and values: from the image
3. where each token looks in the image
4. add what it saw (residual)

- **Here:** (B, 256, 64) + (B, 256, 64) → (B, 256, 64)
- **Between:** Hiera image encoder, Memory bank (earlier frames) → *Memory attention* → Join: prompt, frame, Memory encoder
- **Code:** `out = x + att @ v`
