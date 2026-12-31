Turns a feature map into a sequence: each position becomes one token.

- **Here:** (B, 128, 8, 8) → (B, 64, 128)
- **Between:** Conv2d 2 → *Grid → tokens* → Join: image, words, state
- **Code:** `y = x.flatten(2).transpose(1, 2)  # (B, C, H, W) → (B, H·W, C)`
