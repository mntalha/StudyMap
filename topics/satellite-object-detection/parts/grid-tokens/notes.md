Turns a feature map into a sequence: each position becomes one token.

- **Here:** (B, 128, 32, 32) → (B, 1024, 128)
- **Between:** Strip block 2 → *Grid → tokens* → Class head (15 + none), Rotated box head
- **Code:** `y = x.flatten(2).transpose(1, 2)  # (B, C, H, W) → (B, H·W, C)`
