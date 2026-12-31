Slides small learned filters over the image; each filter makes one feature map.

- **Here:** 128 filters 4×4 · stride 4 · (B, 64, 32, 32) → (B, 128, 8, 8)
- **Between:** ReLU → *Conv2d 2* → Grid → tokens
- **Code:** `y = conv2d(x, W, stride, padding)  # (B, C_in, H, W) → (B, C_out, H′, W′)`
- **Watch:** Out size = (H + 2·padding − kernel) / stride + 1.
