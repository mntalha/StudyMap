Slides small learned filters over the image; each filter makes one feature map.

- **Here:** 32 filters 3×3 · (B, 16, 7, 7) → (B, 32, 7, 7)
- **Between:** ReLU → *Conv2d 2* → Flatten
- **Code:** `y = conv2d(x, W, stride, padding)  # (B, C_in, H, W) → (B, C_out, H′, W′)`
- **Watch:** Out size = (H + 2·padding − kernel) / stride + 1.
