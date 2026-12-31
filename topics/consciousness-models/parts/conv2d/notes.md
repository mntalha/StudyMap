Slides small learned filters over the image; each filter makes one feature map.

- **Here:** 16 filters 3×3 · (B, 3, 7, 7) → (B, 16, 7, 7)
- **Between:** What the agent sees → *Conv2d* → ReLU
- **Code:** `y = conv2d(x, W, stride, padding)  # (B, C_in, H, W) → (B, C_out, H′, W′)`
- **Watch:** Out size = (H + 2·padding − kernel) / stride + 1.
