Slides small learned filters over the image; each filter makes one feature map.

- **Here:** 128 filters 2×2 · stride 2 · (B, 64, 64, 64) → (B, 128, 32, 32)
- **Between:** BatchNorm2d → *Downsample* → Strip block 2
- **Code:** `y = conv2d(x, W, stride, padding)  # (B, C_in, H, W) → (B, C_out, H′, W′)`
- **Watch:** Out size = (H + 2·padding − kernel) / stride + 1.
