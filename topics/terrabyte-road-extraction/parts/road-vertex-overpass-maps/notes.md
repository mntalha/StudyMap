Slides small learned filters over the image; each filter makes one feature map.

- **Here:** 3 filters 1×1 · (B, 64, 16, 16) → (B, 3, 16, 16)
- **Between:** Back to a grid → *Road · vertex · overpass maps* → Probabilities
- **Code:** `y = conv2d(x, W, stride, padding)  # (B, C_in, H, W) → (B, C_out, H′, W′)`
- **Watch:** Out size = (H + 2·padding − kernel) / stride + 1.
