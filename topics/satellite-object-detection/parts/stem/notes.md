Slides small learned filters over the image; each filter makes one feature map.

- **Here:** 64 filters 4×4 · stride 4 · (B, 3, 256, 256) → (B, 64, 64, 64)
- **Between:** Satellite image → *Stem* → Strip block
- **Code:** `y = conv2d(x, W, stride, padding)  # (B, C_in, H, W) → (B, C_out, H′, W′)`
- **Watch:** Out size = (H + 2·padding − kernel) / stride + 1.
