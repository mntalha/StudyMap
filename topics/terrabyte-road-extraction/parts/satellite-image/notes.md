The picture that goes in: pixels as numbers.

- **Here:** 256×256 · 3 channels · (B, 3, 256, 256)
- **Between:** start → *Satellite image* → Patch embedding (SAM ViT-B)
- **Code:** `img: (B, channels, height, width)`
- **Watch:** Models expect one size and normalized values (e.g. ImageNet mean/std).
