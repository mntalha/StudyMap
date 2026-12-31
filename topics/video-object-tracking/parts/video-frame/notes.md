The picture that goes in: pixels as numbers.

- **Here:** 256×256 · 3 channels · (B, 3, 256, 256)
- **Between:** start → *Video frame* → Patch embedding
- **Code:** `img: (B, channels, height, width)`
- **Watch:** Models expect one size and normalized values (e.g. ImageNet mean/std).
