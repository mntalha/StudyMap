The picture that goes in: pixels as numbers.

- **Here:** 64×64 · 3 channels · (B, 3, 64, 64)
- **Between:** start → *Image* → Patch embedding
- **Code:** `img: (B, channels, height, width)`
- **Watch:** Models expect one size and normalized values (e.g. ImageNet mean/std).
