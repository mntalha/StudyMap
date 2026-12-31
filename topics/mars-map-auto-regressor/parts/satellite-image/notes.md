The picture that goes in: pixels as numbers.

- **Here:** 224×224 · 3 channels · (B, 3, 224, 224)
- **Between:** start → *Satellite image* → Patch embedding
- **Code:** `img: (B, channels, height, width)`
- **Watch:** Models expect one size and normalized values (e.g. ImageNet mean/std).
