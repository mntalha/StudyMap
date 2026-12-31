The picture that goes in: pixels as numbers.

- **Here:** 128×128 · 3 channels · (B, 3, 128, 128)
- **Between:** start → *Game frames* → Frame tokenizer (ViT-VQGAN)
- **Code:** `img: (B, channels, height, width)`
- **Watch:** Models expect one size and normalized values (e.g. ImageNet mean/std).
