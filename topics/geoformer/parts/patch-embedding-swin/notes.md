Cuts the image into p×p squares and turns each square into one token vector.

- **Here:** 16×16 patches · width 96 · (B, 3, 224, 224) → (B, 196, 96)
- **Between:** Satellite image → *Patch embedding (Swin)* → SwinV2 encoder
- **Code:** `x = conv(img, kernel=p, stride=p).flatten(2).transpose(1, 2)`
- **Watch:** Tokens = (H/p)·(W/p): 224/16 = 14 → 14×14 = 196.
