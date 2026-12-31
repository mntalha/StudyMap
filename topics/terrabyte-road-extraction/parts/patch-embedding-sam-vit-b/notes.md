Cuts the image into p×p squares and turns each square into one token vector.

- **Here:** 16×16 patches · width 64 · (B, 3, 256, 256) → (B, 256, 64)
- **Between:** Satellite image → *Patch embedding (SAM ViT-B)* → Image encoder
- **Code:** `x = conv(img, kernel=p, stride=p).flatten(2).transpose(1, 2)`
- **Watch:** Tokens = (H/p)·(W/p): 224/16 = 14 → 14×14 = 196.
