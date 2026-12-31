Cuts the image into p×p squares and turns each square into one token vector.

- **Here:** 16×16 patches · width 128 · (B, 3, 128, 128) → (B, 64, 128)
- **Between:** Game frames → *Frame tokenizer (ViT-VQGAN)* → Join: frames and actions
- **Code:** `x = conv(img, kernel=p, stride=p).flatten(2).transpose(1, 2)`
- **Watch:** Tokens = (H/p)·(W/p): 224/16 = 14 → 14×14 = 196.
