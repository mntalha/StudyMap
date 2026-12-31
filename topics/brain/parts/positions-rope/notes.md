RoPE: tells attention where each token sits by rotating Q and K by an angle that grows with the position, so Q·K depends on how far apart two tokens are.

- **Here:** sine · (B, T, 384) → (B, T, 384)
- **Between:** Token embedding → *Positions (RoPE)* → Decoder blocks
- **Code:** `q, k = rotate(q, pos · θ), rotate(k, pos · θ)`
- **Watch:** This block adds a sine encoding to show the idea; the real model rotates inside attention.
