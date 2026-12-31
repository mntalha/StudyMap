Adds one learned token in front; after the encoder it holds the whole image’s summary.

- **Here:** (B, 196, 768) → (B, 197, 768)
- **Between:** Patch embedding → *CLS token* → Positional encoding
- **Code:** `x = torch.cat([cls.expand(B, 1, d), x], dim=1)`
- **Watch:** T grows by 1.
