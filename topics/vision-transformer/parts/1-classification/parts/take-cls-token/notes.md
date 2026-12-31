Keeps only the first token (the CLS token).

- **Here:** (B, 197, 768) → (B, 768)
- **Between:** LayerNorm → *Take CLS token* → Classifier head
- **Code:** `y = x[:, 0]`
