A lookup table: row *i* is the learned vector for token *i*.

- **Here:** 230 tokens × 96 · (B, 18) → (B, 18, 96)
- **Between:** Outlines → tokens → *Token embedding* → Positions
- **Code:** `x = table[ids]  # (B, T) → (B, T, d)`
- **Watch:** Its table is often shared with the LM head (tied weights).
