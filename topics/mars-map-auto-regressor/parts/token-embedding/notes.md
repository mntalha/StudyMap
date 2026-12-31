A lookup table: row *i* is the learned vector for token *i*.

- **Here:** 520 tokens × 128 · (B, 10) → (B, 10, 128)
- **Between:** Map → tokens → *Token embedding* → Positions
- **Code:** `x = table[ids]  # (B, T) → (B, T, d)`
- **Watch:** Its table is often shared with the LM head (tied weights).
