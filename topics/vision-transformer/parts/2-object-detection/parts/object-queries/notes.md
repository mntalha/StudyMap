Adds learned query tokens; each one learns to look for one object.

- **Here:** 3 queries · (B, 196, 64) → (B, 199, 64)
- **Between:** Patch embedding → *Object queries* → Positional encoding
- **Code:** `x = torch.cat([x, queries.expand(B, -1, -1)], dim=1)`
- **Watch:** More queries than objects: extra ones learn to say “no object”.
