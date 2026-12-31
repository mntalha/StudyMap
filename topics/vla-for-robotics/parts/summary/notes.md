Averages all tokens into one vector.

- **Here:** (B, 64+T+1, 128) → (B, 128)
- **Between:** Policy transformer → *Summary* → Flow-matching loss
- **Code:** `y = x.mean(dim=1)`
