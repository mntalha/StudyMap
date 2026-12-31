What its code does, step by step:

1. where the object is (0…1), one number per image token
2. what the object looked like: the next frame looks here

- **Here:** (B, 1, 16, 16) + (B, 256, 64) → (B, 256, 64)
- **Between:** Mask, Memory attention → *Memory encoder* → end
- **Code:** `memory = tokens * where`
