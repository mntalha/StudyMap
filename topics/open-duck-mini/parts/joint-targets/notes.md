What its code does, step by step:

1. one number in −1…1 for each of the 14 joints
2. the standing pose (radians; zeros here)
3. move at most 0.25 rad from it, at 50 Hz

- **Here:** (B, 14) → (B, 14)
- **Between:** Action (14 joints) → *Joint targets* → end
- **Code:** `target = home + 0.25 * action`
