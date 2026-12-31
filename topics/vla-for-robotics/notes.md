**A vision-language-action model** (the mini VLA of *nvidia-embedded-physical-ai*, notebook 12)

1. **Camera 64×64 → CNN → 8×8 grid → 64 image tokens.**
2. **Instruction** words and the **robot position** become tokens too.
3. A **Transformer** mixes them all (no mask: everything sees everything).
4. The **action head** predicts a **chunk of 16 moves**, by **flow matching**: start from noise, and learn the direction (velocity) from noise to the expert’s moves.
5. At run time: integrate the velocity in K steps (1–16); do 4 moves, then plan again.