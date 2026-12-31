**Muse** (Microsoft Research, *Nature* 2025): a model that *imagines* a game. Give it the last frames and the player’s controller actions; it draws what comes next. The newest version is **WHAMM** (WHAM-RT, 2025), playable in real time.

- **Frames → tokens**: a ViT-VQGAN turns each 640×360 frame into **576 tokens** from a codebook.
- **Context**: 9 frames and their actions (about **0.9 seconds**).
- **Backbone** (~500M) predicts the next frame’s tokens; a **refinement** transformer (~250M) fixes them over a few masked passes; a decoder draws the frame. More than **10 frames a second**.
- The first Muse (WHAM-1.6B) learned from **7 years of Bleeding Edge** gameplay, one token at a time.

Sources: [Nature paper](https://www.nature.com/articles/s41586-025-08600-3) · [WHAMM](https://www.microsoft.com/en-us/research/articles/whamm-real-time-world-modelling-of-interactive-environments/)