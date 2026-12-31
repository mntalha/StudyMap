**MARS: A Foundational Map Auto-Regressor** (ICLR 2026). A map is a foreign language: roads and buildings become **sentences of tokens**, and a transformer writes them, one token at a time.

- **Map → sequence**: each object is a class token, then its vertices as **coordinate tokens** (x1, y1, x2, y2, …), then an end token. Roads (polylines) and buildings (polygons) in one model.
- **You can click** where to start: the click is the first coordinate; MARS continues the road.
- **Encoder–decoder**: a vision backbone reads the image; a GPT-style decoder writes tokens and looks at the image through **cross-attention**.
- **MAP-3M**: ~3 million images of 512×512 at 0.6 m (294,069 km²), 10× bigger than earlier map datasets.
- No post-processing: the output *is* the vector map. TOPO F1: SpaceNet **82.05**, CityScale **82.88**.

Sources: [paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/e8f21ef140bb5eb715881a27c348c378-Paper-Conference.pdf) · [ICLR poster](https://iclr.cc/virtual/2026/poster/10009581)