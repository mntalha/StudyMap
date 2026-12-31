**TerraByte’s TerraPoly**: from a satellite image to a **road graph** (vertices and the road segments between them), ready for routing. With one view it is level with the best published results on SpaceNet and CityScale; with several views it leads all four tests (table next to this).

**How it could work** (TerraByte doesn’t publish the model; this is the best published design, **LineGraph2Road**, on the board):
1. A SAM ViT-B encoder → three maps: **road**, **vertex** (ends and crossings), **overpass**.
2. Non-maximum suppression → candidate vertices.
3. Link candidates closer than 64 px; each link becomes a node of a **line graph**.
4. 3 graph Transformer blocks (width 128, 4 heads) decide which links are real roads (Linear → Sigmoid).
5. The overpass map stops a bridge from becoming a crossing.

**My guess for TerraPoly**: a single-pass model like this, trained on much more varied imagery (it shines on *unseen cities*), plus **test-time views** (rotated and mirrored copies merged), maybe with MARS-style writing of polylines.

Sources: [TerraByte report](https://terrabyte.ai/blog/road-extraction-benchmarks-terrabyte-vs-published-methods) · [LineGraph2Road](https://arxiv.org/abs/2602.23290) · [SAM-Road++](https://arxiv.org/abs/2411.16733)