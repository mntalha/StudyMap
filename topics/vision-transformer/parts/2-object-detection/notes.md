**Object detection** (DETR-style, small random weights)

1. Patches as before, plus **3 object queries**: learned tokens, each looking for one object.
2. After the blocks, each query gives **class scores** (cat, remote, *no object*) and a **box** (center x, center y, width, height, 0…1).
3. **Matching**: try every pairing of queries with the real objects; keep the cheapest (unlikely class + far box).
4. **Loss** = class loss (unmatched → “no object”) + 5 × box distance (L1).

The targets are the two cats of the sample photo. *vision-transformer-step-by-step* does the same with 2 queries on 8×8 shapes.