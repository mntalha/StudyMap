**Physical AI: the stack, top to bottom**

Sensors → perception → localization and mapping → planning and policy → middleware → control → actuation, on a Jetson.

Around it, a loop: **train** (DGX) → **simulate** and make data (Omniverse, Isaac) → **deploy** (Jetson, IGX) → back.

The report is next to this; the study plan and cheatsheet are in the files below.