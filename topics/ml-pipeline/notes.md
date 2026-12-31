**The pipeline behind a model**

Big AI companies don’t just train a model: every change goes through the same automatic steps (**CI**: continuous integration), and a model reaches users only through gates (**CD**: continuous delivery). The rule: **wrong data never reaches the model, and a worse model never reaches users.**

**In StudyMap** (the same ideas, small):
- **Data check before Run** (`gates.py`): a blank, broken or huge image, empty or binary text, NaN numbers are **stopped**; noise, a very dark photo, a grey image, non-English text are **flagged**.
- **Output check after Run**: NaN or infinity in any block, an unsure answer.
- **CI on GitHub** (`.github/workflows/ci.yml`): on every push, real-like good and bad samples go through the gates (`tests/test_gates.py`), then every other test. If bad data could get through, the pipeline fails and the change can’t be merged.