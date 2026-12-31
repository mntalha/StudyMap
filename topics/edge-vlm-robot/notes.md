**A small VLM for a fetch robot, on a Jetson**

- The VLM looks at the camera and the request, and answers with a **skill**: `navigate <room>`, `pick <color> <object>`, `return`, `handover`.
- Guardrails check the skill; low-level controllers move the robot.
- VLM at 1–5 Hz, skills at 20–1000 Hz.

The model itself: topic **Vision-Language Model**.