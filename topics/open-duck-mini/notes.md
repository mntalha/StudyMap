**Open Duck Mini v2**: a small open-source droid (like Disney’s BDX) that learned to walk in a simulator, then walks for real.

- **Observations (101 numbers)**: gyro 3, accelerometer 3, commands 7, joint positions 14, velocities 14, the last 3 actions 42, motor targets 14, foot contacts 2, gait phase 2.
- **Policy**: an MLP 101 → 512 → 256 → 128 → 14 with Swish (SiLU); **tanh** keeps each joint within 0.25 rad of its home pose. Runs at **50 Hz** (physics at 500 Hz).
- **Training**: MuJoCo MJX + Brax **PPO**, 8,192 robots at once, 150M steps. Rewards: follow the speed command, imitate a reference gait, stay up; costs: torque, jerky actions.
- **Domain randomization** (friction, mass, motor gains, sensor noise, delays) so it survives the real world. Robot: 14 Feetech STS3215 servos.

Sources: [Open Duck Playground](https://github.com/apirrone/Open_Duck_Playground) · [a reproduction](https://github.com/SeanEZhou/openduck) · [Disney BDX paper](https://arxiv.org/abs/2501.05204) · [NVIDIA Newton](https://developer.nvidia.com/blog/announcing-newton-an-open-source-physics-engine-for-robotics-simulation/)