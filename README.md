<div align="center">

<img src="assets/logo.png" alt="WB-RSI logo" width="96">

# WB-RSI

**Recursive Self-Improvement for Humanoid Whole-Body Manipulation<br>through World-Model Planning and Active Perception**

[![arXiv](https://img.shields.io/badge/arXiv-2611.41697-b31b1b)](https://arxiv.org/abs/2611.41697) [![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b)](https://ytydt-reuz.github.io/WB-RSI-Website/assets/documents/WB-RSI-paper.pdf) [![Project WebPage](https://img.shields.io/badge/Project-webpage-00a3a6)](https://ytydt-reuz.github.io/WB-RSI-Website/) [![Videos](https://img.shields.io/badge/Robot-videos-blue)](https://ytydt-reuz.github.io/WB-RSI-Website/#real-robots) [![Hardware](https://img.shields.io/badge/Hardware-Unitree%20G1-6f42c1)](#-tasks) [![Built on RAX](https://img.shields.io/badge/Built%20on-RAX-ff6f00?logo=github)](https://github.com/robot-agent-exploration/rax) [![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

</div>

> [WB-RSI: Recursive Self-Improvement for Humanoid Whole-Body Manipulation through World-Model Planning and Active Perception](https://arxiv.org/abs/2611.41697) \
> Yutian Zhang<sup>1\*</sup>, Siyuan Ma<sup>2\*</sup>, [Runhan Huang](https://hrh6666.github.io)<sup>2\*</sup>, [Hanyu Zhu](https://scholar.google.com/citations?user=y5Ip_vQAAAAJ)<sup>1</sup>, [Yudong Gao](https://scholar.google.com/citations?user=Zl_y8koAAAAJ)<sup>3</sup>, [Boshi Zhang](https://scholar.google.com/citations?user=3lSDeIAAAAAJ)<sup>2</sup>, Fenghua Zhang<sup>4</sup>, [Yuhang Ming](https://yuhangming.github.io/)<sup>5</sup>, [Haozhen Chi](https://scholar.google.com/citations?user=hXH2eGoAAAAJ)<sup>1</sup>, [Dibo Hou](https://person.zju.edu.cn/en/houdb)<sup>1</sup>, Xiaojin Huang<sup>2</sup>, [Qiaojun Yu](https://scholar.google.com/citations?user=hOxT8QUAAAAJ)<sup>6</sup> \
> <sup>1</sup>Zhejiang University &nbsp; <sup>2</sup>Tsinghua University &nbsp; <sup>3</sup>HKUST &nbsp; <sup>4</sup>University of Southern California &nbsp; <sup>5</sup>Shanghai Jiao Tong University &nbsp; <sup>6</sup>Shanghai AI Laboratory \
> <sup>\*</sup>Equal contribution

<p align="center">
  <img src="assets/framework.png" alt="WB-RSI framework: shared trajectory priors, event-triggered execution with an agentic orchestrator, active perception and the SONIC whole-body controller, and experience consolidation into reusable skills and failure memory" width="100%">
</p>

## 🦾 Real-robot demos

All clips are from a physical Unitree G1. Click a clip for more videos on the [project page](https://ytydt-reuz.github.io/WB-RSI-Website/#real-robots).

<table>
<tr>
<td align="center" width="33%">
<a href="https://ytydt-reuz.github.io/WB-RSI-Website/#real-robots"><img src="assets/real/box-transfer.gif" alt="Physical Unitree G1 crouches, lifts a box from the floor, carries it and places it on a table" width="100%"></a>
</td>
<td align="center" width="33%">
<a href="https://ytydt-reuz.github.io/WB-RSI-Website/#real-robots"><img src="assets/real/bottle-knockdown.gif" alt="Physical Unitree G1 leans back to find a bottle above its camera view, then knocks it off the stacked boxes" width="100%"></a>
</td>
<td align="center" width="33%">
<a href="https://ytydt-reuz.github.io/WB-RSI-Website/#real-robots"><img src="assets/real/tape-pushing.gif" alt="Physical Unitree G1 pushes a roll of tape into a marked target square on a table" width="100%"></a>
</td>
</tr>
<tr>
<td align="center"><b>Floor-to-table box transfer</b><br><sub>16/20 on hardware · <a href="G1-box-transfer/">code</a></sub></td>
<td align="center"><b>Elevated-bottle knockdown</b><br><sub>18/20 on hardware · <a href="G1-bottle-knockdown/">code</a></sub></td>
<td align="center"><b>Goal-directed tape pushing</b><br><sub>19/20 on hardware · <a href="G1-real-tape-pushing/">code</a></sub></td>
</tr>
</table>

## 📰 News

- **[2026-12-13]** 🦾 **G1 tape pushing released:** a hardware interface with synchronized camera
  and joint feedback, 50 Hz SONIC reference packets and optional World Model Planning.
  See [`G1-real-tape-pushing`](G1-real-tape-pushing/).
- **[2026-12-13]** 🖥️ **G1 box transfer and bottle knockdown released** in MuJoCo, with the
  scene, controller, verified skills, frozen policies and evaluation records.
  See [`G1-box-transfer`](G1-box-transfer/) and [`G1-bottle-knockdown`](G1-bottle-knockdown/).

---

**WB-RSI** is an agentic, self-evolving framework for humanoid loco-manipulation. An agentic
orchestrator drives a Unitree G1 through a shared whole-body command interface, gathers the
evidence it needs through active perception, scores candidate motions with a world model, and
after every deployment consolidates what happened into memory and reusable skills.

- 🔁 **Recursive self-improvement without retraining.** Verified successes, recoveries and failure
  guards accumulate across deployment rounds. The agent backbone, world model and SONIC
  whole-body controller stay frozen.
- 🔮 **World-model planning.** An action-conditioned world model forecasts visual outcomes to pick
  effective motions locally and offload routine foundation-model queries.
- 👀 **Active perception.** Torso and waist motions bring initially unseen targets into view and
  verify the task geometry before contact.
- 🤖 **One whole-body interface.** Skill reuse, predictive planning, active observation and failure
  recovery all act through the same SONIC command stream.

## 🧬 Built on RAX

WB-RSI is built on [**RAX**](https://github.com/robot-agent-exploration/rax)
(**R**obot **A**gent e**X**ploration), an open-source framework for robot agents that scales
online exploration into memory and verified skills. The WB-RSI MuJoCo tasks (box transfer, bottle
knockdown and large-object pushing) run on RAX, and WB-RSI extends its explore-then-consolidate
loop to humanoid whole-body manipulation with world-model planning and active perception.

- 🌐 **RAX code:** [robot-agent-exploration/rax](https://github.com/robot-agent-exploration/rax),
  with simulation (RoboDojo, BEHAVIOR-1K, HumanoidArena, DexJoCo, LIBERO) and real-robot
  (Franka, RB-Y1) branches.
- 🤖 **Humanoid branch:** [`humanoid-arena`](https://github.com/robot-agent-exploration/rax/tree/humanoid-arena/container)
  runs a Unitree G1 with Dex3 hands under the SONIC whole-body controller.
- 📄 **Paper:** [Scaling Online Exploration for Robot Agents](https://arxiv.org/abs/2610.22496).

If WB-RSI is useful to you, please also ⭐ [RAX](https://github.com/robot-agent-exploration/rax).

## 🧠 How WB-RSI works

1. **Shared trajectory priors.** Shared trajectories initialize a reference memory `R` and fit a
   world model `F_θ` offline. At run time, references are retrieved and adapted to the scene.
2. **Event-triggered execution.** Given the goal, RGB-D and robot state, the agentic orchestrator
   decides when to reuse a skill, plan with the world model, observe with active perception or
   recover. Actions go to the SONIC whole-body controller, and RGB-D feedback closes the loop.
3. **Experience consolidation.** Between deployments, verified successes and verified recoveries
   form `D_skill = D_succ ∪ D_corr` and become reusable skills (program + neural executor).
   Failures become failure memory with their context and evidence. The next deployment starts
   from the updated references, skills and failure memory.

[Method in the paper →](https://arxiv.org/html/2611.41697v1#S3)

## 📊 Results

- 🦾 **Real robot.** **90%** mean success over 100 trials across five whole-body tasks on a physical
  Unitree G1, best or tied-best on every task, ahead of nine VLA, WAM and agentic baselines
  (strongest agentic baseline 81%, strongest WAM 74%, strongest VLA 71%).
- 📈 **Self-improvement.** Ten rounds of evolution reach **100%** held-out success in simulation
  with 0.10 agent calls per task, **85.7%** fewer agent queries than frozen memory.
- 🔮 **World-model planning** cuts LLM token use by **54.4%** while raising full-task completion.
- 👀 **Active perception** verifies 14–15/20 out-of-view targets across four foundation models,
  against 0/20 without viewpoint control.

| Real-robot task | WB-RSI | Best baseline |
| --- | :---: | :---: |
| T1 · Large-object pushing | **18/20** | 17/20 |
| T2 · Goal-directed tape pushing | **19/20** | **19/20** |
| T3 · Elevated-bottle knockdown | **18/20** | 16/20 |
| T4 · Bimanual tabletop pick-and-place | **19/20** | **19/20** |
| T5 · Floor-to-table box transfer | **16/20** | 14/20 |

[Experiments in the paper →](https://arxiv.org/html/2611.41697v1#S4)

## 🧩 Tasks

> [!NOTE]
> Each task folder is self-contained, with its own requirements, setup guide and license notes.

| Task | Setting | What is included |
| --- | --- | --- |
| [`G1-box-transfer`](G1-box-transfer/) | 🖥️ MuJoCo · G1 with Dex3 hands | Floor-to-table transfer, Flash → Pro orchestration, active perception, a verified skill and optional [World Model Planning](G1-box-transfer/#world-model-planning). |
| [`G1-bottle-knockdown`](G1-bottle-knockdown/) | 🖥️ MuJoCo · full-body G1 with SONIC | Low- and [high-support active perception](G1-bottle-knockdown/#high-support-and-active-perception) settings (10/10 each), DeepSeek policy updates, frozen policies, evaluation videos and a [World Model Planning replay](G1-bottle-knockdown/#world-model-planning). |
| [`G1-real-tape-pushing`](G1-real-tape-pushing/) | 🦾 G1 hardware · NVIDIA SONIC | Synchronized camera and joint feedback, 50 Hz whole-body reference packets, goal verification, [World Model Planning](G1-real-tape-pushing/#world-model-planning) and optional skill ordering. |

## 🚀 Getting started

```bash
git clone https://github.com/Ytydt-Reuz/WB-RSI.git
cd WB-RSI
```

| I want to... | Start here |
| --- | --- |
| Run box transfer in MuJoCo | [`G1-box-transfer`](G1-box-transfer/README.md) |
| Replay the frozen bottle-knockdown policies offline | [`G1-bottle-knockdown`](G1-bottle-knockdown/README.md#reproduce-the-frozen-policies) |
| Let DeepSeek update a policy across rounds | [`G1-bottle-knockdown`](G1-bottle-knockdown/README.md#update-the-low-support-policy-with-deepseek) |
| Connect a physical G1 and run tape pushing | [`G1-real-tape-pushing`](G1-real-tape-pushing/README.md#connect-the-robot) |
| Plug in my own world model | [`G1-real-tape-pushing`](G1-real-tape-pushing/README.md#world-model-planning) |

## 🙏 Acknowledgements

WB-RSI is built on [RAX](https://github.com/robot-agent-exploration/rax). It also builds on
[MuJoCo](https://mujoco.org), the Unitree G1 model from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1),
NVIDIA [GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC) and the
[HumanoidArena](https://github.com/William-wAng618/HumanoidArena) SONIC action provider.

## 📄 License

WB-RSI's original source code is licensed under the [Apache License 2.0](LICENSE). Robot assets
and model weights retain their upstream terms. See the
[third-party notices](G1-box-transfer/THIRD_PARTY_NOTICES.md).

## 📝 Citation

If you find WB-RSI useful, please cite:

```bibtex
@article{zhang2026wb,
  title={WB-RSI: Recursive Self-Improvement for Humanoid Whole-Body Manipulation through World-Model Planning and Active Perception},
  author={Zhang, Yutian and Ma, Siyuan and Huang, Runhan and Zhu, Hanyu and Gao, Yudong and Zhang, Boshi and Zhang, Fenghua and Ming, Yuhang and Chi, Haozhen and Hou, Dibo and others},
  journal={arXiv preprint arXiv:2611.41697},
  year={2026}
}
```
