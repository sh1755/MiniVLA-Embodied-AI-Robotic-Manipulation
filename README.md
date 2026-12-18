# MiniVLA · Embodied AI for robotic manipulation

**What should a robot do next when it receives “pick up the black cube”?** MiniVLA takes a camera image, a written instruction and the current gripper state. It predicts a small movement in three dimensions and the probability that the gripper should close.

I built MiniVLA to study how much a compact policy can learn from demonstrations. The same network runs in a five-colour PyBullet scene and in a lab experiment with recorded Franka Panda data. The simulator can run a complete pick. In the lab, I have collected demonstrations, trained a black-cube policy and previewed its predictions live. **Autonomous grasping on the physical robot remains unverified.**

[Run the simulation](#run-the-simulation) · [Model and maths](#how-the-model-works) · [Lab results](#what-the-lab-run-showed) · [Reproduce the plots](#reproduce-the-plots)

## What the lab run showed

I recorded six demonstrations with a fixed Logitech RGB camera. Five involved a black cube and one involved a blue cube. For the first experiment I held back the last black-cube recording, then trained on the other four. This kept consecutive frames from the same pick on the same side of the split.

![Black-cube pilot. Validation loss rose from 1.113 to 1.179 over epochs 24 to 30. At the best checkpoint, mean absolute movement errors were 1.285 mm on X, 2.358 mm on Y and 1.499 mm on Z.](docs/black-pilot.svg)

**The lowest validation loss came at epoch 3.** By epoch 30 the training loss was down to 0.0113, while validation loss had climbed to 1.1793. That gap suggests overfitting. With just one validation trajectory, we cannot tell how much the result depends on that particular cube position or approach.

| Black-cube experiment | Recorded result |
|---|---:|
| Training set · `demo_0001` through `demo_0004` | 1,520 image–action pairs |
| Validation set · `demo_0005` | 330 pairs |
| Lowest validation loss | 0.3136 at epoch 3 |
| Mean absolute displacement error, averaged across axes | 1.71 mm per axis per step |
| Gripper label agreement at the saved checkpoint | 195 of 330 frames (59.09%) |
| Gripper label agreement at epoch 30 | 67.6% |

The checkpoint selection criterion was combined loss. A later epoch can classify more gripper labels correctly while assigning very low probabilities to the correct label on its remaining mistakes. Those mistakes carry a large penalty in the loss.

**What does 1.71 mm mean?** For each frame, I compared the predicted displacement with the measured movement to the next frame. I averaged the absolute differences separately for X, Y and Z, then averaged those three numbers. This measures one-step prediction error. The distance between the gripper and the cube at the end of a pick is a different measurement.

The blue recording contributed another 548 pairs, bringing the collection to **2,398 pairs**. It was excluded from this run. A policy trained on one target colour cannot demonstrate that it uses language to choose between colours.

<details>
<summary>Underlying measurements and scope of the graphs</summary>

The figure uses the project author's terminal logs. Only the final seven consecutive epochs were available for the loss curve. The vertical scale starts at 1.10 so the change is visible. No missing epochs were interpolated.

| Epoch | Training loss | Validation loss | Gripper agreement |
|---:|---:|---:|---:|
| 24 | 0.012531 | 1.113421 | 67.6% |
| 25 | 0.012938 | 1.139843 | 67.0% |
| 26 | 0.012786 | 1.145492 | 67.0% |
| 27 | 0.011626 | 1.164991 | 67.0% |
| 28 | 0.012012 | 1.175687 | 67.3% |
| 29 | 0.011427 | 1.177500 | 67.6% |
| 30 | 0.011311 | 1.179328 | 67.6% |

The replay used `real/policy_black.pt` on `demo_0005.npz`. Axis errors in millimetres were 1.2848117, 2.357861 and 1.4989003. The same recording was used to choose the checkpoint, so an independent test is still needed.

</details>

## Run the simulation

Start from a fresh clone with Python 3.10 and a virtual environment. The simulation uses PyBullet and runs without a physical robot, ROS installation or pretrained model.

```bash
git clone https://github.com/sh1755/MiniVLA-Embodied-AI-Robotic-Manipulation.git
cd MiniVLA-Embodied-AI-Robotic-Manipulation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python 0_check_setup.py --fake
```

Open `check_camera.jpg` and `check_camera_model_input.png`. The second image shows the crop that reaches the network. If a cube falls outside that crop, the policy cannot see it.

```bash
# Generate 120 additional demonstrations and inspect the collection
python 2_record_demos.py --fake --auto 120 --seed 0
python 5_view_data.py

# Train the model and derive the simulation workspace
python 3_train.py --epochs 30

# Evaluate on a different layout seed
python 4_run_policy.py --fake --auto 30 --seed 2027 --log run_2027.csv
python 6_plot_results.py --history policy_history.json --log run_2027.csv --out results
```

The collector prioritises the least represented colour. Starting with an empty dataset, 120 saved demonstrations give 24 per colour. Existing recordings are retained. Training writes `policy.pt` and `policy_history.json` and updates the workspace in [config.json](config.json). The evaluator appends rows to the chosen CSV, so use a fresh filename for each separate experiment.

To watch a single target in the simulator, run this on a machine with a graphical display.

```bash
python 4_run_policy.py --fake --gui --instruction "lift the orange cube"
```

Supported colours are **black, white, blue, orange and yellow**. Use one colour per instruction. The runner extracts the target for scoring. The policy receives the tokenised text, RGB image and robot state. The simulator's object coordinates are available to the scripted teacher and the scoring logic.

### How a simulated pick is scored

At every step, the policy sees a new image and state. The simulator updates the Cartesian target and uses inverse kinematics to calculate joint positions. It closes the gripper after two consecutive predictions above 0.6 and opens it after three below 0.2. This reduces rapid switching around a single threshold.

A pick succeeds when the requested cube is the only cube above 0.10 m and the end effector is above 0.20 m. The default budget is 101 steps. Report successes **and** attempts per colour, the seed and the exact instructions used. The earlier [three-colour project](https://github.com/sh1755/MiniVLA-Vision-Language-Action-Robotic-Manipulation) used a different evaluation setup.

## How the model works

```mermaid
flowchart TD
    image["Scene camera · RGB 64 × 64"] --> coords["Add horizontal and vertical coordinates"]
    coords --> conv["CNN · 3 convolution blocks"]
    words["Pick up the black cube"] --> tok["Up to 8 tokens · 32 values per word"]
    tok --> gru["GRU · 64 language features"]
    gru --> film["FiLM · scale and shift"]
    film -->|"after blocks 2 and 3"| conv
    conv --> visual["128 visual features"]
    state["X, Y, Z and finger opening"] --> enc["32 state features"]
    visual --> joint["Join 128 + 64 + 32 = 224 values"]
    gru --> joint
    enc --> joint
    joint --> head["MLP · 256 → 256 → 4"]
    head --> move["tanh · three movement components"]
    head --> grip["sigmoid · probability of closing"]
    classDef vision fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef language fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef pose fill:#fff2d6,stroke:#b7791f,color:#713f12
    classDef action fill:#d1fae5,stroke:#059669,color:#064e3b
    class image,coords,conv,visual vision
    class words,tok,gru,film language
    class state,enc pose
    class joint,head,move,grip action
```

The implementation is in [model.py](model.py). Each forward pass uses **one image**. The recurrent network reads the words of the instruction, so it does not carry a memory of previous camera frames.

### Vision · where is the cube?

[common.py](common.py) crops a square from the centre of the frame by default, resizes it and converts OpenCV's BGR channel order to RGB. The model divides pixel values by 255 and subtracts 0.5. Two additional channels give each pixel a horizontal and vertical coordinate between −1 and 1.

A **convolutional neural network (CNN)** learns local patterns such as edges and colour changes. Each block uses a 3 × 3 filter with stride 2, group normalisation and a ReLU activation. Stride 2 halves the image dimensions at each block. ReLU keeps positive values and sets negative values to zero.

| Stage | Channels × height × width |
|---|---|
| RGB plus image coordinates | 5 × 64 × 64 |
| Block 1 | 32 × 32 × 32 |
| Block 2 with FiLM | 64 × 16 × 16 |
| Block 3 with FiLM | 64 × 8 × 8 |
| Flatten and project | 4,096 values → 128 |

### Language · which cube?

The tokenizer lowercases the text, keeps alphabetic words and uses at most eight tokens. Each word becomes a learned vector of 32 numbers. The **gated recurrent unit (GRU)** combines these vectors in order. Its final hidden state has 64 values.

For example, “pick up the black cube” and “pick up the blue cube” differ by one word. The GRU can encode that difference. A useful check is to keep the scene fixed and change only the colour word after training on several colours. Long prompts can lose the target word if it falls beyond the eighth token.

### FiLM · how do words affect the image?

**Feature-wise linear modulation (FiLM)** lets the text change how strongly each visual channel responds. At each of two layers, a learned linear projection turns the language vector into 64 scales and 64 shifts.

$$
F'_{cij}=(1+\gamma_c)F_{cij}+\beta_c
$$

Here $c$ identifies a visual channel and $i,j$ identify a pixel in its feature map. The same scale and shift apply across that whole channel. If the original response is 0.8, the scale adjustment is 0.25 and the shift is −0.1, the new response is $1.25\times0.8-0.1=0.9$. When both adjustments are zero, the feature passes through unchanged.

### State and action · how far should the gripper move?

The state contains the end-effector position in metres and the normalised finger opening. The lab reader divides the measured opening by 0.08 m. A small network converts these four numbers into 32 features.

The **multilayer perceptron (MLP)** combines all 224 features, passes them through two 256-unit hidden layers and returns four numbers. During training, dropout randomly suppresses 10% of the activations after the first hidden layer.

$$
\widehat{\Delta \mathbf p}=m\,\tanh(\mathbf u),\qquad
P(\mathrm{close})=\frac{1}{1+e^{-q}}
$$

The first three outputs $\mathbf u$ describe direction and magnitude. The fourth output $q$ is a logit, a raw score converted into a probability by the sigmoid function. The scale $m$ applies separately to each axis. With the simulation scale of 15 mm, a normalised X prediction of 0.2 represents a 3 mm displacement. The prediction is relative to the current state.

## How demonstrations become training examples

```mermaid
flowchart LR
    A["Expert or guided demonstration"] --> B["Image and state at time t"]
    B --> C["Pair with the next measured movement"]
    C --> D["Save one NPZ per demonstration"]
    D --> E["Split by whole demonstration"]
    E --> F["Train on batches"]
    E --> G["Hold out validation episodes"]
    F --> H["Evaluate after each epoch"]
    G --> H
```

In the lab recorder, two consecutive positions form one movement label. From $N$ recorded states we obtain $N-1$ transitions.

$$
\Delta\mathbf p_t=\mathbf p_{t+1}-\mathbf p_t,\qquad
\mathbf a_t=[\Delta x_t,\Delta y_t,\Delta z_t,g_{t+1}]
$$

For example, if X changes from 0.300 m to 0.304 m, the X label is +0.004 m. The binary label $g$ describes the commanded gripper phase. The physical grasp confirmation is checked separately when saving.

| Array in each `demo_XXXX.npz` | Shape for M transitions | Contents |
|---|---|---|
| `images` | M × 64 × 64 × 3 | RGB pixels |
| `states` | M × 4 | XYZ and normalised finger opening |
| `actions` | M × 4 | XYZ displacement in metres and gripper label |
| `instruction`, `colour` | One each | Episode-level text and target |
| `timestamps` in real captures | M + 1 | Times of the original measurements |

### What does the loss measure?

MiniVLA uses **behaviour cloning**. At each recorded state, the network tries to predict the demonstrated next action. The movement targets are divided by the configured scale before training. For a batch of $B$ samples, the movement loss averages the squared error across all three axes.

$$
L_{\mathrm{move}}=\frac{1}{3B}\sum_{i=1}^{B}\sum_{k=1}^{3}(\hat d_{ik}-d_{ik})^2
$$

For the gripper, binary cross-entropy penalises a confident prediction of the wrong state. Here $p_i$ is the predicted closing probability and $g_i$ is the recorded label.

$$
L_{\mathrm{grip}}=-\frac{1}{B}\sum_{i=1}^{B}\left[w g_i\log p_i+(1-g_i)\log(1-p_i)\right]
$$

$$
L=L_{\mathrm{move}}+0.5L_{\mathrm{grip}}
$$

The black-cube trainer uses $w=1$. The general trainer increases the positive-class weight when close labels are scarce. The factor 0.5 sets how much the gripper loss contributes to the combined objective.

A **batch** contains up to 64 training examples. One **epoch** is a complete pass through the training split. After each batch, backpropagation calculates how each weight contributed to the error. **AdamW** uses recent gradients to update the weights and applies weight decay to discourage large weights. The learning rate starts at 0.001 and decreases on a cosine schedule over 30 epochs.

| Training choice | [General trainer](3_train.py) | [Black-cube pilot](3_train_black.py) |
|---|---|---|
| Data | All configured colours, at least two demos each | Black only, at least two demos |
| Validation | At least one recording per colour | Last black recording in filename order |
| Augmentation | Brightness, colour cast, pixel shift and XYZ noise | Brightness |
| Saved weights | Final epoch | Lowest validation loss |
| History | Includes image dependency | Loss and gripper accuracy |

**Image dependency** measures how much predicted motion changes when images are shuffled across validation examples while text and state stay fixed. A small value warrants checking whether the model uses the image. A large value alone cannot establish that it located the right object.

## Working with lab recordings

The two configurations describe different experiments. Keep the recorded configuration together with its data and checkpoint.

| Setting | [Simulation](config.json) | [Physical recordings](real/config.json) |
|---|---|---|
| Scene input | PyBullet RGB | OpenCV scene camera |
| Model image | 64 × 64 | 64 × 64 |
| Configured sample rate | 10 Hz | 12 Hz |
| Per-axis training scale | 0.015 m | 0.030 m |
| Data folder | `data/` | `real/data/` |

The physical recording scale is a data-processing setting. It does not establish a safe motion limit. The lab recorder accepts intervals between half and one-and-a-half times the configured period. At 12 Hz this is approximately 42–125 ms. A transition above the per-axis limit or outside the time window causes rejection. Raw files in `real/raw_data/` can include rejected attempts.

> [!WARNING]
> Despite the introductory comment in [7_real_capture.py](7_real_capture.py), **record mode can actuate the physical gripper** through [franka_unified_bridge.cpp](franka_unified_bridge.cpp). The bridge requires a separate libfranka build and a lab-specific connection. The preview displays predictions. A successful command response and confirmed object retention are separate signals. The recorder checks both. Grasp confirmation remains under investigation.

### Offline replay

These commands require matching local `real/data/` recordings and their capture configuration. The example assumes the original demonstration numbering. Training writes a new checkpoint and history, so preserve an existing run before repeating it.

```bash
python 3_train_black.py
python 7_real_capture.py offline --policy real/policy_black.pt --demo 5
```

The black-cube trainer selects the last black recording in sorted order. If you have added demonstrations, use the number from the newly printed validation filename. To train across all five colours once there are at least two valid recordings per colour, use `python 3_train.py --real --epochs 30`.

## Reproduce the plots

[6_plot_results.py](6_plot_results.py) reads the general trainer's JSON history, including `img_dep`, and optionally an evaluation CSV. It writes `training_curves.png` and, when a log is present, `success_rates.png`. A colour with zero attempts has no measured success rate.

The black-cube history omits `img_dep`. The following command plots the complete local training run and marks the best epoch without opening a graphical window.

```bash
python - <<'PY'
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("real")
rows = json.loads((root / "policy_black_history.json").read_text())
epochs = [r["epoch"] for r in rows]
best = min(rows, key=lambda r: r["val"])
fig, (loss, grip) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for key, label, colour in [("train", "Training", "#08776e"), ("val", "Validation", "#ad4b22")]:
    loss.semilogy(epochs, [r[key] for r in rows], label=label, color=colour)
loss.set(title="Combined loss", ylabel="Loss (log scale)")
loss.legend()
grip.plot(epochs, [100*r["grip_acc"] for r in rows], color="#245a91")
grip.set(title="Validation gripper agreement", ylabel="Agreement (%)", ylim=(0, 101))
for ax in (loss, grip):
    ax.axvline(best["epoch"], color="#606e80", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.2)
fig.savefig(root / "black_training_results.png", dpi=220)
print("Best epoch", best["epoch"])
PY
```

## What to test next

- **Does vision help?** Compare the model with a predictor that always outputs zero movement. Long stationary periods can make this baseline surprisingly competitive.
- **Does the colour word matter?** Train a second simulation model with `python 3_train.py --no-language --out no_language.pt`. Evaluate both policies on the same seeds, layouts and instructions, using separate CSV logs.
- **When does the gripper close?** Count premature and missed closures separately. Compare frame accuracy with the majority-label baseline and measure the timing error at each open-to-close transition.
- **Does the policy generalise?** Set aside new recordings from a different session before choosing hyperparameters. Report variation across complete demonstrations and distinguish replay metrics from closed-loop picks.

## Code guide

| Task | Source |
|---|---|
| Check camera input and preprocessing | [0_check_setup.py](0_check_setup.py) · [common.py](common.py) |
| Inspect the simulated scene, teacher and inverse kinematics | [fake_sim.py](fake_sim.py) · [fake_hw.py](fake_hw.py) |
| Collect and inspect simulated demonstrations | [2_record_demos.py](2_record_demos.py) · [5_view_data.py](5_view_data.py) |
| Inspect the model and train | [model.py](model.py) · [3_train.py](3_train.py) · [3_train_black.py](3_train_black.py) |
| Evaluate and plot | [4_run_policy.py](4_run_policy.py) · [6_plot_results.py](6_plot_results.py) |
| Inspect physical capture and feedback | [7_real_capture.py](7_real_capture.py) · [franka_unified_bridge.cpp](franka_unified_bridge.cpp) |

**Author** · [Dr. Sajjad Hussain](https://github.com/sh1755)
