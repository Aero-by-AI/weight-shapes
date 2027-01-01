<p align="center"><img src="docs/banner.svg" alt="weight-shapes: see the shape of the weights of a language model" width="100%"></p>

<p align="center">
<img alt="two models included" src="https://img.shields.io/badge/models%20included-2-ffa64d">
<img alt="platform: Linux and Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-3a7bd5">
<img alt="format: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="no GPU needed" src="https://img.shields.io/badge/GPU-not%20needed-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**weight-shapes** turns every 2D weight tensor of a GGUF model into a cloud of points you can rotate in 3D. Everything is read straight from the file on disk: no GPU, the model is never loaded, and the file is never written.

<p align="center"><img src="docs/window.png" alt="The weight-shapes page: a tensor as a cloud of points, facts about it on the right and the same tensor in other layers below" width="100%"></p>
<p align="center"><sub>Centre: one tensor, with its rows in green and blue and its columns in red and yellow. Right: how much of the tensor the drawing really shows. Below: the same tensor in every layer.</sub></p>

[What you see](#what-you-see) · [Quick start](#quick-start) · [Add your own model](#add-your-own-model) · [How it works](#how-it-works) · [Limits](#limits) · [Credits](#credits)

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. Here, for example, a *shape* is a weight tensor drawn as a 3D point cloud. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## Why

A weight tensor is a table with millions of numbers, and nobody can read that. As a shape, you can see at a glance which layers look alike, which ones stand out and where rows and columns pull together.

- **Nothing to download first:** the drawings of two models are already in the repository.
- **Any GGUF model:** add yours from the page or from the command line.
- **Honest pictures:** every drawing says how much of the tensor it holds. If it holds 5%, it says 5%.

<p align="center"><img src="docs/spin.gif" alt="One tensor turning in 3D, with its rows and columns in the same space" width="80%"></p>
<p align="center"><sub>One tensor of layer 28 of Qwen3.8 Flash-Next (<code>hc_ffn_up</code>): 10,240 rows and 320 columns in the same space.</sub></p>

## What you see

| View | What it shows |
|---|---|
| **Model weights** | One tensor type at a time, in every layer. A point is one row, one column, or both together. |
| **Model map** | The whole model in one drawing. Each tensor is a point, and tensors with a similar character sit close together. |
| **Concepts** | Words as the model holds them at the moment it is about to say them. |

Drag to rotate, mouse wheel to zoom, Shift + drag to pan, double click to reset. Click any colour dot to change it, and save the set as a preset.

### Rows and columns together

In this view the product of a row point and a column point is the weight where that row and that column meet, in the part the three directions show. A row and a column on the same side push together; on opposite sides they push against each other.

### Model map

The line joins the same tensor type from layer to layer. Click a point to open that tensor.

<p align="center"><img src="docs/map.png" alt="The whole model as one drawing: one point per tensor, coloured by type" width="100%"></p>

### Concepts

Measured on Qwen3.8 Flash-Next with Portuguese words: days of the week, months, numbers from 1 to 10 and colours. Measuring needs the model running, so this project only draws what was measured.

<p align="center"><img src="docs/concepts.png" alt="The days of the week as the model sees them, joined in order" width="80%"></p>

### Models included

| Model | Tensors drawn | Notes |
|---|---|---|
| Qwen3.8 Flash-Next UD-Q4_K_XL, abliterated by Huihui.ai | 642 of 1,224 | rows and columns for all; joined view for 639; tensor and layer names; 4 word groups |
| Qwen3.8 27B Uncensored Cyber Q8_0 | 496 of 851 | rows and columns for all; joined view for 90 (the rest needs the GGUF) |

## Quick start

You need Python 3. Tested on Linux and Windows 11 with Python 3.14; not tested on macOS.

```
git clone https://github.com/Aero-by-AI/weight-shapes
cd weight-shapes
pip install -r requirements.txt
python server.py
```

Open http://127.0.0.1:8765. For another port or address: `python server.py --port 9000 --host 0.0.0.0`.

## Add your own model

Click **Add model** at the top right, pick a GGUF file from the folders of your computer (or paste its path) and confirm. If the model is split into several files, pick any one of them and the others are found by name. A file that is incomplete, or that has nothing to draw, is refused with the reason.

The page draws each tensor as you look at it and keeps the result for next time. For the map of the whole model, open **Model map** and click **Compute the map**.

For safety, the button only works on the computer where the server is running, opened as `127.0.0.1` or `localhost`. From another machine, use the command line.

<details>
<summary><b>From the command line</b></summary>

```
python compute.py add "My model" /path/to/model.gguf
python compute.py run my-model
```

`add` registers the file and prints the profile id. It needs every file of a split GGUF listed. `run` computes every drawable tensor: it uses a third of the processor (at low priority where the system allows it) and can be stopped and started again, skipping what is done.

Time in our runs: from under a second to about 10 seconds per tensor, depending on its size.
</details>

<details>
<summary><b>Computing the views that are not shipped for the two included models</b></summary>

Download the same GGUF and register it under the same id:

```
python compute.py add "Qwen3.8 27B Uncensored Cyber Q8_0" /path/to/Qwen3.8-27B-Uncensored-Cyber-Q8_0.gguf --id qwen3.8-27b-uncensored-cyber-q8_0
```
</details>

## How it works

<p align="center"><img src="docs/how-it-works.svg" alt="Diagram: GGUF file, rows and columns, three directions, browser" width="100%"></p>

For a tensor `W` with `M` rows and `n` columns (`n` the smaller side):

1. **Rows or columns.** The cloud is centred, then projected on its 3 strongest directions (PCA, computed from the `n x n` Gram matrix, so the cost depends on the small side). The three axes keep the same scale, so the shape is not stretched. A point very far out is held at the border.
2. **Joined.** No centring: `W = U S Vt`, row `i` goes to `U[i] * sqrt(S)` and column `j` to `V[j] * sqrt(S)`, both cut at 3 directions. That is why the product of a row point and a column point gives back the weight.
3. **Map.** Each tensor gets a signature: how fast the energy accumulates over the directions (rows and columns) plus a few numbers about the spread of its values. The signatures of all tensors go through one more PCA to 3D.

<details>
<summary><b>What each file does</b></summary>

```
server.py        the page and the JSON routes
shapes.py        the math and the storage
gguf_reader.py   reads tensors from a GGUF as numbers
compute.py       add a model from the command line, compute all its tensors
shapes.html      the page (plain JavaScript, 2D canvas, no dependencies)
data/<model>/index.json     tensor list: name, dimensions, type
data/<model>/pack-*.zip     precomputed drawings (.npz: points as int16, spectrum as float32)
data/<model>/names.json     optional friendly names
data/<model>/concepts/      optional measured word groups
```

Identifiers in the code are in Portuguese; comments, messages and the page are in English.
</details>

## Limits

- **Three directions are not the whole tensor.** The numbers next to each drawing say how much of the variation it holds, and how many directions it takes to hold half of it. A tensor whose 3 directions hold 5% is a blob, whatever it looks like.
- **What can be drawn:** tensors with two dimensions, at least 16 on each side, in F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 and Q2_K to Q6_K.
- **The friendly names are a reading aid, not ground truth.** For Flash-Next, the model wrote them itself: each tensor type (in 1, 4 and 12 layers) and then each of the 48 layers was zeroed in memory, the model answered a fixed set of questions, and it was then asked to name the part from what changed. Where it says "not tested", no ablation was run.
- **Neither included model is the original.** The Flash-Next file was abliterated (altered to refuse less) by Huihui.ai, and the 27B is an uncensored version. Their shapes and names can differ from those of the models Qwen released.
- **The 27B names were not tested at all.** They are inherited from the same tensor type in Flash-Next, or given from the facts alone, and are marked that way.

## Credits

### Made by Josué Iñaki Pico (Aero-by-AI)

**weight-shapes** is created and maintained by [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI). These parts are our own work:

| Tool | What it does |
| --- | --- |
| Shape viewer | Draws every 2D tensor of a model in 3D, layer by layer, and says how much of the tensor the drawing holds. |
| Model map | Gives each tensor a signature and puts the whole model in one drawing. |
| Concepts view | Draws groups of words as the model holds them, joined in order. |
| Tensor and layer names | The test that zeroed each tensor type and each layer of Flash-Next in memory, and had the model name it from what changed. |
| `compute.py` and **Add model** | Add any GGUF, compute its drawings, and continue where it stopped. |
| `gguf_reader.py` | Reads one tensor at a time from disk, without loading the model. |
| Ready-made drawings | The 1,138 tensors of the two models included here. |

### The idea behind these tools

Editing the weights of a model in real time, directly in GPU memory while it runs, is the idea by Josué Iñaki Pico (Aero-by-AI) that started all of this. It became [live-weights](https://github.com/Aero-by-AI/live-weights). Other ideas of ours in that project, with the name each one has there:

- **Partial load:** send layers from VRAM to RAM and back while the model stays loaded, or start the engine from a skeleton, a copy of the model that is almost empty, and pull in only the weights you want.
- **Agent sandbox:** a closed place where the model studies and edits its own weights.
- **Validation:** plain code, not an AI, decides whether an edit made the model better.
- **Pulse:** fix a wrong answer with the smallest change it can find, starting where touching the model helps most.
- **Steering directions:** find the direction of a behavior and turn it on or off.
- **Targeted answer edit:** change one answer and measure how far the change spreads.
- **Persistent edits:** put the chosen edits back when the model reloads.
- **Expert pruning:** cut pieces of the model for as long as harder and harder sums stay exact.
- **Tensor names:** the model names its own parts, from what breaks when each one is zeroed.
- **State map:** every test adds to a map of the model, like charting a brain.
- **Activation trace:** follow each word through the layers and see which parts of the model a question used.
- **Debugger:** stop a running model at a layer, look at its state, change it and let it go on.

In progress, not published yet:

- **A language for weights:** a programming language that compiles straight into weight edits, applied while the model is loaded.
- **Layer rotation:** turn a whole layer to shorten the way to the answer. An experiment: so far it has not improved the model.
- **Live region search:** run [Heretic](https://github.com/p-e-w/heretic) (by p-e-w, AGPL-3.0) on a model that is already loaded, to find regions such as emotions. Running it live is our idea; Heretic is not ours.

### From others

The code is our own; no third-party file was copied.

| Here | From | License |
| --- | --- | --- |
| Rows and columns together | the biplot, [Gabriel, 1971](https://doi.org/10.1093/biomet/58.3.453) | paper |
| Decoding the quantized weights | the [`gguf` package](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) of llama.cpp | MIT |
| Drawings of Flash-Next | [Qwen3.8 Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by Qwen, in the [GGUF by Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), altered by [Huihui.ai](https://huggingface.co/huihui-ai) (abliterated) | qwen-community-1.0 |
| Drawings of the 27B | [Qwen3.8 27B Uncensored Cyber](https://huggingface.co/philbert440/Qwen3.8-27B-Uncensored-Cyber) by philbert440, built on [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B) by Qwen | Apache-2.0 |

## Other tools by Josué Iñaki Pico (Aero-by-AI)

- [live-weights](https://github.com/Aero-by-AI/live-weights): edit the weights of a model while it is running.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): read everything a GGUF file says about a model, and compare two files.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): breakpoints for a language model that is already running.
- [partial-load](https://github.com/Aero-by-AI/partial-load): decide how much of a model is really loaded, while it runs.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): test your tests by damaging the model on purpose.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): what changed between two GGUF files, tensor by tensor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): learn how a model works inside, with interactive 3D pages.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): which experts of one layer match the experts of another, from the model file alone.
- [trail-map](https://github.com/Aero-by-AI/trail-map): how long each SSM head of a model tends to remember, from the model file alone.
- [part-cards](https://github.com/Aero-by-AI/part-cards): what each type of tensor reads, writes and computes, with the line of engine code that shows it.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): read and edit the weights of a language model while it runs.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): let the model work on its own weights inside a closed box, and undo everything at the end.

## Updates

- **1 Jan 2027:** Model map corrected: the curve that places each tensor was one direction ahead. Tensors move on the map, and the other views do not change.
- **27 Dec 2026:** License changed to MIT.
- **24 Dec 2026:** Models can be added on the page.
- **23 Dec 2026:** First public version.

## Community

Questions, results and ideas are welcome on the [Live weights Discord](https://discord.gg/Xqzf6Md7jb).

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

[MIT](LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI).
