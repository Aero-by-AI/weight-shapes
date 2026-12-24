# weight-shapes

See the shape of the weights of a language model.

Every 2D weight tensor of a GGUF model becomes a cloud of points you can rotate in 3D: each row (or each column) of the tensor is one point, and the cloud is shown along the three directions in which it varies the most. Everything is read straight from the GGUF file on disk. No GPU, the model is never loaded, the file is never written.

The repository ships the drawings of two models already computed, so you can look at them without downloading any model:

| Model | Tensors drawn | Notes |
| --- | --- | --- |
| Qwen3.8 Flash-Next UD-Q4_K_XL | 642 of 1,224 | rows and columns for all; joined view for 639; tensor and layer names; 4 word groups |
| Qwen3.8 27B Uncensored Cyber Q8_0 | 496 of 851 | rows and columns for all; joined view for 90 (the rest needs the GGUF) |

![One tensor, one point per row](docs/rows.png)

## Run it

Python 3 with numpy and the `gguf` package. Tested on Linux and Windows 11 with Python 3.14; not tested on macOS.

```
pip install -r requirements.txt
python server.py
```

Open http://127.0.0.1:8765. Other port or address: `python server.py --port 9000 --host 0.0.0.0`.

## What you see

**Model weights.** Pick a tensor type with the arrows; the strip at the bottom has that tensor in every layer, the big view is the one you clicked. Drag to rotate, mouse wheel to zoom, Shift + drag to pan, double click to reset. "Each point is" chooses what a point is:

- one row of the tensor,
- one column of the tensor,
- rows and columns together, in the same space. In this view the product of a row point and a column point is the weight where that row and that column meet (in the part the three directions show), so a row and a column on the same side push together and on opposite sides push against each other.

![Rows and columns of one tensor together](docs/joined.png)

The colours are yours: click any colour dot to change it, and save the set as a preset.

**Model map.** The whole model in one drawing. Each tensor is a point; tensors with a similar character (how the energy is spread over the directions, how the values are distributed) sit close together. The line joins the same tensor type from layer to layer. Click a point to open that tensor.

![The whole model: one point per tensor](docs/map.png)

**Concepts.** Each word is the final state of the model at the moment it is about to say that word, drawn the same way. These were measured on Qwen3.8 Flash-Next with Portuguese words (days of the week, months, numbers from 1 to 10, colours). Measuring needs the model running, so this project only draws what was measured; it does not measure.

![Days of the week as the model sees them](docs/concepts.png)

## Add your own model

Click **Add model** at the top right of the page, pick a GGUF file from the folders of your computer (or paste its path) and confirm. The file is only read: nothing is copied or changed. If the model is split into several files, pick any one of them and the others are found by name. A file that is incomplete, or that has nothing to draw, is refused with the reason.

The page opens on the new model and draws each tensor as you look at it, keeping the result for next time. For the map of the whole model, open **Model map** and click **Compute the map**: it computes every tensor in the background and shows how far it is.

For safety the button only works on the computer where the server is running, opened as `127.0.0.1` or `localhost`. From another machine, use the command line.

### From the command line

```
python compute.py add "My model" /path/to/model.gguf
python compute.py run my-model
```

`add` registers the file and prints the profile id. `run` computes every drawable tensor. It uses a third of the processor (at low priority where the system allows it), can be stopped and started again (it skips what is done), and only reads the file. `add` needs every file of a split GGUF listed.

Time in our runs: from under a second to about 10 seconds per tensor, depending on its size.

To compute the views that are not shipped for one of the two models above, download the same GGUF and register it under the same id:

```
python compute.py add "Qwen3.8 27B Uncensored Cyber Q8_0" /path/to/Qwen3.8-27B-Uncensored-Cyber-Q8_0.gguf --id qwen3.8-27b-uncensored-cyber-q8_0
```

Read as numbers: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K to Q6_K. A tensor is drawn when it has two dimensions, at least 16 on each side.

## How it works

For a tensor `W` with `M` rows and `n` columns (`n` the smaller side):

1. **Rows or columns.** The cloud is centred, then projected on its 3 strongest directions (PCA, computed from the `n x n` Gram matrix, so the cost depends on the small side). The three axes keep the same scale, so the shape is not stretched. A point very far out is held at the border.
2. **Joined.** No centring: `W = U S Vt`, row `i` goes to `U[i] * sqrt(S)` and column `j` to `V[j] * sqrt(S)`, both cut at 3 directions. That is why the product of a row point and a column point gives back the weight.
3. **Map.** Each tensor gets a signature: how fast the energy accumulates over the directions (rows and columns) plus a few numbers about the spread of its values. The signatures of all tensors go through one more PCA to 3D.

The numbers next to each drawing say how much the picture can be trusted: how much of the variation the 3 directions hold, and how many directions it takes to hold half of it. A tensor whose 3 directions hold 5% is a blob, whatever it looks like.

## About the names

The friendly names next to the technical ones (`data/<model>/names.json`) are not ours. For Qwen3.8 Flash-Next they were written by the model itself: each tensor type (in 1, 4 and 12 layers), and then each of the 48 layers (the tensors a layer writes its result through), was zeroed in memory, the model answered a fixed set of questions, the tensor was put back, and the model was shown what changed and asked to name the part. Where the description says "not tested", no ablation was run for that tensor. They are a reading aid, not ground truth.

For the 27B model nothing was ablated: its names are inherited from the tensor of the same type in Flash-Next, or given from the facts alone, and every one is marked as not tested.

## Files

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

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)
