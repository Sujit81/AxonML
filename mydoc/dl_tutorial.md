# Feed-forward networks from data to prediction, with AxonML

This tutorial follows one small neural network through its whole life: raw rows of numbers go in, a trained model comes out, and that model answers new questions. It covers only the simplest kind of network, the **feed-forward network** (FFN), also called a multi-layer perceptron (MLP).

It is written for someone who knows Python, can read some Rust, and has little deep-learning background. For making things *faster*, see the companion document, [AxonML performance knobs](perf_knobs.md).

## Contents

0. [How to read this](#0-how-to-read-this)
1. [The one idea of an FFN](#1-the-one-idea-of-an-ffn)
2. [The whole journey on one page](#2-the-whole-journey-on-one-page)
3. [Where each step lives in AxonML](#3-where-each-step-lives-in-axonml)
4. [Building blocks](#4-building-blocks)
5. [Data preparation](#5-data-preparation)
6. [Forward pass](#6-forward-pass)
7. [Loss](#7-loss)
8. [Backward pass](#8-backward-pass)
9. [Updating the weights](#9-updating-the-weights)
10. [The training loop](#10-the-training-loop)
11. [Judging the result](#11-judging-the-result)
12. [Saving and loading](#12-saving-and-loading)
13. [Inference, end to end](#13-inference-end-to-end)
14. [All knobs in one place](#14-all-knobs-in-one-place)
15. [When things go wrong](#15-when-things-go-wrong)
16. [A complete minimal program, and a glossary](#16-a-complete-minimal-program-and-a-glossary)

---

## 0. How to read this

**First time:** read sections 1 and 2, then 4 to 13 in order. Each concept uses only concepts that came before it. **In a hurry:** read section 2, then run the program in [section 16](#16-a-complete-minimal-program-and-a-glossary).

Each part of training is described the same way: what it is, what it does, why it helps (what breaks without it), how AxonML does it, and its knobs.

**Two kinds of statement.** Paragraphs that start with **In AxonML** describe this library, checked against its source (version 0.7.0). Everything else is general deep-learning knowledge that holds in PyTorch too. A paragraph that starts with **Trap** is something that can silently give you a wrong result.

**Source links.** `nn/layers/linear.rs:192` means `crates/axonml-nn/src/layers/linear.rs`, line 192. The first word is the crate name without `axonml-`. `exp/…` means `experiments/feynman_i_9_18/src/…`. Line numbers move when the code changes; the function names are the safer guide.

**Where the numbers come from.** There are two running examples:

| Example | What it is | Where its numbers come from |
|---|---|---|
| **The gravity experiment** | `experiments/feynman_i_9_18/`: 9 inputs, 8 hidden layers of 48, 1 output, 100,000 rows | its run logs in `runs/`. Unless stated otherwise: seed 1, 200 epochs |
| **The small program** | [section 16](#16-a-complete-minimal-program-and-a-glossary): the same formula, 2 hidden layers of 32, 10,000 rows, about 3 seconds to train | run for this document |

"Measured with the small program" means one setting was changed and the program run again, once, with the same seed. Large differences there mean something. Differences of 20 or 30 percent do not.

---

## 1. The one idea of an FFN

**An FFN is a function with many adjustable numbers inside. Training finds values for those numbers that make the function's output match your examples.**

In normal programming you write the rule:

```python
def force(m1, m2, G, distance):
    return G * m1 * m2 / distance**2      # you knew the rule
```

In machine learning you do not have the rule. You have examples, a flexible function, and a way to improve it:

```python
def force(inputs, weights):
    return some_flexible_function(inputs, weights)   # learn the weights from examples
```

**Real life: a mixing desk.** Imagine a sound desk with 16,993 sliders and no labels. You play a song, compare the sound with the recording you want, and nudge every slider a little in the direction that makes the difference smaller. After enough songs and nudges, the desk reproduces the recording, and also songs it has never played, if they are of the same kind.

| Mixing desk | Network |
|---|---|
| sliders | **weights** (also called **parameters**) |
| play a song | **forward pass** |
| how different does it sound? | **loss** |
| which way should each slider move? | **gradient**, found by the **backward pass** |
| nudge the sliders | **optimizer step** |
| songs kept aside to check the desk | **validation** and **test** data |

"Feed-forward" means that data flows in one direction, from input to output, with no loops and no memory of earlier inputs.

**The gravity experiment.** Two masses attract each other. The formula is Newton's:

```text
y = G * m1 * m2 / ( (x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2 )
```

The network gets the nine numbers `m1, m2, G, x1, x2, y1, y2, z1, z2` and must produce `y`. It is never told the formula. Because we know the true answer exactly, we can see precisely how good the network is. After training, its average error on unseen rows was 0.000038, while always answering with the average would give an error of 0.0945.

**What an FFN cannot do.** It imitates the examples *inside the range it has seen*. It does not discover the law of gravity. [Section 13](#13-inference-end-to-end) shows the same trained network being wrong by 65 percent when asked about a mass far outside its training range.

---

## 2. The whole journey on one page

```mermaid
flowchart TD
    A["Raw data<br/>rows of inputs x and answers y"] --> B["Check and split<br/>train / validation / test (5.1, 5.2)"]
    B --> C["Scale<br/>limits from train rows only (5.3)"]
    C --> D["Shuffle and cut into batches (5.4)"]
    D --> E["Forward pass<br/>batch in, predictions out (6)"]
    E --> F["Loss<br/>one number: how wrong? (7)"]
    F --> G["Backward pass<br/>gradient for every weight (8)"]
    G --> H["Optimizer step<br/>nudge every weight (9)"]
    H -- "next batch" --> D
    H -- "all batches used: one epoch" --> I["Validate<br/>error on rows not trained on (11)"]
    I -- "best so far" --> J["Save checkpoint<br/>weights and scaler (12)"]
    I -- "more epochs" --> D
    J --> K["Load, test once (11)"]
    K --> L["Inference<br/>scale, forward, un-scale (13)"]
```

The same journey as eight sentences:

| Step | In one sentence | Section |
|---|---|---|
| Prepare | Turn raw rows into numbers near the range -1 to 1, and hide some rows for honest checking | [5](#5-data-preparation) |
| Build | Stack a few simple layers and fill them with small random numbers | [4](#4-building-blocks) |
| Forward | Push a batch of rows through the layers to get predictions | [6](#6-forward-pass) |
| Loss | Reduce "how wrong was that?" to one number | [7](#7-loss) |
| Backward | Work out how each weight influenced that number | [8](#8-backward-pass) |
| Update | Move each weight a little in the direction that lowers it | [9](#9-updating-the-weights) |
| Judge | Measure the error on rows the network was not trained on | [11](#11-judging-the-result) |
| Use | Save, load, and predict for new inputs | [12](#12-saving-and-loading), [13](#13-inference-end-to-end) |

Forward, loss, backward and update together are one **step**. The gravity experiment did 125,000 of them in 439 seconds.

---

## 3. Where each step lives in AxonML

AxonML is split into crates (Python: packages). You use seven of them directly for an FFN. The arrows show the main dependencies: "is used by".

```mermaid
flowchart BT
    core["axonml-core<br/>raw arrays, CPU math"] --> tensor["axonml-tensor<br/>Tensor = ndarray"]
    tensor --> autograd["axonml-autograd<br/>Variable, backward, no_grad"]
    autograd --> nn["axonml-nn<br/>Linear, SiLU, Sequential, losses"]
    nn --> optim["axonml-optim<br/>AdamW, schedules, clipping"]
    tensor --> data["axonml-data<br/>Dataset, DataLoader"]
    nn --> ser["axonml-serialize<br/>Checkpoint, save, load"]
    nn --> train["axonml-train<br/>EarlyStopping"]
    optim --> P["your program"]
    data --> P
    ser --> P
    train --> P
```

There is also an umbrella crate, `axonml`, that re-exports all of them. The examples here use the small crates directly, as the experiment does.

**PyTorch names and AxonML names:**

| PyTorch | AxonML | Difference to know |
|---|---|---|
| `torch.tensor(...)` | `Tensor::from_vec(vec, &[2, 3])?` | shape is explicit; a wrong element count is an error |
| tensor with `requires_grad` | `Variable::new(tensor, true)` | `Tensor` never tracks gradients; `Variable` wraps it and does |
| `nn.Parameter` | `Parameter` | a named `Variable`; clones share the same numbers |
| `nn.Linear(9, 48)` | `Linear::new(9, 48)` | different default initialization, see [4.7](#47-initialization) |
| `nn.SiLU()` | `SiLU` | same |
| `nn.Sequential(a, b)` | `Sequential::new().add(a).add(b)` | `push` adds to an existing one |
| `model(x)` | `model.forward(&x)` | |
| `F.mse_loss(p, t)` | `p.mse_loss(&t)` or `MSELoss::new().compute(&p, &t)` | shape trap, see [7](#7-loss) |
| `loss.backward()` | `loss.backward()` | can be called twice on the same loss |
| `with torch.no_grad():` | `no_grad(\|\| ...)` | applies to the current thread only |
| `optim.AdamW(...)` | `AdamW::new(params, lr)` | no parameter groups |
| `clip_grad_norm_` | `clip_grad_norm(&params, max)` | hides NaN, see [9.6](#96-gradient-clipping) |
| `lr_scheduler.*` | `StepLR`, `CosineAnnealingLR`, `WarmupLR`, … | no way to chain two |
| `DataLoader(ds, 64, shuffle=True)` | `DataLoader::new(ds, 64).shuffle(true)` | the shuffle cannot be seeded |
| `torch.manual_seed(1)` | `init::with_seed(1, \|\| ...)` | covers tensor creation and dropout only |
| `torch.save(state_dict)` | `save_model`, `save_checkpoint` | |
| `model.load_state_dict` | `load_model(&model, path)?` | skips mismatches silently; check the count |

**What AxonML does not have**, so you write it yourself, as the experiment did:

| Missing | The experiment's own version |
|---|---|
| a CSV reader | [`exp/data.rs:32`](../experiments/feynman_i_9_18/src/data.rs#L32) `Table::parse` |
| a scaler that learns its limits from data | [`exp/data.rs:97`](../experiments/feynman_i_9_18/src/data.rs#L97) `Scaler` |
| a seeded split and a seeded shuffle | [`exp/data.rs:73`](../experiments/feynman_i_9_18/src/data.rs#L73) `split`, [`exp/data.rs:215`](../experiments/feynman_i_9_18/src/data.rs#L215) `epoch_order` |
| warmup followed by cosine | [`exp/train.rs:23`](../experiments/feynman_i_9_18/src/train.rs#L23) `learning_rate` |
| parameter groups (decay some weights, not others) | two `AdamW` objects, [`exp/train.rs:140`](../experiments/feynman_i_9_18/src/train.rs#L140) |
| a trainer that runs the loop for you | [`exp/train.rs:205`](../experiments/feynman_i_9_18/src/train.rs#L205), the loop itself |
| regression metrics (MAE, RMSE, R², MAPE) | [`exp/metrics.rs:20`](../experiments/feynman_i_9_18/src/metrics.rs#L20) `evaluate` |
| strict loading | [`exp/checkpoint.rs:38`](../experiments/feynman_i_9_18/src/checkpoint.rs#L38) `restore` |
| splitting a batch over CPU cores | [`exp/parallel.rs:46`](../experiments/feynman_i_9_18/src/parallel.rs#L46) `Workers::backward` |

`axonml-train` does contain a `TrainingConfig` struct ([`train/trainer.rs:28`](../crates/axonml-train/src/trainer.rs#L28)) and a `Callback` trait ([`train/trainer.rs:229`](../crates/axonml-train/src/trainer.rs#L229)). Nothing in the library reads the first or calls the second. They do not run a training loop.

**Three Rust habits you will see in the code:**

- `?` means "if this failed, return the error now", like letting a Python exception travel up.
- `&x` lends a value without giving it away. AxonML's `forward` borrows its input.
- `.clone()` on a tensor is cheap. It copies a pointer, not the numbers, like `b = a` for a NumPy array.

---

## 4. Building blocks

### 4.1 Tensor

A **tensor** is a block of numbers with a **shape**. It is what NumPy calls an `ndarray`.

| Shape | Meaning here |
|---|---|
| `[]` | one number, for example the loss |
| `[48]` | a list, for example the biases of a layer |
| `[128, 9]` | a table: 128 rows (examples), 9 columns (inputs) |

The rule for this whole document: **the first dimension counts examples, the last dimension counts features.**

```python
import numpy as np
a = np.array([[1., 2., 3.], [4., 5., 6.]])
print(a.shape)                              # (2, 3)
print((a + np.array([10., 20., 30.]))[1])   # [14. 25. 36.]
print(a @ a.T)                              # [[14. 32.] [32. 77.]]
```

```rust
let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
println!("{:?}", a.shape());                                  // [2, 3]
let b = Tensor::from_vec(vec![10.0f32, 20.0, 30.0], &[3])?;
println!("{:?}", a.add(&b)?.to_vec());                        // [11, 22, 33, 14, 25, 36]
println!("{:?}", a.matmul(&a.t()?)?.to_vec());                // [14, 32, 32, 77]
```

Two operations matter more than all others:

- **Broadcasting:** adding a list of 3 to a table with 3 columns adds it to *every row*. Handy, and also the source of a nasty bug in [section 7](#7-loss).
- **Matrix multiply** (`@` in Python): `[m, k] @ [k, n]` gives `[m, n]`. The two inner sizes must be equal.

**In AxonML:** the struct is at [`tensor/tensor.rs:156`](../crates/axonml-tensor/src/tensor.rs#L156), `from_vec` at [`tensor/tensor.rs:204`](../crates/axonml-tensor/src/tensor.rs#L204), `matmul` at [`tensor/tensor.rs:1356`](../crates/axonml-tensor/src/tensor.rs#L1356). A mismatch is a clear error: `matmul inner dimensions must match: 3 vs 2`. `transpose` returns a view and copies nothing ([views in the performance guide](perf_knobs.md#66-views-not-copying-data-)). Networks use `f32`, 32-bit floats with about 7 significant digits.

### 4.2 Neuron

A **neuron** multiplies each input by its own weight, adds them up, and adds one more number, the **bias**:

```text
output = x1*w1 + x2*w2 + ... + x9*w9 + bias
```

**Real life: guessing the price of a flat.** Price = area × 3000 + rooms × 5000 + 20,000. The weights 3000 and 5000 say how much each input matters. The bias 20,000 is the starting point when every input is zero. Learning means finding good values for those three numbers.

### 4.3 Linear layer

A **linear layer** is many neurons side by side, all looking at the same inputs. With 9 inputs and 48 neurons there are 9 × 48 weights. Doing all neurons for all rows at once is one matrix multiply:

```python
import numpy as np
x = np.zeros((128, 9))     # 128 rows, 9 inputs
W = np.zeros((48, 9))      # one row of 9 weights per neuron
b = np.zeros(48)           # one bias per neuron
y = x @ W.T + b
print(y.shape)             # (128, 48)
```

- **What it does:** mixes the inputs into new combinations. An output can learn to mean "x2 minus x1", for example.
- **Without it:** there is nothing to learn. Nearly all the adjustable numbers of an FFN are here.
- **In AxonML:** `Linear` ([`nn/layers/linear.rs:69`](../crates/axonml-nn/src/layers/linear.rs#L69)). Its weight has shape `[outputs, inputs]`, like PyTorch. `forward` ([`nn/layers/linear.rs:192`](../crates/axonml-nn/src/layers/linear.rs#L192)) does exactly the line above: transpose, matmul, add the bias. The last input dimension must equal the layer's input size.
- **Knobs:** input size, output size, and bias on or off: `Linear::with_bias(9, 48, false)` ([`nn/layers/linear.rs:89`](../crates/axonml-nn/src/layers/linear.rs#L89)). A comment in that file mentions `Linear::no_bias`; that function does not exist.

This matrix multiply is where most of the arithmetic goes, so it is also where the performance guide spends the most time: [which library does it](perf_knobs.md#61-which-library-does-the-matrix-multiply-) and [how it is split across cores](perf_knobs.md#62-splitting-one-multiply-across-cores-).

### 4.4 Activation

**The problem:** stacking linear layers alone gains nothing. A linear function of a linear function is still linear:

```python
import numpy as np
x = np.array([[1., 1.]])
A = np.array([[1., 2.], [3., 4.]])
B = np.array([[0., 1.], [1., 1.]])
print((x @ A.T) @ B.T)     # two layers:             [[ 7. 10.]]
print(x @ (B @ A).T)       # one layer does the same: [[ 7. 10.]]
```

Eight such layers could still only draw a flat plane. The fix is to bend each number between the layers with a simple curve, the **activation function**. Many small bends, combined, can follow almost any smooth shape. **Real life:** one straight stick cannot follow a circle, but many short sticks with bends between them can.

| z | ReLU | SiLU | Sigmoid | Tanh |
|---|---|---|---|---|
| -4 | 0 | -0.072 | 0.018 | -0.999 |
| -2 | 0 | -0.238 | 0.119 | -0.964 |
| 0 | 0 | 0 | 0.500 | 0 |
| 2 | 2 | 1.762 | 0.881 | 0.964 |
| 4 | 4 | 3.928 | 0.982 | 0.999 |

- **ReLU** is `max(0, z)`: keep positives, drop negatives. Simple and fast. A neuron that is negative for every row outputs 0, gets no gradient, and may never recover (a "dead" neuron).
- **SiLU** is `z * sigmoid(z)`: like ReLU, but smooth. The slope at -1 is 0.07, not 0, so a neuron there can still learn. The experiment uses it because the target is a smooth formula.
- **Sigmoid** squeezes to 0..1 and **tanh** to -1..1. Far from zero they are almost flat, so their slope is almost zero and learning fades in deep stacks.

Measured with the small program (error on validation rows, lower is better):

| Activation | Mean absolute error | Compared with SiLU |
|---|---|---|
| none | 0.00975 | 5.6 times worse |
| ReLU | 0.00425 | 2.5 times worse |
| Sigmoid | 0.00355 | 2.1 times worse |
| Tanh | 0.00346 | 2.0 times worse |
| SiLU | 0.00173 | |

"None" does better than you may expect, because the logarithm in the data preparation ([5.3](#53-scaling)) already removes most of the curvature of this formula.

**In AxonML:** `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `GELU`, `SiLU`, `ELU` are in [`nn/activation.rs:36`](../crates/axonml-nn/src/activation.rs#L36) and below; `SiLU` is at [`nn/activation.rs:285`](../crates/axonml-nn/src/activation.rs#L285). An activation has no weights. Do not put one after the last layer for regression: the output must be free to take any value. **Knob:** the choice itself.

### 4.5 Stacking layers

One linear layer plus one activation is a **hidden layer**. An FFN is several hidden layers and a final linear layer.

```mermaid
flowchart TD
    I["input<br/>9 numbers"] --> H1["Linear 9 to 48<br/>SiLU"]
    H1 --> H2["Linear 48 to 48<br/>SiLU"]
    H2 --> D["... 6 more ..."]
    D --> O["Linear 48 to 1"]
    O --> Y["prediction<br/>1 number"]
```

Early layers build simple combinations of the inputs. Later layers combine those. Nobody tells a layer what to represent; training decides.

```rust
let mut model = Sequential::new();
let mut inputs = 9;
for _ in 0..8 {
    model.push(Linear::new(inputs, 48));
    model.push(SiLU);
    inputs = 48;
}
model.push(Linear::new(48, 1));      // no activation at the end
println!("{}", model.num_parameters()); // 16993
```

- **In AxonML:** `Sequential` ([`nn/sequential.rs:50`](../crates/axonml-nn/src/sequential.rs#L50)) runs its layers in order ([`nn/sequential.rs:111`](../crates/axonml-nn/src/sequential.rs#L111)). Every layer implements the `Module` trait ([`nn/module.rs:96`](../crates/axonml-nn/src/module.rs#L96)): `forward`, `parameters`, `named_parameters`. Names are positions: `0.weight`, `0.bias`, `2.weight`. Position 1 is a SiLU, which has no parameters.
- **Knobs:** **width** (48) and **depth** (8 hidden layers).

| Too small | Too large |
|---|---|
| cannot follow the shape of the data; training error stays high (**underfitting**) | slower, more memory; can memorize a small data set (**overfitting**, [11.3](#113-overfitting)) |

Measured with the small program: width 4 gave an error of 0.0079, width 32 gave 0.0017, width 128 gave 0.0008 but took nine times as long.

### 4.6 Counting parameters

A linear layer has `inputs × outputs` weights plus `outputs` biases.

| Layer | Weights | Biases | Total |
|---|---|---|---|
| first hidden | 9 × 48 = 432 | 48 | 480 |
| hidden 2 to 8, each | 48 × 48 = 2,304 | 48 | 2,352 |
| all seven of those | | | 16,464 |
| output | 48 × 1 = 48 | 1 | 49 |
| **sum** | | | **16,993** |

At 4 bytes each that is 68 KB. The saved file is 69,622 bytes. Comparing the count with the number of training rows (here 80,000) is a first hint about the risk of memorizing: far more parameters than rows means more care is needed.

### 4.7 Initialization

**What it is:** the starting values of the weights, before any training.

**Why not all zeros?** Then every neuron in a layer computes the same thing, gets the same gradient, and stays identical forever. Measured with the small program: starting from zeros, the network never learned anything except "answer with the average"; its error was 0.098. The weights must start *different*, so we use random numbers.

**Why does the size matter?** Each layer multiplies by its weights. If they are a bit too large, the signal grows at every layer; too small, and it vanishes. **Real life:** a photocopy of a photocopy. Copy at 101% or 99% and it is fine; at 150% or 50%, after eight copies nothing is readable.

This is the spread (standard deviation) of the signal after each of 8 hidden layers of 48 with SiLU, measured with AxonML:

| Starting weights | Layer 1 | Layer 4 | Layer 8 |
|---|---|---|---|
| random, spread 1.0 | 1.1 | 120 | 86,000 |
| random, spread 0.01 | 0.0093 | 0.0000004 | 0.0000000000006 |
| random, spread sqrt(2 / inputs), "He" | 0.49 | 0.24 | 0.076 |
| `Linear::new` default | 0.45 | 0.18 | 0.051 |

The **He** (or Kaiming) rule picks the spread from the number of inputs of the layer: `sqrt(2 / inputs)`. For 48 inputs that is 0.204. The output layer has no activation after it, so the experiment uses `sqrt(1 / inputs)` there.

**In AxonML:**

- `Linear::new` uses He-style uniform random weights between ±sqrt(6 / inputs) and **zero biases** ([`nn/layers/linear.rs:90`](../crates/axonml-nn/src/layers/linear.rs#L90), [`nn/init.rs:136`](../crates/axonml-nn/src/init.rs#L136)). PyTorch's default is smaller, ±1/sqrt(inputs), with random biases. So the same architecture does not start the same way in the two libraries.
- `Linear::from_weights(weight, bias)` ([`nn/layers/linear.rs:110`](../crates/axonml-nn/src/layers/linear.rs#L110)) takes your own tensors. The experiment builds every layer this way ([`exp/model.rs:11`](../experiments/feynman_i_9_18/src/model.rs#L11)).
- `init::with_seed(1, || ...)` makes the random numbers repeatable ([`tensor/rng.rs:39`](../crates/axonml-tensor/src/rng.rs#L39)). Without a seed they differ on every run.

**Trap:** the arguments of the init functions come in different orders: `xavier_uniform(fan_in, fan_out)` ([`nn/init.rs:96`](../crates/axonml-nn/src/init.rs#L96)) but `kaiming_uniform(fan_out, fan_in)` ([`nn/init.rs:136`](../crates/axonml-nn/src/init.rs#L136)). `fan_in` means the number of inputs. Also, `init::orthogonal` ([`nn/init.rs:177`](../crates/axonml-nn/src/init.rs#L177)) only makes each row length 1; it does not make the rows orthogonal.

**Knobs:** the rule and the seed. Change the seed to see how much of a result is luck: the experiment's final test errors for seeds 1, 2 and 3 were 0.0000381, 0.0000419 and 0.0000400.

---

## 5. Data preparation

**The core idea: a network can only be as good as the numbers you feed it, and you can only trust its score if some rows were kept away from it.**

```mermaid
flowchart TD
    A["CSV file, 100,000 rows"] --> B["check: header, column count,<br/>every number finite"]
    B --> S["seeded split"]
    S --> T["train 80,000"]
    S --> V["validation 10,000"]
    S --> E["test 10,000"]
    T --> F["learn the scaler limits<br/>from train rows ONLY"]
    F --> G["apply the same limits to all three"]
    V --> G
    E --> G
    G --> L["Dataset, DataLoader<br/>shuffle and batch the train part"]
```

### 5.1 Loading and checking

- **What it does:** reads the file and refuses anything strange.
- **Why it helps:** one `NaN` ("not a number") in one row turns the loss into NaN, and then every weight. Finding that during training is far harder than finding it here.
- **In AxonML:** the library has no CSV reader. The experiment wrote its own ([`exp/data.rs:32`](../experiments/feynman_i_9_18/src/data.rs#L32)): it checks the header, the number of columns, and that every value is finite.

The first row of the file, rounded:

| m1 | m2 | G | x1 | x2 | y1 | y2 | z1 | z2 | y (answer) |
|---|---|---|---|---|---|---|---|---|---|
| 1.356 | 1.750 | 1.147 | 3.694 | 1.209 | 3.735 | 1.715 | 3.463 | 1.351 | 0.18496 |

Always look at the ranges too. Here the masses and G lie between 1 and 2, the first position between 3 and 4, and the second between 1 and 2. That tells you the range in which the model can later be trusted.

### 5.2 Splitting: train, validation, test

**Real life: studying for an exam.** The **training** rows are the exercises you practise with. The **validation** rows are mock exams: you do not study them, but you look at the score and adjust how you study. The **test** rows are the final exam, opened once.

| Part | Rows | Used for | How often |
|---|---|---|---|
| train | 80,000 | changing the weights | every epoch |
| validation | 10,000 | choosing: which epoch is best, which settings, when to stop | every epoch |
| test | 10,000 | reporting | once, at the end |

Why both validation and test? Because choosing the best of 200 epochs on the validation score makes that score slightly too optimistic. The test rows had no part in any choice.

- **Without a split:** a model that memorized the training rows looks perfect, and you find out in production.
- **In AxonML:** `SubsetDataset::random_split` exists ([`data/dataset.rs:260`](../crates/axonml-data/src/dataset.rs#L260)), but **it cannot be seeded**, so you get a different split on every run. The experiment wrote its own seeded split ([`exp/data.rs:73`](../experiments/feynman_i_9_18/src/data.rs#L73)).
- **Knobs:** the sizes and the seed. Keep the split seed fixed when comparing two settings, or you compare the splits instead.

**Leakage** means that information from validation or test rows reaches training. The score then looks better than reality. Common ways it happens:

- computing scaling limits from *all* rows instead of only the training rows;
- the same row, or near copies of it, in two parts;
- rows that are ordered in time, split at random, so the model "sees the future".

An honest detail about the experiment: its split puts the rows with the largest and smallest answer into the training part on purpose, so that scaled answers never leave -1 to 1. That decision looks at all answers, so strictly it is a very small peek, involving at most a handful of rows out of 100,000.

### 5.3 Scaling

**What it is:** shifting and stretching each column so that all columns have a similar, small range.

**Why it helps.** Starting weights are chosen for inputs of about size 1 ([4.7](#47-initialization)). If one column runs from 0 to 1 and another from 0 to 1,000,000, the second one drowns the first, and no single learning rate suits both.

**Inputs: min/max scaling.** Learn the smallest and largest value of each column, then map them to -1 and 1:

```text
scaled = 2 * (x - min) / (max - min) - 1
```

First row of the file, mass m1: `2 * (1.35611 - 1.00001) / (1.99999 - 1.00001) - 1 = -0.2878`.

**Target: logarithm first.** The answers `y` run from 0.057 to 1.901. Most are small and a few are large. The experiment takes the natural logarithm and then applies min/max scaling. This does two useful things:

1. An error of 0.01 matters more for an answer of 0.06 than for 1.9. After the logarithm, equal errors mean equal *percentages*.
2. The logarithm turns multiplication into addition: `ln(G*m1*m2/d²) = ln G + ln m1 + ln m2 - ln d²`. Sums are easy for a network that is made of sums.

It only works for answers above zero, so the experiment checks for that ([`exp/data.rs:164`](../experiments/feynman_i_9_18/src/data.rs#L164)).

For the first row: `ln(0.18496) = -1.68763`, and with the limits -2.86039 and 0.64250 the scaled target is `-0.33040`. To read a prediction you must do the reverse, un-scale and then `exp`.

Measured with the small program:

| Preparation | Error (MAE) | Mean % error |
|---|---|---|
| inputs scaled, target log + min/max | 0.00173 | 0.59 % |
| inputs scaled, target min/max without log | 0.00248 | 0.96 % |
| inputs scaled, raw target | 0.00375 | 1.52 % |
| raw inputs, target log + min/max | 0.00353 | 1.19 % |

The raw ranges here are already friendly (1 to 4), so this data forgives you. With columns in the thousands, skipping the scaling usually makes training fail.

- **In AxonML:** there is no scaler that learns limits from data. The transforms `Normalize` and `Scale` ([`data/transforms.rs:109`](../crates/axonml-data/src/transforms.rs#L109), [`data/transforms.rs:451`](../crates/axonml-data/src/transforms.rs#L451)) apply numbers that *you* supply. The experiment's scaler is [`exp/data.rs:97`](../experiments/feynman_i_9_18/src/data.rs#L97): `fit` on the training rows, `scale_x`, `scale_y`, `unscale_y`.
- **Trap:** `Normalize::per_channel` is made for images. Given a plain row of features it silently uses the first mean and the first standard deviation for *every* column ([`data/transforms.rs:194`](../crates/axonml-data/src/transforms.rs#L194)). Checked: normalizing `[1, 10, 100]` with means `[1, 10, 100]` gives `[0, 9, 99]` instead of `[0, 0, 0]`.
- **The scaler is part of the model.** Lose its limits and the saved weights are useless ([section 12](#12-saving-and-loading)).
- **Knobs:** the method (min/max, or mean/standard deviation when there are outliers) and whether to use a logarithm.

### 5.4 Batches, shuffling, Dataset and DataLoader

A **batch** is a small group of rows processed together. The weights are updated once per batch. The gradient of a batch is an *estimate* of the gradient over all rows.

**Real life: asking for directions.** Asking one stranger is quick but may mislead you. Asking all 80,000 people in town before every step is accurate and hopelessly slow. Asking 128 gives a good direction, 625 times per round.

- **Steps per epoch** = rows / batch size, rounded up: 80,000 / 128 = 625.
- **Shuffling** puts the rows in a new random order each epoch. Without it, a file sorted by answer gives batches with only small or only large answers, and the weights are pulled one way and then the other. Measured with the small program: with sorted rows and no shuffle, the validation loss after the first epoch was 23 times worse than normal. It mostly recovered by the end.

**In AxonML:**

| Piece | What it does | Where |
|---|---|---|
| `Dataset` | a trait with `len` and `get(i)`: "give me row i" | [`data/dataset.rs:27`](../crates/axonml-data/src/dataset.rs#L27) |
| `TensorDataset` | rows from an input tensor and a target tensor | [`data/dataset.rs:52`](../crates/axonml-data/src/dataset.rs#L52) |
| `SubsetDataset` | a dataset seen through a list of row numbers | [`data/dataset.rs:248`](../crates/axonml-data/src/dataset.rs#L248) |
| `DataLoader` | walks through a dataset and stacks rows into batches | [`data/dataloader.rs:75`](../crates/axonml-data/src/dataloader.rs#L75) |

```rust
let x = Tensor::from_vec(vec![0.0f32; 10 * 9], &[10, 9])?;
let y = Tensor::from_vec(vec![0.0f32; 10], &[10, 1])?;
let loader = DataLoader::new(TensorDataset::new(x, y), 4);
for batch in loader.iter() {
    println!("{:?} {:?}", batch.data.shape(), batch.targets.shape());
}
// [4, 9] [4, 1]
// [4, 9] [4, 1]
// [2, 9] [2, 1]     the last batch is smaller
```

- **Defaults:** `shuffle = false`, `drop_last = false`, `num_workers = 0` ([`data/dataloader.rs:96`](../crates/axonml-data/src/dataloader.rs#L96)). **You must turn on shuffling yourself.**
- **Trap:** `.shuffle(true)` uses a random source that cannot be seeded ([`data/sampler.rs:115`](../crates/axonml-data/src/sampler.rs#L115)). Checked: two loaders created under the same `init::with_seed(1, ...)` gave different orders. For repeatable runs, shuffle a list of row numbers yourself and wrap the data in a `SubsetDataset`. The experiment does this ([`exp/data.rs:215`](../experiments/feynman_i_9_18/src/data.rs#L215)), and so does [section 16](#16-a-complete-minimal-program-and-a-glossary).
- **Preparing batches in the background** is a speed knob: the experiment uses one extra thread and a queue of 4 batches ([`exp/data.rs:226`](../experiments/feynman_i_9_18/src/data.rs#L226)). See [workers](perf_knobs.md#81-workers--available--off-by-default) and [prefetching](perf_knobs.md#82-prefetching-).

**The batch size knob**, measured with the small program at a fixed 40 epochs and a fixed learning rate:

| Batch | Steps in 40 epochs | Error (MAE) |
|---|---|---|
| 8 | 40,000 | 0.0003 |
| 64 | 5,000 | 0.0017 |
| 512 | 640 | 0.0071 |
| 8,000 (all rows) | 40 | 0.0654 |

The lesson is not "small is always better". Small batches got more *steps* from the same data. If you raise the batch size, train for more epochs or raise the learning rate. Larger batches also use the hardware better.

---

## 6. Forward pass

**What it is:** pushing a batch through the layers to get predictions.

Follow the shapes. This is the experiment's network with one batch, printed by AxonML:

| Step | Operation | Shape afterwards |
|---|---|---|
| input | | `[128, 9]` |
| layer 0 | Linear: `[128, 9] @ [9, 48]`, plus 48 biases | `[128, 48]` |
| layer 1 | SiLU on every number | `[128, 48]` |
| layer 2 | Linear: `[128, 48] @ [48, 48]`, plus 48 biases | `[128, 48]` |
| layers 3 to 15 | the same pattern | `[128, 48]` |
| layer 16 | Linear: `[128, 48] @ [48, 1]`, plus 1 bias | `[128, 1]` |

The 128 rows never influence each other. They are processed together only because that is faster.

### A network small enough to do by hand

2 inputs, 2 hidden neurons with ReLU (easier by hand than SiLU), 1 output. We will use it until the end of section 9.

```text
W1 = [[ 1.0, 0.5 ],      b1 = [0, 0]
      [-1.0, 0.25]]
W2 = [[ 0.5, 2.0 ]]      b2 = [0.25]

input x = [1, 2]         correct answer t = 1
```

| Step | Arithmetic | Result |
|---|---|---|
| hidden neuron 1 | 1×1.0 + 2×0.5 + 0 | 2.0 |
| hidden neuron 2 | 1×(-1.0) + 2×0.25 + 0 | -0.5 |
| ReLU | max(0, 2.0), max(0, -0.5) | 2.0, 0.0 |
| output | 2.0×0.5 + 0.0×2.0 + 0.25 | **1.25** |

The network says 1.25 and the right answer is 1. In AxonML:

```rust
let tensor = |v: &[f32], shape: &[usize]| Tensor::from_vec(v.to_vec(), shape).unwrap();
let model = Sequential::new()
    .add(Linear::from_weights(tensor(&[1.0, 0.5, -1.0, 0.25], &[2, 2]), Some(tensor(&[0.0, 0.0], &[2]))))
    .add(ReLU)
    .add(Linear::from_weights(tensor(&[0.5, 2.0], &[1, 2]), Some(tensor(&[0.25], &[1]))));

let x = Variable::new(tensor(&[1.0, 2.0], &[1, 2]), false);   // one row, no gradient needed
let t = Variable::new(tensor(&[1.0], &[1, 1]), false);
let out = model.forward(&x);
println!("{:?}", out.data().to_vec());                        // [1.25]
```

**In AxonML:** the input is wrapped in a `Variable` ([`autograd/variable.rs:82`](../crates/axonml-autograd/src/variable.rs#L82)). The `false` says "this is data, not something to learn", which lets the backward pass skip work ([skipping gradients nobody needs](perf_knobs.md#72-skipping-gradients-nobody-needs-)). While the forward pass runs, AxonML quietly records every operation. [Section 8](#8-backward-pass) shows why.

**Trap:** `Variable::reshape` with an impossible shape does not fail. It returns the data unchanged ([`autograd/variable.rs:740`](../crates/axonml-autograd/src/variable.rs#L740)). Check shapes yourself after a reshape. `Tensor::reshape` does return an error.

---

## 7. Loss

**What it is:** one number that says how wrong the predictions of a batch are. Zero is perfect.

**Why one number?** Because "make it better" must become "make this number smaller". That is a question calculus can answer.

For predicting quantities (**regression**) the usual choice is the **mean squared error** (MSE): take each error, square it, average.

```python
import numpy as np
prediction = np.array([[1.25]])
target = np.array([[1.0]])
print(((prediction - target) ** 2).mean())   # 0.0625
```

Squaring makes errors above and below count alike, and makes big errors count much more than small ones: an error of 2 costs four times as much as an error of 1.

```rust
let prediction = Variable::new(Tensor::from_vec(vec![1.25f32], &[1, 1])?, true);
let target = Variable::new(Tensor::from_vec(vec![1.0f32], &[1, 1])?, false);
let loss = prediction.mse_loss(&target);
println!("{}", loss.data().item()?);          // 0.0625
```

| Loss | In AxonML | Use it when |
|---|---|---|
| MSE | `mse_loss`, `MSELoss` ([`nn/loss.rs:58`](../crates/axonml-nn/src/loss.rs#L58)) | the normal choice for regression |
| L1 (mean absolute error) | `L1Loss` ([`nn/loss.rs:112`](../crates/axonml-nn/src/loss.rs#L112)) | the data has outliers that should not dominate |
| Smooth L1 (Huber) | `SmoothL1Loss` ([`nn/loss.rs:1130`](../crates/axonml-nn/src/loss.rs#L1130)) | between the two |
| Cross-entropy | `CrossEntropyLoss` ([`nn/loss.rs:320`](../crates/axonml-nn/src/loss.rs#L320)) | choosing one of several classes (not regression) |

**In AxonML** `mse_loss` ([`autograd/variable.rs:713`](../crates/axonml-autograd/src/variable.rs#L713)) is literally "subtract, square, mean". Two traps, both checked by running them:

- **Trap: shapes `[N, 1]` and `[N]`.** They look alike, but broadcasting turns their difference into an `[N, N]` table: every prediction is compared with every target. Predictions `[1, 2, 3, 4]` against the *identical* targets `[1, 2, 3, 4]` gave a loss of **2.5** instead of 0, with no error. Always give targets the shape `[N, 1]`. PyTorch does the same, but prints a warning.
- **Trap: `MSELoss::forward`.** `MSELoss` can be used as a layer, and then it returns its input unchanged ([`nn/loss.rs:95`](../crates/axonml-nn/src/loss.rs#L95)). Call `.compute(&prediction, &target)`, or simply `prediction.mse_loss(&target)`.

**The loss is measured in scaled units.** In the experiment the final validation loss was 0.0000000109. That number means nothing to a physicist. [Section 11](#111-metrics-in-real-units) turns it into real units.

**Knob:** which loss. It decides what "good" means.

---

## 8. Backward pass

### 8.1 The question it answers

For every weight: **if I increase this weight a tiny bit, does the loss go up or down, and how fast?** That answer is the **gradient** of the weight. A gradient of 0.5 means: "raise this weight by 0.001 and the loss rises by about 0.0005".

You could find out by trying: change one weight, run the network again, compare. With 16,993 weights that is 16,993 extra forward passes per step. The backward pass finds all of them for roughly the cost of two or three forward passes. This is why deep learning is practical.

### 8.2 The chain rule

**Real life: gears.** If gear A turns gear B twice as fast, and B turns C three times as fast, then A turns C 2 × 3 = 6 times as fast. To find the effect through a chain, **multiply the effects of the links**. A network is a chain of simple operations, and each link has a simple rule.

| Operation | Given the gradient `g` of its output, the gradient of its input is |
|---|---|
| `y = a + b` | `g` for both |
| `y = a * w` | `g * w` for a, and `g * a` for w |
| ReLU | `g` where the input was positive, otherwise 0 |
| squared error, one row | `2 * (prediction - target)` |

### 8.3 The small network, backwards

Start at the loss and walk to the front. Remember: inputs 1 and 2, hidden 2.0 and 0.0, output 1.25, answer 1.

| Going back through | Arithmetic | Gradient |
|---|---|---|
| loss → output | 2 × (1.25 - 1) | 0.5 |
| output → W2 | 0.5 × [2.0, 0.0] | **[1.0, 0.0]** |
| output → b2 | 0.5 × 1 | **0.5** |
| output → hidden values | 0.5 × [0.5, 2.0] | [0.25, 1.0] |
| through ReLU | neuron 1 was positive: keep. Neuron 2 was negative: 0 | [0.25, 0] |
| hidden → W1, neuron 1 | 0.25 × [1, 2] | **[0.25, 0.5]** |
| hidden → W1, neuron 2 | 0 × [1, 2] | **[0, 0]** |
| hidden → b1 | | **[0.25, 0]** |

The output was too high. All the non-zero gradients are positive, so those weights should go down. Neuron 2 did not take part in this answer, so it learns nothing from this row.

Continuing the Rust example from section 6:

```rust
let loss = out.mse_loss(&t);
loss.backward();
for p in model.parameters() {
    println!("{:<6} {:?}", p.name(), p.grad().unwrap().to_vec());
}
// weight [0.25, 0.5, 0.0, 0.0]
// bias   [0.25, 0.0]
// weight [1.0, 0.0]
// bias   [0.5]
```

Same numbers. As a second check, the first weight was moved from 0.999 to 1.001 and the change of the loss measured: 0.24998 per unit, which matches 0.25.

### 8.4 How AxonML records and replays

**Real life: retracing your steps.** You walk through a building and leave a note at each door: "came from there, did this". To get back, you read the notes in reverse order.

During the forward pass, every operation on a `Variable` that needs gradients leaves such a note: a **`GradFn`**. It knows (1) which operation it was, (2) the numbers needed for its rule, and (3) which notes came before it. Together the notes form the **computation graph**. This is the graph AxonML recorded for our small network; data flowed downwards, gradients flow upwards:

```mermaid
flowchart BT
    L["MeanBackward<br/>(the loss)"] --> P["PowBackward<br/>squared"]
    P --> S["SubBackward<br/>prediction - target"]
    S --> A2["AddBackward<br/>+ b2"]
    A2 --> M2["MatMulBackward<br/>@ W2"]
    A2 --> B2["AccumulateGrad: b2"]
    M2 --> R["ReluBackward"]
    M2 --> T2["TransposeBackward"] --> W2["AccumulateGrad: W2"]
    R --> A1["AddBackward<br/>+ b1"]
    A1 --> M1["MatMulBackward<br/>@ W1"]
    A1 --> B1["AccumulateGrad: b1"]
    M1 --> T1["TransposeBackward"] --> W1["AccumulateGrad: W1"]
```

`loss.backward()` then does four things ([`autograd/backward.rs:54`](../crates/axonml-autograd/src/backward.rs#L54)):

1. Start with gradient 1.0 at the loss. The loss must be a single number, otherwise it stops with an error ([`autograd/variable.rs:306`](../crates/axonml-autograd/src/variable.rs#L306)).
2. Sort the notes so that each one comes after everything that depends on it ([`autograd/backward.rs:146`](../crates/axonml-autograd/src/backward.rs#L146)).
3. For each note, apply its rule and pass the results on. If two paths lead to the same place, **add** their gradients.
4. At a weight, `AccumulateGrad` **adds** the gradient to what is already stored there ([`autograd/grad_fn.rs:132`](../crates/axonml-autograd/src/grad_fn.rs#L132)).

You can print the graph of your own model with `axonml_autograd::inspect::trace_backward` and `to_dot` ([`autograd/inspect.rs:147`](../crates/axonml-autograd/src/inspect.rs#L147)). For the 8-layer network it has 64 notes. There you will see `SigmoidBackward` and `MulBackward` where you might expect a SiLU note, because the `SiLU` layer is computed as `x * sigmoid(x)`.

**Consequences you need to know:**

- **Gradients add up.** Call `zero_grad()` before each `backward()`, or you mix in gradients of earlier batches. Checked: for w = 3 and loss w², the gradient is 6; after two backward passes without clearing it was 12. Leaving out `zero_grad()` in the small program did not crash. The error was almost half as large again. That is worse than a crash, because you may not notice.
- **The notes hold on to memory.** Every intermediate result needed by a rule stays alive until the backward pass. For very deep networks, [gradient checkpointing](perf_knobs.md#73-gradient-checkpointing-) trades time for that memory.
- **Trap: forward without backward.** AxonML also keeps a list of notes per thread and empties it only at the end of `backward()`. A forward pass of the 8-layer network adds 43 entries; after ten passes without `backward()` there were 430. So when you only want predictions, wrap the call in `no_grad` ([10.3](#103-no_grad-and-train-versus-eval-mode)).
- A difference from PyTorch: calling `backward()` twice on the same loss is allowed. It adds the gradient a second time.

**Knobs:** none for the mathematics. For looking inside: set the environment variable `AXONML_PROFILE_BACKWARD=1` to print the slowest operations. The functions `numerical_gradient` and `gradcheck` ([`autograd/backward.rs:176`](../crates/axonml-autograd/src/backward.rs#L176)) compare a gradient with the "just try it" method.

---

## 9. Updating the weights

### 9.1 Gradient descent

The gradient points in the direction in which the loss *rises*. So go the other way:

```text
new weight = old weight - learning rate * gradient
```

**Real life: walking down a hill in fog.** You cannot see the valley, but you can feel the slope under your feet. Take a step downhill, feel again, repeat.

Our small network, learning rate 0.1:

| | Before | Gradient | After |
|---|---|---|---|
| W1, neuron 1 | [1.0, 0.5] | [0.25, 0.5] | [0.975, 0.45] |
| b1, neuron 1 | 0 | 0.25 | -0.025 |
| W2 | [0.5, 2.0] | [1.0, 0.0] | [0.4, 2.0] |
| b2 | 0.25 | 0.5 | 0.2 |

Now run the forward pass again: hidden neuron 1 gives 1×0.975 + 2×0.45 - 0.025 = 1.85, and the output is 1.85×0.4 + 0.2 = **0.94**. It was 1.25, and the target is 1. The loss fell from 0.0625 to 0.0036. That is learning. Everything else in this section is refinement.

In AxonML (`SGD`, [`optim/sgd.rs:67`](../crates/axonml-optim/src/sgd.rs#L67)), continuing the example:

```rust
let mut optimizer = SGD::new(model.parameters(), 0.1);
optimizer.step();
println!("{:?}", model.forward(&x).data().to_vec());   // [0.94]
```

Doing this with batches instead of all the data is called **stochastic gradient descent** (SGD).

### 9.2 Learning rate: the most important knob

The learning rate is the length of the step. Take the simplest loss there is, `(w - 3)²`, whose best answer is 3, and start at w = 0:

| Learning rate | w after steps 1 to 5 | What happens |
|---|---|---|
| 0.001 | 0.006, 0.012, 0.018, 0.024, 0.030 | right direction, hopelessly slow |
| 0.1 | 0.6, 1.08, 1.464, 1.771, 2.017 | works |
| 1.1 | 6.6, -1.32, 8.18, -3.22, 10.5 | jumps over the valley, further out each time: **divergence** |

Measured with the small program (AdamW, everything else equal):

| Learning rate | Error (MAE) | |
|---|---|---|
| 0.00001 | 0.0721 | barely better than answering with the average |
| 0.0001 | 0.0135 | too slow for 40 epochs |
| 0.003 | 0.0017 | the value in section 16 |
| 0.01 | 0.0009 | |
| 0.1 | 0.0006 | best of these for this very small network |
| 1.0 | 0.0125 | unstable: the gradient norm reached 158,879 |

There is no formula for the best value. Try values that differ by a factor of 3 to 10, and pick the largest one that stays stable. Deeper networks usually need smaller ones: the experiment uses 0.001, the common starting point for AdamW.

### 9.3 AdamW

Plain gradient descent uses the same step length for all weights. But some weights get large gradients all the time and others tiny ones. **Adam** gives every weight its own step length by remembering two running averages:

| Memory | What it holds | Effect |
|---|---|---|
| `m` (first moment) | average of recent gradients | **momentum**: keeps going in a steady direction, ignores zig-zag |
| `v` (second moment) | average of recent *squared* gradients | how large gradients usually are for this weight |

```text
m = beta1*m + (1-beta1)*g            v = beta2*v + (1-beta2)*g*g
m_hat = m / (1 - beta1^t)            v_hat = v / (1 - beta2^t)       (t = step number)
weight = weight * (1 - lr*decay)     (the "W" in AdamW: weight decay)
weight = weight - lr * m_hat / (sqrt(v_hat) + eps)
```

**Real life:** `m` is a heavy ball rolling downhill that does not change direction for every pebble. Dividing by `sqrt(v)` is like adjusting your stride to the terrain, separately for each weight.

The second line corrects the start: `m` and `v` begin at zero, so the early averages are too small.

A surprising result: **in the very first step every weight with a non-zero gradient moves by almost exactly the learning rate**, however large or small its gradient. In our small network, with learning rate 0.1 and no decay, W1 goes from [1.0, 0.5] to [0.9, 0.4] and b2 from 0.25 to 0.15, although their gradients were 0.25, 0.5 and 0.5. That is why Adam forgives badly scaled gradients, and also why its first steps can be harmful ([9.4](#94-warmup-and-cosine-schedule)).

Measured with the small program: AdamW reached an error of 0.0017 at learning rate 0.003. Plain SGD at that rate reached 0.0299, and at its better rate of 0.1 still only 0.0084.

**In AxonML:** `AdamW::new(params, lr)` ([`optim/adam.rs:430`](../crates/axonml-optim/src/adam.rs#L430)), the update at [`optim/adam.rs:515`](../crates/axonml-optim/src/adam.rs#L515).

| Knob | AxonML default | Experiment | Meaning |
|---|---|---|---|
| `lr` | you must give it | 0.001 | step length |
| `beta1` | 0.9 | 0.9 | memory of `m`: roughly the last 10 steps |
| `beta2` | 0.999 | 0.99 | memory of `v`: roughly the last 1,000 (default) or 100 steps |
| `eps` | 0.00000001 | same | avoids dividing by zero |
| `weight_decay` | 0.01 | 0.01 on weights, 0 on biases | see [9.5](#95-weight-decay) |

Three things to know. `amsgrad` is accepted and ignored. One `AdamW` has one set of settings for all its parameters. And unlike `Adam`, `AdamW` cannot export its memory, so exact resuming is not possible ([12.3](#123-what-must-be-saved)). For speed, see [optimizers](perf_knobs.md#77-optimizers-).

### 9.4 Warmup and cosine schedule

The best learning rate changes during training. A **schedule** changes it at every step.

- **Warmup:** start tiny and rise to the full rate. The first gradients come from random weights and Adam's averages are still empty, so big early steps go in poor directions. **Real life:** you do not drive off at full speed with a cold engine and a foggy window.
- **Cosine decay:** then fall smoothly to zero. Big steps are good for travelling, small ones for landing. With a constant rate, the weights keep bouncing around the best point.

The experiment's schedule (base 0.001, 500 warmup steps, 125,000 steps in total):

| Step | 1 | 250 | 500 | 31,625 | 62,750 | 93,750 | 125,000 |
|---|---|---|---|---|---|---|---|
| Learning rate | 0.000002 | 0.0005 | 0.001 | 0.000854 | 0.0005 | 0.000148 | 0 |

The same as a picture. The warmup is over before the first epoch ends, so it is too short to see here:

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2563eb, #d97706"}}}}%%
xychart-beta
    title "Learning rate x 1000 after warmup"
    x-axis "epoch" 0 --> 200
    y-axis "learning rate x 1000" 0 --> 1.1
    line [1.0, 0.977, 0.907, 0.797, 0.658, 0.503, 0.348, 0.208, 0.096, 0.025, 0]
```

Measured with the small program: with a constant rate, the validation loss of the *last* epoch was 2.4 times that of the best epoch, because it kept jumping around. With the cosine, the last epoch was also the best one. Removing warmup did not hurt this tiny network at all. Warmup is insurance that matters more for deep networks and high rates.

**In AxonML** ([`optim/lr_scheduler.rs:32`](../crates/axonml-optim/src/lr_scheduler.rs#L32)):

| Scheduler | Behaviour |
|---|---|
| `StepLR`, `MultiStepLR`, `ExponentialLR` | multiply by a factor at fixed moments |
| `CosineAnnealingLR` ([`optim/lr_scheduler.rs:213`](../crates/axonml-optim/src/lr_scheduler.rs#L213)) | cosine from the start value to a minimum |
| `WarmupLR` ([`optim/lr_scheduler.rs:464`](../crates/axonml-optim/src/lr_scheduler.rs#L464)) | linear rise |
| `OneCycleLR` ([`optim/lr_scheduler.rs:389`](../crates/axonml-optim/src/lr_scheduler.rs#L389)) | rise and fall in one |
| `ReduceLROnPlateau` ([`optim/lr_scheduler.rs:280`](../crates/axonml-optim/src/lr_scheduler.rs#L280)) | reduces when a metric stops improving; needs `step_with_metric`, plain `step` does nothing |

There is no built-in "warmup, then cosine". The experiment computes the rate itself and calls `set_lr` before each step ([`exp/train.rs:23`](../experiments/feynman_i_9_18/src/train.rs#L23)):

```rust
fn learning_rate(step: usize, base: f32, warmup: usize, max_steps: usize) -> f32 {
    if step < warmup {
        return base * (step + 1) as f32 / warmup as f32;
    }
    CosineAnnealingLR::with_lr(base, max_steps - warmup, 0.0).get_lr(step + 1 - warmup)
}
```

- **Trap:** `CosineAnnealingLR::step` does not stop at the end. After its planned number of steps the rate **climbs again**; with 10 planned steps it was back at the full rate after 20. `get_lr(step)` does stop at the minimum, which is why the code above uses it.
- **Trap:** `WarmupLR` changes nothing until you call `step` for the first time, so an optimizer step taken before that uses the *full* rate.

**Knobs:** base rate, warmup steps, total steps. Total steps must match the real length of training. If you double the epochs, the schedule must stretch too.

### 9.5 Weight decay

- **What it is:** pull every weight a tiny bit towards zero at each step.
- **Why it helps:** a network with smaller weights is smoother, and smooth functions memorize less. **Real life:** a rubber band on each slider. A slider only stays far from zero if the data keeps pushing it there.
- **How much:** each step multiplies the weight by `1 - lr × decay`. In the experiment at full rate that is `1 - 0.001 × 0.01 = 0.99999`.
- **In AxonML:** `AdamW` has decay 0.01 by default. `Adam` and `SGD` have 0, and there it is added to the gradient, a slightly different method.
- **Why not on biases:** a bias only shifts a neuron's output. Pulling it to zero does not make the function smoother. AxonML has no parameter groups, so the experiment uses two optimizers, one for weights and one for biases ([`exp/train.rs:140`](../experiments/feynman_i_9_18/src/train.rs#L140)).
- **Too high:** the network cannot hold the weights it needs. Measured with the small program: a decay of 10 gave an error of 0.031 instead of 0.0017. Values from 0 to 0.5 made no clear difference.

### 9.6 Gradient clipping

- **What it is:** if the gradient as a whole is longer than a limit, shorten it to that limit and keep its direction. "Length" (the **norm**) is the square root of the sum of all squared gradient values.
- **Why it helps:** one strange batch can produce a gradient 1,000 times larger than normal, and a single such step can ruin hours of training. **Real life:** a speed limiter. You never feel it in normal driving.
- **In AxonML:** `clip_grad_norm(params, max_norm)` ([`optim/optimizer.rs:126`](../crates/axonml-optim/src/optimizer.rs#L126)), called **after** `backward()` and **before** `step()`. It returns the norm before clipping, which is worth logging.
- **In the experiment** the limit was 1.0. The largest norm in the 200-epoch run with seed 1 was 0.494, so the limiter never acted.
- **Too low:** every step is shortened, and learning slows down. **Too high:** no protection.
- **Trap: it hides NaN.** If the gradient of a parameter contains NaN, this function sets that whole gradient to zero and leaves it out of the returned norm. Checked: gradients `[3, 4]` and `[NaN]` returned the norm 5, as if all were well. So also check the *loss* with `is_finite()`, as the experiment does ([`exp/train.rs:227`](../experiments/feynman_i_9_18/src/train.rs#L227)).
- `axonml-train` has a second function with the same name ([`train/trainer.rs:429`](../crates/axonml-train/src/trainer.rs#L429)). It returns NaN in that case and clips nothing. Know which one you import.

More on its cost: [gradient clipping](perf_knobs.md#76-gradient-clipping-).

---

## 10. The training loop

Now all the parts come together.

| Word | Meaning | In the experiment |
|---|---|---|
| **step** | one batch: forward, loss, backward, update | 125,000 |
| **epoch** | one pass over all training rows | 200 epochs of 625 steps |

### 10.1 One step

```mermaid
sequenceDiagram
    participant L as Your loop
    participant D as DataLoader
    participant M as Model
    participant G as Autograd
    participant O as Optimizer
    L->>D: next batch
    D-->>L: x [128, 9] and t [128, 1]
    L->>O: set_lr(schedule at this step)
    L->>O: zero_grad (forget old gradients)
    L->>M: forward(x)
    M->>G: every operation leaves a note
    M-->>L: predictions [128, 1]
    L->>L: loss = mean of squared errors
    L->>G: loss.backward()
    G->>M: gradient stored on every weight
    L->>L: clip_grad_norm
    L->>O: step()
    O->>M: weights replaced by better ones
```

This is the heart of the program in [section 16](#16-a-complete-minimal-program-and-a-glossary):

```rust
for batch in loader.iter() {
    optimizer.set_lr(learning_rate(step, max_steps));
    optimizer.zero_grad();
    let output = model.forward(&Variable::new(batch.data, false)); // forward
    let loss = output.mse_loss(&Variable::new(batch.targets, false)); // loss
    loss.backward(); // backward
    clip_grad_norm(optimizer.parameters(), CLIP); // clip
    optimizer.step(); // update
    loss_sum += loss.data().item()?;
    step += 1;
}
```

**The order matters:**

| Mistake | What happens |
|---|---|
| no `zero_grad` | old gradients are mixed in |
| `zero_grad` between `backward` and `step` | no gradients left: the optimizer skips every weight and nothing is learned |
| clipping after `step` | the step was already taken with the huge gradient |
| `step` before `backward` | this step uses the gradient of the previous batch, or none |

AxonML gives no error for any of these.

### 10.2 The whole loop

```mermaid
flowchart TD
    A["build model, optimizer, scaler<br/>best = infinity"] --> B["new epoch: shuffle train rows"]
    B --> C["one step for every batch (10.1)"]
    C --> X{"loss still a<br/>normal number?"}
    X -- no --> Z["stop: diverged"]
    X -- yes --> D["validate with no_grad"]
    D --> E{"validation loss<br/>better than best?"}
    E -- yes --> F["best = this loss<br/>save checkpoint"]
    E -- no --> G["count one epoch<br/>without progress"]
    F --> H{"out of patience or<br/>last epoch?"}
    G --> H
    H -- no --> B
    H -- yes --> I["load the best checkpoint<br/>score the test rows once"]
```

- **In AxonML:** you write this loop yourself. The library supplies the parts, not a trainer. The experiment's loop is at [`exp/train.rs:205`](../experiments/feynman_i_9_18/src/train.rs#L205).
- **One addition in the experiment:** each batch of 128 rows is cut into one piece per CPU core. Each core runs forward and backward on its own copy of the model, and the gradients are combined, weighted by the number of rows ([`exp/parallel.rs:46`](../experiments/feynman_i_9_18/src/parallel.rs#L46)). The result is the same average gradient, except for tiny rounding differences. An epoch took 2.3 seconds instead of 6.0. Why the library's own parallelism did not achieve this is explained in [the performance guide's example](perf_knobs.md#16-a-real-example-the-feynman-experiment).
- **Knob: number of epochs.** Doubling from 200 to 400 lowered the test error in all three seeds: from 0.0000381 to 0.0000230, from 0.0000419 to 0.0000291, and from 0.0000400 to 0.0000273.

### 10.3 `no_grad`, and train versus eval mode

These two are often confused. They do different things.

| | `no_grad(\|\| ...)` | `model.eval()` / `model.train()` |
|---|---|---|
| Question it answers | "Should operations be recorded for a backward pass?" | "Should layers behave as in training?" |
| Changes the predictions? | no, only memory and time | yes, if the model has layers such as Dropout or BatchNorm |
| Needed for this FFN? | yes, for every validation and prediction | no: Linear and SiLU behave the same in both modes |

- **Dropout** randomly switches off a share of the neurons during training, so that the network cannot rely on any single one. In eval mode it does nothing. In AxonML it is in training mode by default ([`nn/layers/dropout.rs:79`](../crates/axonml-nn/src/layers/dropout.rs#L79)), and `no_grad` does **not** switch it off. If you add Dropout, call `model.eval()` before validating and `model.train()` afterwards. Both need the model to be `mut`.
- **In AxonML** `no_grad` is at [`autograd/no_grad.rs:120`](../crates/axonml-autograd/src/no_grad.rs#L120). `inference_mode` does the same thing.
- **Trap: `no_grad` belongs to one thread.** Inside a `no_grad` block, a new thread still records. Checked. If you spread predictions over several threads, put `no_grad` *inside* each task, as the experiment does ([`exp/model.rs:42`](../experiments/feynman_i_9_18/src/model.rs#L42)).

See also [`no_grad` in the performance guide](perf_knobs.md#71-no_grad--use-it-for-evaluation).

### 10.4 Seeds and reproducibility

A computer's random numbers come from a formula. The same starting value, the **seed**, gives the same sequence. With all seeds fixed you can repeat a run exactly, and a changed result is caused by your change, not by luck.

| Source of randomness | How to fix it in AxonML |
|---|---|
| starting weights, dropout | `init::with_seed(seed, \|\| ...)` or `init::set_seed(seed)` ([`tensor/rng.rs:23`](../crates/axonml-tensor/src/rng.rs#L23)). Applies to the current thread |
| `DataLoader::shuffle(true)` | cannot be fixed. Shuffle row numbers yourself |
| `random_split` | cannot be fixed. Split yourself |
| your own code | `StdRng::seed_from_u64(seed)` from the `rand` crate |
| number of threads | adding gradients in another grouping changes the last digits. The experiment is repeatable for a fixed number of threads |

The experiment uses three separate seeds: for the split, the starting weights and the shuffling. So it can change one and keep the others.

---

## 11. Judging the result

### 11.1 Metrics in real units

The loss is for the optimizer. **Metrics** are for people. First un-scale the predictions, then compare them with the true answers.

A tiny example: true answers `[1, 2, 4]`, predictions `[1.1, 1.8, 4.0]`, so the errors are `[0.1, -0.2, 0.0]`.

```python
import numpy as np
y = np.array([1., 2., 4.]); p = np.array([1.1, 1.8, 4.0]); e = p - y
print((e**2).mean())                                   # MSE   0.0167
print(np.abs(e).mean())                                # MAE   0.1
print((e**2).mean() ** 0.5)                            # RMSE  0.129
print(1 - (e**2).sum() / ((y - y.mean())**2).sum())    # R^2   0.989
print(100 * np.abs(e / y).mean())                      # MAPE  6.67 %
```

| Metric | In words | Watch out |
|---|---|---|
| **MSE** | average squared error | the unit is squared; hard to read |
| **MAE** | average size of an error, in the unit of y | hides rare big errors |
| **RMSE** | like MAE, but big errors count more | RMSE far above MAE means a few large misses |
| **R²** | 1 is perfect, 0 is no better than always answering with the average | looks great early. 0.999 can still be far from good enough |
| **MAPE** | average error in percent | explodes when true values are near zero |

**The experiment's result** (seed 1, 200 epochs, weights of the best epoch, 199):

| | Train | Validation | Test |
|---|---|---|---|
| loss (scaled MSE) | 1.021e-8 | 1.091e-8 | 1.072e-8 |
| MAE | 3.73e-5 | 3.83e-5 | 3.81e-5 |
| RMSE | 6.67e-5 | 7.06e-5 | 7.58e-5 |
| R² | 0.99999971 | 0.99999967 | 0.99999963 |
| MAPE | 0.0126 % | 0.0128 % | 0.0127 % |

(`3.81e-5` means 0.0000381.)

How to read it:

- **Compare with something simple.** Always answering with the average gives an MAE of 0.0945. The network's error is 0.04 percent of that.
- **RMSE is about twice the MAE**, so a few rows are much worse than average. The largest single error on the test rows was 0.0040, about 100 times the average one.
- **The scaled loss makes sense too.** Its square root is 0.000104. One scaled unit is 1.75 units of ln(y), and a small error in ln(y) is a percentage error of y: about 0.018 percent typically. That agrees with the 0.0128 percent average.

**In AxonML:** there are no functions for MAE, RMSE, R² or MAPE. `compute_accuracy` ([`train/trainer.rs:458`](../crates/axonml-train/src/trainer.rs#L458)) is for classification. Use your own, such as the ones in section 16 or [`exp/metrics.rs:20`](../experiments/feynman_i_9_18/src/metrics.rs#L20).

### 11.2 Watching the run

These are real lines from the log:

| Epoch | Learning rate | Train loss | Validation loss | Validation MAE | R² |
|---|---|---|---|---|---|
| 1 | 0.001 | 1.02e-4 | 1.03e-4 | 0.00377 | 0.99787 |
| 2 | 0.0009999 | 3.37e-5 | 3.39e-5 | 0.00241 | 0.99915 |
| 5 | 0.0009989 | 6.57e-6 | 6.75e-6 | 0.00108 | 0.99976 |
| 10 | 0.0009947 | 2.46e-6 | 2.49e-6 | 0.00058 | 0.99996 |
| 25 | 0.000964 | 7.79e-7 | 7.93e-7 | 0.00039 | 0.99997 |
| 50 | 0.000857 | 1.50e-6 | 1.48e-6 | 0.00050 | 0.99996 |
| 100 | 0.000503 | 1.05e-6 | 1.03e-6 | 0.00030 | 0.99999 |
| 150 | 0.000148 | 4.84e-8 | 4.93e-8 | 0.000096 | 0.9999987 |
| 200 | 0 | 1.02e-8 | 1.09e-8 | 0.000038 | 0.9999997 |

Three lessons:

1. **Progress is fast, then slow.** One epoch gives R² = 0.998. The other 199 make the error 100 times smaller.
2. **It is bumpy.** Epoch 50 is worse than epoch 25. The validation loss got worse from one epoch to the next in 91 of 199 cases. Do not panic about one bad epoch.
3. **The learning-rate decay does the polishing.** Between epochs 100 and 200, while the rate fell to zero, the loss fell another 94 times.

### 11.3 Overfitting

**What it is:** the network memorizes the training rows, including their noise, instead of the pattern. **Real life:** a student who learns the answers of old exams by heart and fails on new questions.

**How to see it:** the training loss keeps falling while the validation loss rises.

The gravity experiment does not overfit. It has 80,000 clean rows for 16,993 parameters, and validation MAE is only 1.03 times training MAE. To provoke it, the small program was changed: only 200 training rows, a wider network (128), and every answer disturbed at random by up to about 30 percent.

| Epoch | 75 | 150 | 225 | 300 | 450 | 600 |
|---|---|---|---|---|---|---|
| Train loss | 0.0075 | 0.0021 | 0.0017 | 0.00048 | 0.00016 | 0.00012 |
| Validation loss | 0.036 | 0.041 | 0.046 | 0.050 | 0.054 | 0.054 |

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2563eb, #d97706"}}}}%%
xychart-beta
    title "Validation loss (upper line) and train loss (lower line)"
    x-axis "epoch" [75, 150, 225, 300, 375, 450, 525, 600]
    y-axis "loss" 0 --> 0.06
    line [0.036, 0.041, 0.046, 0.050, 0.053, 0.054, 0.054, 0.054]
    line [0.0075, 0.0021, 0.0017, 0.00048, 0.00025, 0.00016, 0.00013, 0.00012]
```

The best validation loss, 0.028, came at epoch 21. Everything after that made the model worse on new data, although the training loss became 60 times smaller between epochs 75 and 600.

| Situation | Train loss | Validation loss | Do this |
|---|---|---|---|
| **underfitting** | high | high, similar | larger network, more epochs, better learning rate |
| **good** | low | low, similar | done |
| **overfitting** | low | clearly higher, or rising | more data, stop earlier, smaller network, more weight decay, dropout |

### 11.4 Early stopping and the best epoch

- **What it is:** stop when the validation loss has not improved for a number of epochs, the **patience**.
- **Why it helps:** saves time and avoids the overfitting part of the curve.
- **Keep the best weights.** The best epoch is rarely the last one, so save a checkpoint at each new best and use that one at the end.
- **In AxonML:** `EarlyStopping::new(patience)` ([`train/trainer.rs:256`](../crates/axonml-train/src/trainer.rs#L256)). Call `should_stop(validation_loss)` once per epoch. It only counts. It does **not** save or restore weights.
- **Trap:** `.mode("max")`, meant for metrics where higher is better such as R², does not work. It starts with "best = +infinity", so nothing ever counts as an improvement. Checked: with patience 3 and steadily *improving* values it said "stop" on the third call. Give it the negative of your metric in the normal mode instead.
- **Knobs:** patience and `min_delta` (the smallest change that counts, default 0). **Too low** a patience stops during a harmless bump: the seed-1 run had 21 epochs in a row without a new best, and still improved afterwards. **Too high** wastes time. The experiment uses 20 percent of the epochs (40 of 200), and none of its finished runs stopped early.
- With a cosine schedule, much of the improvement comes at the very end, so be generous with patience.

---

## 12. Saving and loading

### 12.1 What it is

Training produces nothing but numbers in memory. A **checkpoint** writes them to a file, so that you can use the model later, in another program, or after a crash.

### 12.2 In AxonML

| Function | Saves | Where |
|---|---|---|
| `save_model(&model, path)` / `load_model(&model, path)` | weights only | [`serialize/lib.rs:131`](../crates/axonml-serialize/src/lib.rs#L131), [`serialize/lib.rs:150`](../crates/axonml-serialize/src/lib.rs#L150) |
| `save_checkpoint(&ckpt, path)` / `load_checkpoint(path)` | a `Checkpoint`: weights, epoch, step, and any text you add with `.config(key, value)` | [`serialize/lib.rs:280`](../crates/axonml-serialize/src/lib.rs#L280), [`serialize/lib.rs:293`](../crates/axonml-serialize/src/lib.rs#L293) |

The file holds **names, shapes and numbers, not the architecture**. To load, first build a model of the same shape, then fill in the numbers. The names are the ones from [section 4.5](#45-stacking-layers), such as `0.weight`.

### 12.3 What must be saved

| Item | Needed for | If you forget it |
|---|---|---|
| weights and biases | predicting | nothing works |
| **the scaler limits** | predicting | the model runs and gives **wrong answers without an error** |
| layer sizes, activation | rebuilding the model | you must guess them |
| epoch, step, validation loss | knowing what the file is | confusion later |
| optimizer memory, random state | continuing a training run exactly | the continued run is slightly different |

**Real life: a recipe in a foreign unit.** The weights are the recipe. The scaler says whether "1" means a gram or a pound.

The experiment stores the layer sizes, the scaler, epoch, step and validation loss as a JSON text inside the checkpoint ([`exp/checkpoint.rs:14`](../experiments/feynman_i_9_18/src/checkpoint.rs#L14)). One file is enough to predict.

- **Trap: `load_model` skips silently.** A parameter with an unknown name or a different shape is left as it was, and you still get `Ok`. It returns how many entries were loaded. Checked: loading a file from a 4-input layer into a 5-input layer returned `Ok(1)`: the bias was loaded and the weights stayed random. Compare the count with what you expect, or copy strictly, as `load()` in section 16 and the experiment ([`exp/checkpoint.rs:38`](../experiments/feynman_i_9_18/src/checkpoint.rs#L38)) do.
- **Limit: no exact resume with AdamW.** A `Checkpoint` has a place for optimizer state ([`serialize/checkpoint.rs:141`](../crates/axonml-serialize/src/checkpoint.rs#L141)), but `AdamW` offers no way to read out or restore its running averages (`Adam` does, [`optim/adam.rs:112`](../crates/axonml-optim/src/adam.rs#L112)). The experiment therefore has no resume function: an interrupted run starts again.
- **Knobs:** the file format follows from the file extension for `save_model` (`.json` for text, otherwise a compact binary; `.safetensors` needs a cargo feature). How often to save: at each new best epoch, and once at the end.

---

## 13. Inference, end to end

**Inference** means using the trained model. There is no loss, no backward pass and no optimizer.

```mermaid
flowchart TD
    A["raw input<br/>9 numbers"] --> B["scale with the<br/>SAVED limits"]
    B --> C["forward pass<br/>inside no_grad"]
    C --> D["un-scale:<br/>min/max back"]
    D --> E["exp:<br/>undo the logarithm"]
    E --> F["answer in<br/>real units"]
```

```rust
let (model, scaler, _epoch) = load()?;
let x = [1.5, 1.5, 1.5, 3.5, 1.5, 3.5, 1.5, 3.5, 1.5];
let input = Tensor::from_vec(scaler.x(&x), &[1, FEATURES])?;  // one row, still two dimensions
let y = scaler.un_y(predict(&model, &input)[0]);
```

`predict` is the forward pass inside `no_grad`. One row still needs the shape `[1, 9]`: the first dimension counts rows, even when there is one.

Here is the experiment's best checkpoint (seed 1, 200 epochs), loaded and asked four questions:

| Question | Prediction | Truth | Error |
|---|---|---|---|
| the middle of the range: all masses and G 1.5, positions 3.5 and 1.5 | 0.281221 | 0.281250 | -0.01 % |
| the first row of the data file | 0.184954 | 0.184957 | -0.002 % |
| same as the first, but mass m1 = 3 (training range: 1 to 2) | 0.5553 | 0.5625 | -1.3 % |
| same, but m1 = 10 | 0.654 | 1.875 | **-65 %** |

In the first question the network's raw output was -0.091164. Un-scaled: `(-0.091164 + 1) / 2 × 3.50290 - 2.86039 = -1.26861`, and `exp(-1.26861) = 0.28122`.

**The last two rows are the most important lesson here.** Outside the range of the training data, the model does not say "I don't know". It returns a confident wrong number. The input scaler makes this easy to detect: m1 = 10 becomes a scaled input of 17, far outside -1 to 1. A careful program checks for that and refuses.

**Checklist for inference:**

1. Same column order as in training.
2. Same scaler, loaded from the checkpoint. Never fit a new one on the new data.
3. Input inside the training range.
4. `no_grad`, and `model.eval()` if the model has dropout or batch normalization.
5. Undo the target scaling.

To try the experiment's model from its folder (this command is from its README):

```bash
cargo run --release -- infer runs/DATE/RUN_ID/best.ckpt 1.5 1.5 1.5 3.5 1.5 3.5 1.5 3.5 1.5
```

---

## 14. All knobs in one place

"Default" is what AxonML does if you say nothing. "None" means that you must choose. The last column links to the performance guide if the knob also affects speed or memory.

### 14.1 Data

| Knob | Role | AxonML default | Experiment | Too low / off | Too high / on | Speed and memory |
|---|---|---|---|---|---|---|
| split sizes | honest checking | none | 80 / 10 / 10 % | small validation set: noisy scores | less data to learn from | |
| split seed | same split every time | not possible with `random_split` | 20261220 | results not comparable | | |
| input scaling | columns of similar size | none, write it yourself | min/max to -1..1 | slow or failed training | | |
| target scaling | errors that mean something | none, write it yourself | ln, then min/max | large answers dominate | | |
| `batch_size` | rows per update | none | 128 | noisy steps, slow per epoch | few updates, may need a higher rate | [cores](perf_knobs.md#62-splitting-one-multiply-across-cores-) |
| `shuffle` | mixes the rows | **off** | own seeded shuffle | lopsided batches | | |
| `drop_last` | drop the smaller last batch | off | off | | loses a few rows per epoch | |
| `num_workers` | load rows in parallel | 0 | 0 | training may wait for data | any non-zero value acts the same | [workers](perf_knobs.md#81-workers--available--off-by-default) |
| background queue | prepare the next batch early | none on the CPU | 4 batches, own code | training may wait | more memory | [prefetching](perf_knobs.md#82-prefetching-) |

### 14.2 Model

| Knob | Role | AxonML default | Experiment | Too low | Too high | Speed and memory |
|---|---|---|---|---|---|---|
| width | neurons per layer | none | 48 | underfits | slow, may overfit | [matrix multiply](perf_knobs.md#61-which-library-does-the-matrix-multiply-) |
| depth | number of hidden layers | none | 8 | underfits | slow, harder to train | [checkpointing](perf_knobs.md#73-gradient-checkpointing-) |
| activation | bends the function | none | SiLU | none at all: only a flat function | | [element operations](perf_knobs.md#64-parallel-element-by-element-operations--only-some) |
| bias | shifts each neuron | on | on | slightly less flexible | | |
| initialization | starting weights | He-uniform, zero bias | He-normal, zero bias | signal fades | signal explodes | |
| init seed | repeatable start | random each run | 1 | | | |
| dropout | fights overfitting | not present unless added (p = 0.5) | not used | | underfits | |

### 14.3 Learning

| Knob | Role | AxonML default | Experiment | Too low | Too high | Speed and memory |
|---|---|---|---|---|---|---|
| loss | what "good" means | none | MSE | | | |
| optimizer | how weights are moved | none | AdamW | | | [optimizers](perf_knobs.md#77-optimizers-) |
| **learning rate** | step length | none | 0.001 | hardly learns | jumps, diverges, NaN | |
| warmup steps | gentle start | none | 500 | risky first steps | wastes time at low rates | |
| decay | gentle landing | none (constant) | cosine to 0 | keeps bouncing at the end | rate reaches 0 too early | |
| `beta1` | memory of direction | 0.9 | 0.9 | noisy path | slow to turn | |
| `beta2` | memory of gradient size | 0.999 | 0.99 | nervous step lengths | slow to adapt | |
| `eps` | no division by zero | 1e-8 | 1e-8 | | tiny gradients are ignored | |
| weight decay | smaller weights | 0.01 in AdamW, 0 in Adam and SGD | 0.01, not on biases | may overfit | underfits | |
| clip norm | limit on the gradient | none, call it yourself | 1.0 (never reached) | every step is shortened | no protection | [clipping](perf_knobs.md#76-gradient-clipping-) |
| epochs | passes over the data | none | 200 or 400 | not finished | time wasted, may overfit | |
| patience | when to give up | none | 20 % of the epochs | stops at a bump | wastes time | [early stopping](perf_knobs.md#78-early-stopping-) |

### 14.4 Running

| Knob | Role | AxonML default | Experiment | Effect | Speed and memory |
|---|---|---|---|---|---|
| `--release` | optimized build | off | on | same mathematics, far faster | [release build](perf_knobs.md#51-release-vs-debug-build--when-you-ask-for-release) |
| `no_grad` | do not record | recording is on | on for all evaluation | without it, memory grows | [`no_grad`](perf_knobs.md#71-no_grad--use-it-for-evaluation) |
| threads | CPU cores used | all | all | changes the last digits | [thread pools](perf_knobs.md#63-two-thread-pools-) |
| splitting the batch over cores | several cores per step | none | own code | same gradient, less time | [data parallelism](perf_knobs.md#121-data-parallel-ddp) |
| evaluation batch | rows per prediction call | none | 2,048 | no effect on results; larger needs more memory | |
| GPU | run on a graphics card | off | not used | | [the GPU](perf_knobs.md#9-the-gpu) |

**If you only tune three things,** take the learning rate, the number of epochs, and the size of the network, in that order. **Change one knob at a time**, and look at the validation score, never at the test score.

---

## 15. When things go wrong

| Symptom | Likely cause | What to do |
|---|---|---|
| loss is NaN from the start | NaN or infinity in the data; logarithm of zero or of a negative number | check the data ([5.1](#51-loading-and-checking)) |
| loss becomes NaN or shoots up later | learning rate too high | divide it by 3 to 10, add warmup, clip gradients |
| loss does not move at all | learning rate far too low; `zero_grad` in the wrong place; weights all start at zero | print gradient norms; check the order in [10.1](#101-one-step) |
| loss gets stuck, and predictions are all nearly the average | wrong target shape `[N]` instead of `[N, 1]`; a dead network | print both shapes before the loss ([7](#7-loss)) |
| loss falls, but very slowly | rate too low, unscaled inputs, too few steps | raise the rate, scale, smaller batch |
| loss jumps up and down | rate too high, batch too small, no shuffling | lower the rate, larger batch, shuffle |
| train good, validation bad | overfitting | more data, earlier stop, smaller network, more weight decay |
| train and validation both bad | underfitting | larger network, longer training |
| validation good, real use bad | leakage; new data outside the training range | check the split ([5.2](#52-splitting-train-validation-test)); check the input range ([13](#13-inference-end-to-end)) |
| predictions off by a factor or a shift | wrong scaler, or un-scaling forgotten | load the scaler from the checkpoint |
| the loaded model behaves like a random one | `load_model` skipped parameters | check the returned count ([12.3](#123-what-must-be-saved)) |
| memory grows with every prediction | forward passes without `no_grad` | wrap them ([10.3](#103-no_grad-and-train-versus-eval-mode)) |
| validation score changes when repeated | dropout still active | `model.eval()` |
| two runs differ although seeded | `DataLoader::shuffle(true)` or `random_split` | shuffle and split with your own seeded generator |
| rate rises again at the end | `CosineAnnealingLR::step` called beyond its planned length | use `get_lr`, or fix the total |
| training is very slow | debug build | `--release`, then [what to do first](perf_knobs.md#4-if-you-only-read-one-section) |

**The best first test for a new network: overfit a handful of rows on purpose.** Take 10 rows and train for a few hundred steps. The loss must go to almost zero. If it does not, there is a bug, and no amount of data or tuning will help.

**A built-in helper:** `TrainingMonitor` ([`optim/health.rs:180`](../crates/axonml-optim/src/health.rs#L180)) watches the loss, the gradient norms and the learning rate that you give it at each step (`record_step`), and raises alerts for NaN, exploding or vanishing gradients, and divergence.

---

## 16. A complete minimal program, and a glossary

### 16.1 The program

It makes its own data with the gravity formula, trains a small network, saves the best epoch, loads it again, and predicts. It uses every concept above.

`Cargo.toml` (put the project folder next to the `AxonML` folder, or adapt the paths; Rust 1.85 or newer):

```toml
[package]
name = "tiny-gravity"
version = "0.1.0"
edition = "2024"

[workspace]   # keeps this project separate from AxonML's own workspace

[dependencies]
axonml-tensor    = { path = "../AxonML/crates/axonml-tensor" }
axonml-autograd  = { path = "../AxonML/crates/axonml-autograd" }
axonml-nn        = { path = "../AxonML/crates/axonml-nn" }
axonml-optim     = { path = "../AxonML/crates/axonml-optim" }
axonml-data      = { path = "../AxonML/crates/axonml-data" }
axonml-serialize = { path = "../AxonML/crates/axonml-serialize" }
axonml-train     = { path = "../AxonML/crates/axonml-train" }
rand = "0.8"
serde = { version = "1", features = ["derive"] }
serde_json = { version = "1", features = ["float_roundtrip"] }

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
```

`src/main.rs`:

```rust
// A complete AxonML regression program: data -> training -> checkpoint -> inference.
use axonml_autograd::{Variable, no_grad};
use axonml_data::{DataLoader, SubsetDataset, TensorDataset};
use axonml_nn::{Linear, Module, Sequential, SiLU, init};
use axonml_optim::{AdamW, CosineAnnealingLR, Optimizer, clip_grad_norm};
use axonml_serialize::{Checkpoint, StateDict, load_checkpoint, save_checkpoint};
use axonml_tensor::Tensor;
use axonml_train::EarlyStopping;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};

const FEATURES: usize = 9;
const WIDTH: usize = 32;
const HIDDEN_LAYERS: usize = 2;
const BATCH: usize = 64;
const EPOCHS: usize = 40;
const LR: f32 = 3e-3;
const WARMUP: usize = 100;
const CLIP: f32 = 1.0;
const PATIENCE: usize = 8;
const CHECKPOINT: &str = "tiny_gravity.ckpt";

type Row = ([f64; FEATURES], f64);
type Res<T> = Result<T, Box<dyn std::error::Error>>;

// ---------- 1. data ----------

/// Newton's gravity: y = G*m1*m2 / distance^2.
fn gravity(x: &[f64; FEATURES]) -> f64 {
    let d2 = (x[4] - x[3]).powi(2) + (x[6] - x[5]).powi(2) + (x[8] - x[7]).powi(2);
    x[2] * x[0] * x[1] / d2
}

fn make_rows(n: usize, seed: u64) -> Vec<Row> {
    let mut rng = StdRng::seed_from_u64(seed);
    let low = [1.0, 1.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0];
    (0..n)
        .map(|_| {
            let x = low.map(|l| rng.gen_range(l..l + 1.0));
            (x, gravity(&x))
        })
        .collect()
}

// ---------- 2. scaling ----------

/// Inputs: min/max to [-1, 1]. Target: natural log, then min/max to [-1, 1].
#[derive(Clone, Serialize, Deserialize)]
struct Scaler {
    x_min: Vec<f64>,
    x_max: Vec<f64>,
    y_min: f64, // of ln(y)
    y_max: f64, // of ln(y)
}

impl Scaler {
    fn fit(rows: &[Row]) -> Self {
        let lo = |v: &mut dyn Iterator<Item = f64>| v.fold(f64::INFINITY, f64::min);
        let hi = |v: &mut dyn Iterator<Item = f64>| v.fold(f64::NEG_INFINITY, f64::max);
        let column = |c: usize| rows.iter().map(move |r| r.0[c]);
        Self {
            x_min: (0..FEATURES).map(|c| lo(&mut column(c))).collect(),
            x_max: (0..FEATURES).map(|c| hi(&mut column(c))).collect(),
            y_min: lo(&mut rows.iter().map(|r| r.1.ln())),
            y_max: hi(&mut rows.iter().map(|r| r.1.ln())),
        }
    }
    fn x(&self, x: &[f64]) -> Vec<f32> {
        (0..FEATURES)
            .map(|c| (2.0 * (x[c] - self.x_min[c]) / (self.x_max[c] - self.x_min[c]) - 1.0) as f32)
            .collect()
    }
    fn y(&self, y: f64) -> f32 {
        (2.0 * (y.ln() - self.y_min) / (self.y_max - self.y_min) - 1.0) as f32
    }
    fn un_y(&self, s: f32) -> f64 {
        ((f64::from(s) + 1.0) * 0.5 * (self.y_max - self.y_min) + self.y_min).exp()
    }
}

/// Scaled tensors: x is [n, 9], y is [n, 1]. The two shapes must agree with the model output.
fn tensors(rows: &[Row], s: &Scaler) -> Res<(Tensor<f32>, Tensor<f32>)> {
    let x: Vec<f32> = rows.iter().flat_map(|r| s.x(&r.0)).collect();
    let y: Vec<f32> = rows.iter().map(|r| s.y(r.1)).collect();
    Ok((
        Tensor::from_vec(x, &[rows.len(), FEATURES])?,
        Tensor::from_vec(y, &[rows.len(), 1])?,
    ))
}

// ---------- 3. model ----------

fn build_model(seed: u64) -> Sequential {
    init::with_seed(seed, || {
        // std sqrt(2/fan_in) before an activation, sqrt(1/fan_in) for the output layer
        let layer = |fan_in: usize, fan_out: usize, gain: f32| {
            let std = (gain / fan_in as f32).sqrt();
            let weight = init::normal(&[fan_out, fan_in], 0.0, std);
            Linear::from_weights(weight, Some(init::zeros(&[fan_out])))
        };
        let mut model = Sequential::new();
        let mut fan_in = FEATURES;
        for _ in 0..HIDDEN_LAYERS {
            model.push(layer(fan_in, WIDTH, 2.0));
            model.push(SiLU);
            fan_in = WIDTH;
        }
        model.push(layer(fan_in, 1, 1.0));
        model
    })
}

fn predict(model: &Sequential, x: &Tensor<f32>) -> Vec<f32> {
    no_grad(|| model.forward(&Variable::new(x.clone(), false)).data().to_vec())
}

// ---------- 4. learning-rate schedule and metrics ----------

fn learning_rate(step: usize, max_steps: usize) -> f32 {
    if step < WARMUP {
        return LR * (step + 1) as f32 / WARMUP as f32;
    }
    CosineAnnealingLR::with_lr(LR, max_steps - WARMUP, 0.0).get_lr(step + 1 - WARMUP)
}

fn mse(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(p, t)| (p - t).powi(2)).sum::<f32>() / a.len() as f32
}

/// (MAE, RMSE, R^2, MAPE %) in the original units of y.
fn metrics(scaled: &[f32], rows: &[Row], s: &Scaler) -> (f64, f64, f64, f64) {
    let n = rows.len() as f64;
    let mean = rows.iter().map(|r| r.1).sum::<f64>() / n;
    let (mut abs, mut sq, mut tot, mut pct) = (0.0, 0.0, 0.0, 0.0);
    for (&p, (_, y)) in scaled.iter().zip(rows) {
        let e = s.un_y(p) - y;
        abs += e.abs();
        sq += e * e;
        tot += (y - mean).powi(2);
        pct += (e / y).abs();
    }
    (abs / n, (sq / n).sqrt(), 1.0 - sq / tot, 100.0 * pct / n)
}

// ---------- 5. save and load ----------

fn save(model: &Sequential, scaler: &Scaler, epoch: usize) -> Res<()> {
    let ckpt = Checkpoint::builder()
        .model_state(StateDict::from_module(model))
        .config("scaler", &serde_json::to_string(scaler)?)
        .epoch(epoch)
        .build();
    Ok(save_checkpoint(&ckpt, CHECKPOINT)?)
}

fn load() -> Res<(Sequential, Scaler, usize)> {
    let ckpt = load_checkpoint(CHECKPOINT)?;
    let scaler: Scaler = serde_json::from_str(&ckpt.config["scaler"])?;
    let model = build_model(0); // right shape, wrong numbers: overwritten below
    for (name, param) in model.named_parameters() {
        let entry = ckpt.model_state.get(&name).ok_or(format!("missing {name}"))?;
        let tensor = entry.data.to_tensor()?;
        assert_eq!(tensor.shape(), param.shape(), "{name}: wrong shape");
        param.update_data(tensor);
    }
    let epoch = ckpt.epoch();
    Ok((model, scaler, epoch))
}

fn main() -> Res<()> {
    // Data: 8,000 / 1,000 / 1,000 rows. The rows are already random, so slicing is a fair split.
    let rows = make_rows(10_000, 7);
    let (train, rest) = rows.split_at(8_000);
    let (val, test) = rest.split_at(1_000);
    let scaler = Scaler::fit(train); // training rows only
    let (train_x, train_y) = tensors(train, &scaler)?;
    let (val_x, val_y) = tensors(val, &scaler)?;
    let dataset = TensorDataset::new(train_x, train_y);

    // Model and optimizer
    let model = build_model(1);
    println!("parameters: {}", model.num_parameters());
    let mut optimizer = AdamW::new(model.parameters(), LR); // betas (0.9, 0.999), decay 0.01
    let steps_per_epoch = train.len().div_ceil(BATCH);
    let max_steps = EPOCHS * steps_per_epoch;
    println!("steps: {steps_per_epoch} per epoch, {max_steps} in total");

    // Training
    let mut stopper = EarlyStopping::new(PATIENCE);
    let mut best = f32::INFINITY;
    let mut step = 0;
    for epoch in 1..=EPOCHS {
        // DataLoader's own .shuffle(true) cannot be seeded, so shuffle the row numbers here.
        let mut order: Vec<usize> = (0..train.len()).collect();
        order.shuffle(&mut StdRng::seed_from_u64(1_000 + epoch as u64));
        let loader = DataLoader::new(SubsetDataset::new(dataset.clone(), order), BATCH);

        let mut loss_sum = 0.0;
        for batch in loader.iter() {
            optimizer.set_lr(learning_rate(step, max_steps));
            optimizer.zero_grad();
            let output = model.forward(&Variable::new(batch.data, false)); // forward
            let loss = output.mse_loss(&Variable::new(batch.targets, false)); // loss
            loss.backward(); // backward
            clip_grad_norm(optimizer.parameters(), CLIP); // clip
            optimizer.step(); // update
            loss_sum += loss.data().item()?;
            step += 1;
        }

        let val_mse = mse(&predict(&model, &val_x), &val_y.to_vec());
        if val_mse < best {
            best = val_mse;
            save(&model, &scaler, epoch)?;
        }
        if epoch == 1 || epoch % 5 == 0 {
            let train_mse = loss_sum / steps_per_epoch as f32;
            println!("epoch {epoch:>2}  train {train_mse:.2e}  val {val_mse:.2e}  lr {:.2e}", optimizer.get_lr());
        }
        if stopper.should_stop(val_mse) {
            println!("early stop at epoch {epoch}");
            break;
        }
    }

    // Test, once, with the best checkpoint read back from disk
    let (model, scaler, epoch) = load()?;
    let (test_x, _) = tensors(test, &scaler)?;
    let (mae, rmse, r2, mape) = metrics(&predict(&model, &test_x), test, &scaler);
    println!("best epoch {epoch}: test MAE {mae:.2e}  RMSE {rmse:.2e}  R^2 {r2:.6}  MAPE {mape:.3}%");

    // Inference on one new row
    let x = [1.5, 1.5, 1.5, 3.5, 1.5, 3.5, 1.5, 3.5, 1.5];
    let input = Tensor::from_vec(scaler.x(&x), &[1, FEATURES])?;
    let y = scaler.un_y(predict(&model, &input)[0]);
    println!("predicted {y:.5}, true {:.5}", gravity(&x));
    Ok(())
}
```

Run it with `cargo run --release`. This is the real output, after about 3 seconds:

```text
parameters: 1409
steps: 125 per epoch, 5000 in total
epoch  1  train 5.58e-2  val 3.36e-3  lr 3.00e-3
epoch  5  train 4.40e-4  val 3.79e-4  lr 2.92e-3
epoch 10  train 1.51e-4  val 1.44e-4  lr 2.61e-3
epoch 15  train 8.24e-5  val 8.56e-5  lr 2.13e-3
epoch 20  train 5.64e-5  val 5.97e-5  lr 1.55e-3
epoch 25  train 4.27e-5  val 4.64e-5  lr 9.59e-4
epoch 30  train 3.53e-5  val 3.93e-5  lr 4.56e-4
epoch 35  train 3.16e-5  val 3.66e-5  lr 1.19e-4
epoch 40  train 3.06e-5  val 3.57e-5  lr 0.00e0
best epoch 40: test MAE 1.70e-3  RMSE 2.66e-3  R^2 0.999554  MAPE 0.597%
predicted 0.28301, true 0.28125
```

The numbers repeat from run to run on the same machine, because every random choice is seeded.

**How to read the result.** 1,409 parameters and 8,000 rows give an average error of 0.6 percent. The experiment uses 12 times as many parameters, 10 times as many rows and 25 times as many steps, and gets 0.013 percent.

**Differences from the experiment**, to keep it short: one optimizer, so biases decay too; default `beta2` of 0.999; one CPU thread does the training loop; no check of the data, because the program makes it itself.

**Things to try.** Change one constant at a time and compare the last lines:

| Change | What you should see |
|---|---|
| `LR` to `1e-5` | hardly any learning |
| `LR` to `1.0` | wild losses at first, a poor result |
| `LR` to `1e-2` | better than the original: tuning pays |
| remove the `model.push(SiLU)` line | error about 5 times larger |
| `WIDTH` to 4 | underfitting |
| `BATCH` to 8 | better, but 8 times as many steps |
| in `main`, let `x[0]` be 10.0 | a confident wrong prediction |

### 16.2 Glossary

| Word | Meaning | Section |
|---|---|---|
| **activation** | the simple curve applied to each number between two linear layers | [4.4](#44-activation) |
| **autograd** | the part that records operations and computes gradients | [8.4](#84-how-axonml-records-and-replays) |
| **backward pass** | computing the gradient of the loss for every weight | [8](#8-backward-pass) |
| **batch** | the rows processed together in one step | [5.4](#54-batches-shuffling-dataset-and-dataloader) |
| **bias** | the constant a neuron adds | [4.2](#42-neuron) |
| **broadcasting** | automatic repetition of a smaller tensor to fit a larger one | [4.1](#41-tensor) |
| **checkpoint** | a file with the weights and everything needed to use them | [12](#12-saving-and-loading) |
| **clipping** | limiting the length of the gradient | [9.6](#96-gradient-clipping) |
| **convergence, divergence** | the loss settles down, or grows out of control | [9.2](#92-learning-rate-the-most-important-knob) |
| **epoch** | one pass over all training rows | [10](#10-the-training-loop) |
| **feature** | one input column | [5.1](#51-loading-and-checking) |
| **forward pass** | computing predictions from inputs | [6](#6-forward-pass) |
| **gradient** | how fast the loss changes when a weight changes | [8.1](#81-the-question-it-answers) |
| **hidden layer** | a layer between input and output | [4.5](#45-stacking-layers) |
| **inference** | using a trained model | [13](#13-inference-end-to-end) |
| **leakage** | validation or test information reaching the training | [5.2](#52-splitting-train-validation-test) |
| **learning rate** | the length of an update step | [9.2](#92-learning-rate-the-most-important-knob) |
| **loss** | one number for "how wrong" | [7](#7-loss) |
| **norm** | the length of a list of numbers: square root of the sum of squares | [9.6](#96-gradient-clipping) |
| **optimizer** | the rule that turns gradients into new weights | [9](#9-updating-the-weights) |
| **overfitting, underfitting** | memorizing instead of learning; too simple to learn | [11.3](#113-overfitting) |
| **parameter, weight** | an adjustable number inside the network | [1](#1-the-one-idea-of-an-ffn) |
| **patience** | epochs without improvement before stopping | [11.4](#114-early-stopping-and-the-best-epoch) |
| **scaler** | the limits used to bring columns to a common range | [5.3](#53-scaling) |
| **schedule** | the plan for changing the learning rate | [9.4](#94-warmup-and-cosine-schedule) |
| **seed** | the starting value of a random sequence | [10.4](#104-seeds-and-reproducibility) |
| **step** | one update of the weights | [10](#10-the-training-loop) |
| **target** | the correct answer for a row | [5.1](#51-loading-and-checking) |
| **tensor** | a block of numbers with a shape | [4.1](#41-tensor) |
| **validation, test** | rows for choosing; rows for the final score | [5.2](#52-splitting-train-validation-test) |
| **weight decay** | a small constant pull of the weights towards zero | [9.5](#95-weight-decay) |

**Where to go next:** the experiment's source in `experiments/feynman_i_9_18/src/` is this tutorial at full size, in the same order: `data.rs`, `model.rs`, `parallel.rs`, `train.rs`, `metrics.rs`, `checkpoint.rs`. When your model is right but slow, continue with [the performance guide](perf_knobs.md#4-if-you-only-read-one-section).
