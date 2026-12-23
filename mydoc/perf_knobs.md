# AxonML performance knobs, explained for a Python programmer

New to neural networks? Read the companion [feed-forward network tutorial](dl_tutorial.md) first: it introduces the ideas this document tunes.

This document lists the things in AxonML that change how fast it runs or how much memory it uses. For each one it says what the idea is, why someone added it, what the default is, how to change it, and whether it actually does anything today.

**How to trust this document.** Everything here was read from the source code. Very little was timed; where there is a measured number, it says so. Statements marked *(inferred)* follow from reading the code but were never run. Code moves, so treat line references as "look around here".

## Contents

1. [The one idea behind all of it](#1-the-one-idea-behind-all-of-it)
2. [Words you need, translated to Python](#2-words-you-need-translated-to-python)
3. [The big picture](#3-the-big-picture)
4. [If you only read one section](#4-if-you-only-read-one-section)
5. [Building the program](#5-building-the-program)
6. [Doing math on the CPU](#6-doing-math-on-the-cpu)
7. [Training: memory and gradients](#7-training-memory-and-gradients)
8. [Feeding data](#8-feeding-data)
9. [The GPU](#9-the-gpu)
10. [Large language models](#10-large-language-models)
11. [Making the model smaller](#11-making-the-model-smaller)
12. [Using many devices](#12-using-many-devices)
13. [Graph optimizers and measuring tools](#13-graph-optimizers-and-measuring-tools)
14. [All switches and defaults on one page](#14-all-switches-and-defaults-on-one-page)
15. [Slow spots, traps and things that do nothing](#15-slow-spots-traps-and-things-that-do-nothing)
16. [A real example: the Feynman experiment](#16-a-real-example-the-feynman-experiment)

---

## 1. The one idea behind all of it

Think of a restaurant kitchen. Dinner is late for only a few reasons:

| Kitchen | Computer | Typical fix |
|---|---|---|
| Chopping takes long | **Compute**: too much arithmetic | more cooks (threads, GPU), better knives (optimized math code) |
| Walking to the fridge again and again | **Memory movement**: copying data around | keep ingredients on the counter (cache, views, no copies) |
| Counter is full | **Memory size**: it does not fit | cook in batches, throw away what you can make again |
| Cooks standing idle, waiting | **Waiting**: one step blocks another | prep the next dish while this one cooks (prefetch) |
| Writing the order down 10 times | **Overhead**: bookkeeping around the real work | combine steps (fusion) |

Every knob below attacks one of these five. A knob often **trades** one for another. For example, checkpointing uses less counter space but chops some vegetables twice.

---

## 2. Words you need, translated to Python

| Rust / ML word | Python picture |
|---|---|
| **crate** | a package (`numpy`, `torch`) |
| **cargo** | `pip` plus the compiler |
| **compile / build** | Rust is turned into machine code *before* it runs. Python has no such step |
| **cargo feature** | an optional extra, like `pip install package[gpu]`, chosen at build time |
| **environment variable** | `os.environ["NAME"]`, read while the program runs |
| **constant** | a number written in the code. To change it you edit and rebuild |
| **builder method** | `DataLoader(...).num_workers(4)`, like a keyword argument |
| **tensor** | a NumPy array |
| **view** | NumPy slicing: a new "window" on the same data, no copy |
| **contiguous** | the numbers sit next to each other in memory in reading order (`arr.flags.c_contiguous`) |
| **thread** | a worker inside your program. Unlike Python (GIL), Rust threads really run at the same time |
| **rayon** | a library that splits a loop across CPU cores |
| **SIMD** | one CPU instruction that does 4, 8 or 16 numbers at once |
| **autograd** | records what you computed so gradients can be calculated |
| **kernel** | one small program that runs on the GPU |

**Complexity in plain words.** "O(n)" means: double the input, double the work. "O(n²)" means: double the input, four times the work. "O(n³)": eight times.

```python
for i in range(n): ...                    # O(n)
for i in range(n):
    for j in range(n): ...                # O(n^2)
```

Multiplying an `m×k` matrix by a `k×n` matrix costs `m × n × k` multiply-adds. This document calls that number **flops** (the code uses the same name).

**Status labels** used everywhere below:

| Label | Meaning |
|---|---|
| ✅ **On** | happens by default, you do nothing |
| 🔧 **Opt-in** | works, but you must switch it on or call it |
| 📦 **Unused** | the code exists, but nothing in AxonML calls it |
| ⚠️ **Broken or misleading** | looks like a knob, but does nothing or misbehaves |

---

## 3. The big picture

### 3.1 The layers

```mermaid
flowchart TD
    A["Your program"] --> B["axonml-nn / axonml-llm<br/>layers and models"]
    B --> C["axonml-autograd<br/>records operations, computes gradients"]
    C --> D["axonml-tensor<br/>the arrays and their operations"]
    D --> E["axonml-core backends<br/>the code that does the arithmetic"]
    E --> F["CPU: rayon + matrixmultiply"]
    E --> G["GPU: CUDA, wgpu, Vulkan, Metal"]
    A --> H["axonml-data<br/>loads batches"]
    A --> I["axonml-optim<br/>updates the weights"]
    H --> D
    I --> D
```

A knob lives on one of these layers. Lower layers decide *how fast one operation is*. Higher layers decide *how many operations you do at all*. The second kind usually matters more.

### 3.2 One training step, and where the knobs sit

```mermaid
flowchart TD
    S1["1. Load a batch<br/>knobs: num_workers, prefetch"] --> S2["2. Forward pass<br/>knobs: threads, fused ops, AMP, checkpointing"]
    S2 --> S3["3. Compute the loss"]
    S3 --> S4["4. Backward pass<br/>knobs: skip unused gradients, profiler"]
    S4 --> S5["5. Clip gradients<br/>knob: max_norm"]
    S5 --> S6["6. Optimizer updates weights<br/>knobs: Adam vs AdamW, fused GPU step"]
    S6 --> S1
```

---

## 4. If you only read one section

For **training a small model on a CPU**:

1. **Build in release mode** (`cargo run --release`). This is the most important switch.
2. Threads are used automatically, but small models may not benefit. Try `MATMUL_NUM_THREADS=1` and time it.
3. Use `no_grad` for evaluation and inference.
4. Do **not** turn on AMP (mixed precision) on a CPU: it only adds work.
5. Do not expect speed from the JIT, fusion, profiler or lazy tensors. Nothing in the training path uses them.

For **running a language model**: use the KV cache and a GPU build. For **training something too big for memory**: use layer checkpointing (`AXONML_CKPT_LAYERS=1`) or LoRA.

---

## 5. Building the program

### 5.1 Release vs debug build ✅ (when you ask for release)

- **Core idea:** let the compiler spend more time now so the program spends less time later.
- **Real life:** a rough draft versus an edited final copy.
- **Where:** `Cargo.toml` at the repository root.

| Profile | When used | Settings |
|---|---|---|
| `release` | `--release` | `opt-level = 3`, `lto = "thin"`, `codegen-units = 1` |
| `dev` | plain `cargo run` / `cargo test` | `opt-level = 1` |
| `bench` | `cargo bench` | `lto = "thin"`, `codegen-units = 1` |

The three settings:

- **`opt-level`** (0 to 3): how hard the compiler tries to make fast code.
- **`lto` (link-time optimization)**: lets the compiler optimize *across* packages, for example paste a small function from `axonml-core` directly into the loop in `axonml-tensor`.
- **`codegen-units = 1`**: compile each crate as one piece instead of several parallel pieces. The compiler sees more and optimizes better. The price is slower builds.

**Trap:** these settings belong to the *top-level project being built*. If your own project depends on AxonML from outside this repository, AxonML's profile is ignored and you must copy these lines into your `Cargo.toml`.

### 5.2 Cargo features 🔧

| Feature | Default | What it turns on |
|---|---|---|
| `std` (core, tensor) | **on** | multi-threading with rayon, threaded matrix multiply |
| `cuda` | off | NVIDIA GPU support |
| `cudnn` | off | NVIDIA's convolution library |
| `wgpu`, `vulkan`, `metal` | off | other GPU interfaces |
| `nccl` | off | GPU-to-GPU communication |

Without `std`, every "parallel" loop silently becomes a normal loop (`axonml-core/src/par.rs`). That exists so the library can run on tiny devices.

### 5.3 CPU-specific instructions (not set)

The compiler is **not** told which CPU you have (`.cargo/config.toml` sets no `rustflags`, so no `target-cpu=native`). Rust loops are therefore compiled for a basic x86-64 CPU. The matrix multiply library is the exception: it detects your CPU while running and picks AVX2/FMA code when available.

---

## 6. Doing math on the CPU

### 6.1 Which library does the matrix multiply ✅

Matrix multiplication is where most of a neural network's time goes. AxonML uses the Rust package **`matrixmultiply`**. It does **not** use OpenBLAS or Intel MKL, so `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` have no effect here.

`matrixmultiply` cuts big matrices into small tiles that fit in the CPU's fast cache, and uses SIMD on each tile.

- **Real life:** instead of running to the fridge for one egg at a time, bring a tray of eggs to the counter and use them all.

### 6.2 Splitting one multiply across cores ✅

- **Core idea:** several cooks each take some rows of the result.
- **Why a threshold:** handing out work takes time. For a tiny job, explaining it to four cooks takes longer than doing it yourself.
- **Where:** `axonml-core/src/backends/cpu.rs`, function `matmul_f32`. The numbers are constants.

```mermaid
flowchart TD
    A["matmul of (m x k) by (k x n)"] --> B{"m == 1 and n >= 512<br/>and k >= 256?"}
    B -- yes --> C["split the output COLUMNS<br/>across threads"]
    B -- no --> D{"m > 1 and m*n*k >= 262144?"}
    D -- yes --> E["split the output ROWS into bands,<br/>one matrixmultiply call per band"]
    D -- no --> F["one matrixmultiply call"]
```

In Python terms:

```python
if m == 1 and n >= 512 and k >= 256:
    parallel_over_columns()
elif m > 1 and m * n * k >= 2**18:      # 262,144
    parallel_over_rows()
else:
    single_call()
```

**Worked example.** A batch of 128 rows through a 48→48 layer: `128 × 48 × 48 = 294,912`, which is above 262,144, so it is split. The same batch through a 9→48 layer: `128 × 48 × 9 = 55,296`, so it is not.

The threshold is a general guess. In the [Feynman experiment](#16-a-real-example-the-feynman-experiment), crossing it did not help a small model.

### 6.3 Two thread pools 🔧

| Variable | Controls | Value when unset |
|---|---|---|
| `RAYON_NUM_THREADS` | AxonML's own parallel loops | all logical CPUs |
| `MATMUL_NUM_THREADS` | threads *inside* `matrixmultiply` | number of physical cores, at most 4 |

`matrixmultiply` also has its own size rule: it uses more than one thread only when `(m*k + k*n) / 16384 >= 2`.

Because both pools can work at once, a very large multiply may have more threads than cores *(inferred, not measured)*. Trying `MATMUL_NUM_THREADS=1` is a cheap experiment.

Put them in front of the command that starts your program:

```bash
RAYON_NUM_THREADS=4 MATMUL_NUM_THREADS=1 ./your_program
```

### 6.4 Parallel element-by-element operations ✅ (only some)

A constant `PARALLEL_THRESHOLD = 4096` says: arrays with at least 4,096 numbers are processed in parallel.

| Parallel above 4,096 | Always one core |
|---|---|
| `relu`, `sigmoid`, `tanh`, `exp`, `ln`, `sqrt` | tensor `+`, `-`, `*`, `/` |
| add or multiply by a single number, negate | `softmax`, `gelu`, `leaky_relu`, `elu`, `clamp` |
| `sum`, `max`, `min`, `mean`, `argmax` over everything | `sum_dim`, `mean_dim`, `argmax_dim` |
| several fused kernels (next section) | comparisons, transpose, dot |

The surprise is the first row on the right. The CPU backend *has* parallel add and multiply, but the tensor operators do not call them.

### 6.5 Fused kernels ✅

- **Core idea:** do several small operations in one trip over the data.
- **Real life:** wash, peel and chop each carrot once, instead of washing all, then peeling all, then chopping all.
- **Python picture:**

```python
# not fused: three passes, two temporary arrays
a = x * x
b = a.mean()
y = x / np.sqrt(b)

# fused: one function, fewer temporaries
y = rms_norm(x)
```

AxonML has hand-written versions of operations language models use often: `rms_norm`, `layer_norm_tokenwise`, `gelu_tanh`, `swiglu`, `softmax_causal_scaled`, `repeat_kv` and a few "add in place" helpers (`axonml-tensor/src/tensor.rs`). Some of them run in parallel on CPU; `softmax_causal_scaled` and `repeat_kv` run on one core.

Complexity is unchanged (still one visit per number). What improves is the *constant*: fewer passes and fewer temporary arrays.

### 6.6 Views: not copying data ✅

- **Core idea:** `reshape`, `transpose`, `permute`, `squeeze` and `slice` can return a new "window" on the same numbers.
- **Cost:** O(number of dimensions) instead of O(number of elements).
- **Real life:** turning a chessboard to look from the other side, instead of moving every piece.

```mermaid
flowchart TD
    A["shared data buffer: 1 2 3 4 5 6"] --> B["tensor x<br/>shape 2x3, reads row by row"]
    A --> C["x.transpose<br/>shape 3x2, reads column by column<br/>NOT contiguous"]
```

The catch: the next operation may need the numbers in order. Then AxonML must make a real copy, and on this path the copy is slow (see [15.1](#151-slow-spots-in-the-everyday-path)).

### 6.7 Fast path and slow path for add and multiply ✅

```mermaid
flowchart TD
    A["a + b"] --> B{"same shape and<br/>both contiguous?"}
    B -- yes --> C["fast: one flat loop"]
    B -- no --> D["slow: for every element, work out<br/>its position again (allocates memory each time)"]
```

Both are O(n), but the slow one does far more work per element. You take the slow path whenever you **broadcast**, such as adding a bias of shape `[48]` to an output of shape `[128, 48]`.

### 6.8 SIMD

There is **no hand-written SIMD** in AxonML. CPU SIMD comes from `matrixmultiply` and from whatever the compiler vectorizes on its own. Some comments in `axonml-quant/src/bitnet.rs` describe AVX-VNNI kernels; no such code exists there.

### 6.9 No CPU memory pool

Every CPU operation asks the operating system for a new array. There is an `Allocator` interface (`axonml-core/src/allocator.rs`) 📦 that looks like the place for a pool, but it only reports how much memory is free and nothing allocates through it. Memory pooling exists only for CUDA.

---

## 7. Training: memory and gradients

### 7.1 `no_grad` 🔧 (use it for evaluation)

- **Core idea:** if you will never ask for gradients, do not record anything.
- **Python:** the same as `with torch.no_grad():`.
- **Default:** recording is **on**.
- **Saves:** all the intermediate arrays kept for the backward pass.

```rust
let predictions = no_grad(|| model.forward(&inputs));
```

**Trap:** forward passes with recording on and no `backward()` keep piling up memory, because the recorded graph is only cleared at the end of `backward()`. Measured on an 8-layer network: each forward pass added 43 entries, `no_grad` added none, and `backward()` cleared them.

`inference_mode` exists too. It behaves exactly like `no_grad`; the extra optimizations its comment mentions do not exist ⚠️.

### 7.2 Skipping gradients nobody needs ✅

In `x @ W`, the input data `x` does not need a gradient. AxonML checks this and skips that whole matrix multiply in the backward pass (`axonml-autograd/src/functions/linalg.rs`). It roughly halves the backward work of that step.

### 7.3 Gradient checkpointing 🔧

- **Core idea:** keep only a few intermediate results, and recompute the others when needed.
- **Real life:** on a long hike you do not photograph every step. You note a few landmarks and walk a short stretch again if you need detail.
- **Cost:** memory goes from O(layers) to as low as O(√layers) *if* you choose about √layers segments. Time goes up by roughly one extra forward pass.

```mermaid
flowchart TD
    subgraph N["normal: keep everything"]
      direction LR
      n1["layer 1 saved"] --> n2["layer 2 saved"] --> n3["layer 3 saved"] --> n4["layer 4 saved"]
    end
    subgraph C["checkpointed: keep segment inputs only"]
      direction LR
      c1["input of segment 1 saved"] --> c2["layers 1-2 forgotten"] --> c3["input of segment 2 saved"] --> c4["layers 3-4 forgotten"]
    end
    N --> C
    C --> R["backward: recompute one segment,<br/>use it, throw it away, move to the previous one"]
```

Functions: `checkpoint`, `checkpoint_with_params`, `checkpoint_sequential`, `suggest_segments` in `axonml-autograd/src/checkpoint.rs`. For language models the easy switch is [`AXONML_CKPT_LAYERS=1`](#103-layer-checkpointing-).

**Three traps** ⚠️:

1. If the input does not require a gradient (normal for raw data), `checkpoint` records nothing, so the layers inside get **no gradients**.
2. `suggest_segments` returns `0` to mean "not needed", but `checkpoint_sequential(..., 0, ...)` then runs **no layers** and returns the input.
3. `checkpoint_with_params` uses a fixed random seed of 0, so dropout may not repeat identically on recomputation.

### 7.4 Automatic mixed precision (AMP) 🔧 ⚠️ on CPU

- **Core idea:** use 16-bit numbers (f16) instead of 32-bit where precision is not critical. On hardware built for it, that is about half the memory and much faster math.
- **What AxonML does:** only `matmul` is affected. Inputs are rounded to f16 and **stored back as f32**.
- **Result on CPU:** no memory saved, no speed gained, two extra copying passes. Do not use it there.
- **Default:** off. Switch: `autocast(DType::F16, || ...)`.
- The data type argument is ignored: asking for F32 still rounds to f16 ⚠️. `AutocastPolicy` is declared but nothing reads it 📦.

### 7.5 Gradient scaler 📦

f16 cannot hold very small numbers, so tiny gradients become zero. A **scaler** multiplies the loss by a big number first and divides the gradients afterwards. AxonML has `GradScaler` (scale 65536, growth 2.0, backoff 0.5, interval 2000) in `axonml-optim/src/grad_scaler.rs`, but nothing uses it, and its `scale_loss` takes a plain number rather than a graph variable.

### 7.6 Gradient clipping 🔧

- **Core idea:** if the gradient is huge, shrink it so one bad batch cannot wreck the model. It is mainly about **stability**, not speed. Cost O(number of parameters).
- **Use:** `clip_grad_norm` in `axonml-optim/src/optimizer.rs`.
- ⚠️ **The command-line trainer's clipping does nothing.** It computes the clipped values and throws them away (`axonml-cli/src/commands/train.rs`, function `clip_gradients`).

### 7.7 Optimizers ✅

| Optimizer | CPU behaviour | Notable default |
|---|---|---|
| `Adam` | parallel loop | weight decay 0.0 |
| `AdamW` | **one core** | weight decay 0.01 |
| `SGD` | built from tensor operations, several temporaries | momentum 0 |

All are O(number of parameters) per step. On CPU, `Adam` and `AdamW` copy the gradient, weights and both running averages out of the tensors and back on every step. `AdamW` accepts `amsgrad` and silently ignores it ⚠️.

`zero_grad()` is very cheap (it just drops the gradient), but you must call it.

### 7.8 Early stopping 🔧

The simplest speed-up: stop when the validation loss stops improving. `EarlyStopping` is in `axonml-train/src/trainer.rs`.

---

## 8. Feeding data

### 8.1 Workers ✅ available, 🔧 off by default

- **Core idea:** prepare several samples at once.
- **Default:** `num_workers = 0` (one at a time).
- **What the number does:** only "zero or not zero" matters. Any non-zero value uses the shared rayon pool. `num_workers(2)` and `num_workers(16)` behave the same ⚠️.
- For small in-memory data, parallel loading may cost more than it saves *(inferred)*.

Other defaults: `shuffle = false`, `drop_last = false`.

### 8.2 Prefetching 🔧

- **Core idea:** prepare the next batch while the model is busy with this one.
- **Real life:** a second cook chops the next order while the first one is at the stove.

```mermaid
sequenceDiagram
    participant L as Loader thread
    participant Q as Queue (holds 2)
    participant M as Model
    L->>Q: batch 1
    L->>Q: batch 2
    M->>Q: take batch 1
    L->>Q: batch 3
    Note over M: trains on batch 1 while<br/>the loader keeps working
    M->>Q: take batch 2
```

The only built-in version is `prefetch_to_gpu` (queue size 2, a constant). It is used only by tests 📦. The normal `iter()` loads each batch while training waits. The command-line trainer accepts a worker count and does not pass it on ⚠️.

---

## 9. The GPU

**Core idea:** a CPU is a few very skilled cooks. A GPU is thousands of simple ones. It wins when there is a lot of identical work, and loses time whenever ingredients must be carried between the two kitchens.

```mermaid
flowchart TD
    C["CPU memory"] -- "upload: slow" --> G["GPU memory"]
    G --> K["GPU kernels: very fast"]
    K --> G
    G -- "download: slow, and the CPU waits" --> C
```

Almost every GPU knob either makes kernels faster or avoids one of those two slow arrows.

### 9.1 Turning it on 🔧

The GPU is **off in a default build**. It needs the `cuda` cargo feature and an NVIDIA card:

```bash
cargo build --release -p axonml --features cuda
```

A comment in `.cargo/config.toml` says CUDA is on by default. It is not ⚠️. Only the first GPU (number 0) is used by this backend.

### 9.2 Automatic offload ✅ (in a `cuda` build)

Even if your tensors live on the CPU, big jobs are sent to the GPU and the result is brought back.

| Operation | Sent to the GPU when |
|---|---|
| matrix multiply (f32) | `m × n × k >= 4,000,000` |
| convolution (`groups = 1`) | at least 500,000 flops |

There is no switch. The thresholds exist because for small jobs the two trips cost more than the math saved. Example: `128 × 48 × 48 = 294,912` stays on the CPU.

### 9.3 The memory pool 🔧

- **Core idea:** asking the GPU driver for memory is slow, so keep used blocks and hand them out again.
- **Real life:** wash and reuse the pots instead of buying new ones.

```mermaid
flowchart TD
    A["need a GPU array"] --> B{"AXONML_POOL_SAFE is 0?"}
    B -- "no (default)" --> C["ask CUDA's own allocator<br/>and fill with zeros"]
    B -- yes --> D{"free block of the<br/>right size cached?"}
    D -- yes --> E["reuse it"]
    D -- no --> F["allocate a new one"]
```

- By default **AxonML's own cache is bypassed** (safety first). `AXONML_POOL_SAFE=0` turns it on.
- Sizes are rounded up (to a multiple of 64 up to 256, else the next power of two), so a block can be up to about twice what you asked for.
- CUDA's allocator is allowed to keep up to 80% of the card's memory for reuse. This number is fixed.

### 9.4 What a `cuda` build does for you ✅

| Technique | Plain idea |
|---|---|
| Kernels loaded at start-up | no compile pause in the middle of training |
| One stream, no per-operation events | less bookkeeping; work is queued without waiting |
| Transposed matrices passed as a flag | the math library reads them sideways, no copy |
| Batched matmul | one launch for a whole stack of matrices |
| Convolution as one big matmul (im2col) | rearrange patches into a table, then one multiply. Fast, but needs a large temporary buffer |
| Direct depthwise convolution | skips that buffer. `AXONML_NO_DIRECT_DEPTHWISE=1` switches back |
| Fused attention | never stores the T×T score table. A code comment states a 2,048-token limit; the code has none |
| Fused language-model ops | RMSNorm, RoPE, SwiGLU and similar, one launch each |
| Fused Adam / AdamW | one launch per weight tensor, updated in place |

Related switches:

| Switch | Effect | Default |
|---|---|---|
| `AXONML_TF32` | matmul in TF32, a shorter number format the hardware runs faster (the code comment says about 1.7×). Slightly less precise | off |
| `AXONML_NORM_GRAD=composed` | use the slower, unfused gradient for RMSNorm | fused |
| `cudnn` cargo feature | use NVIDIA's tuned convolutions first | off |

For `AXONML_TF32`, setting the variable to **any** value turns it on, even `0`. The same is true of `AXONML_NO_DIRECT_DEPTHWISE`.

### 9.5 Where the GPU build is slow ⚠️

| What you call | What happens |
|---|---|
| `max`, `min`, `prod`, `argmax`, `argmin` | the program stops with an error (panic): the code reads GPU memory as if it were CPU memory |
| `sum` of a long 1-D array | one GPU thread does all of it |
| AvgPool2d backward | runs on the CPU, although a GPU kernel exists |
| gradient clipping | waits on or downloads each parameter |
| reading a small slice back | copies the whole underlying buffer first |
| general `broadcast_to` | builds an index list on the CPU and uploads it |

### 9.6 Runtime kernel fusion (NVRTC) 📦

Turns a chain like `x*2`, then `tanh`, then `+1` into one custom GPU kernel, compiled while the program runs and then cached. It is the GPU version of "wash, peel and chop in one go". Only the JIT package can trigger it, and only tests do.

### 9.7 Written but never called 📦

Quantized matrix-vector kernels (Q4, Q5, Q6, Q8, BitNet, 1-bit), ternary weights, fake quantization for training, graph capture and replay, one-launch-for-many-tensors plans, fused Q4 projection kernels, FlashAttention-style decode kernels, and the GPU gradient clipper.

### 9.8 Sub-bit weights (`axonml-subbit`) 📦

- **Core idea:** instead of storing weights, store a small **codebook** of common patterns and, for every 8 weights, only the number of the closest pattern.
- **Real life:** ordering "set menu 12" instead of listing eight dishes.
- **Trade:** the arithmetic is the same, but much less data moves. Index size is 8 bits (or 32 bits in some paths) per group of `dim` weights: about 1 to 4 bits per weight for `dim = 8` *(inferred from the types)*.

No other package in this repository uses it. Its switches:

| Variable | Default | Meaning |
|---|---|---|
| `AXONML_TF32` | off | rebuild dense tiles on the GPU and use the math library |
| `AXONML_FP4`, `AXONML_FP4_BWD` | off | 4-bit float math on the newest NVIDIA cards, forward and backward. *(inferred)* crashes on other cards |
| `AXONML_VQ_WARP_ROWS` | 4 | small batches up to this size use a different kernel (a doc comment says 16) |
| `SUBBIT_TILED_WARP_W` | 16 | tuning of that kernel, 1 to 16 |
| `PRG_SUBBIT_NO_SMEM` | cache on | disables keeping the codebook in on-chip memory |
| `PRG_SUBBIT_RC` | on (`0` disables) | alternative kernel layout |
| `PRG_SUBBIT_F16_CB` | off | 16-bit codebook on chip, slightly different results |
| `PRG_SUBBIT_COLS`, `PRG_SUBBIT_MLP4`, `PRG_SUBBIT_SSD_V4` | off | experimental kernel variants |
| `AXONML_NH_MOE_DEDUP_SYNC` | off | extra waiting, for debugging |

### 9.9 Other GPU interfaces (wgpu, Vulkan, Metal) 📦

Each has a backend file, but **tensors cannot be moved to them**, so normal model code never uses them.

- **wgpu:** says it caches compiled shaders; it compiles a new one every time ⚠️.
- **Vulkan:** waits after every operation, and *(inferred)* probably stops working after about 100 operations.
- **Metal:** caching works; only add and ReLU are implemented.

---

## 10. Large language models

A language model writes one token (word piece) at a time. Most knobs here avoid redoing work.

### 10.1 KV cache 🔧

- **Core idea:** remember what you already computed for earlier tokens.
- **Real life:** to continue a letter you do not re-type the whole letter before adding each word.
- **Cost:** without a cache, step `t` costs O(t²) in attention, so writing T tokens costs O(T³). With a cache, step `t` costs O(t) and T tokens cost O(T²).
- **Price:** memory. `layers × 2 × batch × kv_heads × tokens × head_dim × 4` bytes.

```mermaid
flowchart TD
    subgraph W["without cache"]
      direction LR
      a1["step 3: process tokens 1,2,3"] --> a2["step 4: process tokens 1,2,3,4"] --> a3["step 5: process 1,2,3,4,5"]
    end
    subgraph K["with cache"]
      direction LR
      b1["step 3: process token 3"] --> b2["step 4: process token 4<br/>read 1-3 from cache"] --> b3["step 5: process token 5<br/>read 1-4 from cache"]
    end
    W --> K
```

LLaMA, Qwen3, Mistral and Phi support it (`axonml-llm/src/attention.rs`); `LLaMA::generate` is the only built-in generation loop that drives it. **GPT-2 has no working cache** ⚠️: `forward_with_past` recomputes everything.

Each step the cache is rebuilt by joining old and new data, so the whole history is copied every token.

### 10.2 Attention tricks

"Attention" compares every token with every other token, so it is O(N²) in the text length N. These tricks mostly reduce **memory**, not time.

| Trick | Plain idea | Status |
|---|---|---|
| Fused causal softmax | scale, mask and softmax in one operation, no separate mask array | ✅ LLaMA, Qwen3 |
| Fused GPU attention | never write down the big N×N table | ✅ on GPU for `axonml-nn` attention without a custom mask |
| FlashAttention struct | process the table in blocks of 64; extra memory O(N) instead of O(N²) | 📦 no model calls it; CPU loops, no gradients |
| Grouped-query attention | several query heads share one key/value head, so the cache is smaller | ✅ by model configuration |
| Sliding window (Mistral) | only look at the last W tokens (default 4096): O(N×W) | ✅ ⚠️ see below |
| "Parallel attention" (Phi) | a model design, default on. Nothing runs in parallel because of it | ✅ |

Warnings from reading the code *(inferred, not run)*:

- **Mistral's window mask** mixes two ways of counting positions. Once text is longer than about twice the window, every position would be masked, producing invalid numbers.
- **Mistral's cache keeps growing** even though only the window is used.
- **Qwen3 grouped-query attention**, on CPU as well as GPU, returns a result with no gradient link, so training would not update two of its weight matrices.

### 10.3 Layer checkpointing 🔧

```bash
AXONML_CKPT_LAYERS=1 ./your_program
```

The value must be exactly `1`. It applies [checkpointing](#73-gradient-checkpointing-) to each layer of LLaMA and Qwen3 during training without a cache. Each layer's *input* is still kept, so memory still grows with the number of layers, only much more slowly. LLaMA's generic `Module::forward` does not use it.

### 10.4 LoRA 🔧

- **Core idea:** freeze the big model and train two small matrices beside each layer.
- **Real life:** instead of rewriting a textbook, you add sticky notes.
- **Cost:** trainable numbers go from `in × out` to `r × (in + out)`. For `in = out = 4096` and `r = 8`: 16,777,216 becomes 65,536.
- **Calls:** `attach_lora`, `freeze_base`, and `merge_lora` to fold the notes into the book afterwards (removes two extra multiplies). Used only by the example programs.

### 10.5 Other

- **Weight tying** (`tie_lm_head`, Qwen3): input and output tables share one copy. Nothing calls it 📦.
- **Generation settings** (`axonml-llm/src/generation.rs`): `max_new_tokens 50`, `temperature 1.0`, `top_k` and `top_p` off, `num_beams 1`. These shape *what* is written; the `TextGenerator` that reads them is 📦. Beam search there reruns the full text for every beam, without a cache.

---

## 11. Making the model smaller

**Quantization** stores weights with fewer bits.

- **Real life:** writing prices rounded to the nearest rupee or dollar instead of to the paisa or cent.
- **Trade:** smaller and sometimes faster, slightly less accurate.

Weights are grouped in blocks of 32 that share a scale factor.

| Format | Bits per weight | Note |
|---|---|---|
| F32 | 32 | normal |
| F16 | 16 | default for GGUF export |
| Q8_0 | 8.5 | |
| Q5_1 / Q5_0 | 6 / 5.5 | |
| Q4_1 / Q4_0 | 5 / 4.5 | |
| BitNet ternary (I2_S) | 2 | weights are only -1, 0, +1 |
| Q1_0 | about 1.1 | only the sign, plus one scale per 128 |

**What really saves memory today:**

| Item | Reality |
|---|---|
| GGUF export with `AXONML_GGUF_QUANT=q8_0` | ✅ works: the file is about half the F16 size (default is F16) |
| Loading a GGUF into Qwen3 | converts everything back to F32: smaller file, **no** memory saving |
| `quantize` command-line tool | ⚠️ converts back to F32 before saving: not smaller, only less accurate. Its `benchmark` prints **simulated** timings. Calibration options are ignored |
| `export --quantize / --precision` | ⚠️ ignored by the ONNX and TFLite exporters, which still report a size reduction |
| `QuantizedLinear`, BitNet, Q1_0 kernels | 📦 used only by examples or tests. *(from reading)* `QuantizedLinear` can crash or give wrong results when the input size is not a multiple of 32 |
| Calibration (finding good rounding ranges) | 📦 computed, never used by quantization |

The variable is read inside the library function `export_qwen3_to_gguf`. No program in this repository calls it, so it applies to programs you write.

---

## 12. Using many devices

All of this is a **library only** 📦: no training loop or command in AxonML uses it.

### 12.1 Data parallel (DDP)

- **Core idea:** each device trains on different data, then they average their gradients so all copies stay identical.
- **Real life:** four students solve different exercises and then agree on one set of notes.

```mermaid
flowchart TD
    D["batch split in parts"] --> A["device 1: gradients"]
    D --> B["device 2: gradients"]
    A --> R["all-reduce: average the gradients"]
    B --> R
    R --> U["every device applies the same update"]
```

You must call `sync_gradients` yourself. It sends one message **per parameter**.

**Gradient bucketing** packs many small gradients into one big message (default 25,000,000 numbers), like posting one parcel instead of 100 letters. The class exists, but DDP does not use it ⚠️. DDP's `broadcast_buffers` and `gradient_as_bucket_view` options are never read ⚠️.

### 12.2 Sharded (FSDP) and pipeline

| Item | Intended idea | Reality |
|---|---|---|
| FSDP | each device keeps only a slice of the weights | ⚠️ the full weights are kept too, so no memory is saved *(inferred)*; CPU offload and mixed precision options are never read |
| Pipeline | device 1 runs the first layers, device 2 the next, like an assembly line | forward pass only, run one after another |
| `ring_all_reduce` | pass data around in a circle | ⚠️ it is a plain all-reduce |
| NCCL | NVIDIA's fast GPU communication | behind the `nccl` feature; copies data through CPU memory on every call |

There is **no gradient compression**.

---

## 13. Graph optimizers and measuring tools

### 13.1 Graph optimizers 📦

The idea behind all three: look at many operations **before** running them, and rearrange them. Like planning your whole shopping trip instead of going to the shop once per item.

| Tool | Idea | State |
|---|---|---|
| **Lazy tensors** (`axonml-tensor/src/lazy.rs`) | write down operations, simplify, then run | simplifies `x*1`, `x+0`, `exp(log(x))`; does not fuse; unused |
| **JIT** (`axonml-jit`) | compile a graph into faster code | several passes exist; strength reduction is empty; native CPU code is off by default and appears unfinished *(inferred)* |
| **Fusion** (`axonml-fusion`) | combine neighbouring operations | ⚠️ the optimizer changes nothing that runs; its "speedup" figures are fixed constants |

GPU-side runtime fusion (`fused_chain.rs`) is separate and described in [section 9](#9-the-gpu).

### 13.2 Measuring

| Tool | How | Note |
|---|---|---|
| `AXONML_PROFILE_BACKWARD=1` | prints the 15 slowest backward operations | ✅ the most useful one. **Any** value turns it on, even `0` |
| `axonml-profile` | manual `start` / `stop` timers, memory notes, reports, Chrome trace | 📦 measures only what you tell it to |
| `axonml-train/src/benchmark.rs` | warm-up, latency, throughput helpers | 🔧 memory figures are rough guesses |
| `axonml bench` command | | ⚠️ the model benchmark does **not run your model**; `--device` is ignored |

```bash
AXONML_PROFILE_BACKWARD=1 ./your_program
```

---

## 14. All switches and defaults on one page

### 14.1 Environment variables

### CPU, training and models

| Variable | Default when unset | Effect |
|---|---|---|
| `RAYON_NUM_THREADS` | all logical CPUs | size of the main thread pool |
| `MATMUL_NUM_THREADS` | physical cores, max 4 | threads inside matrix multiply |
| `AXONML_PROFILE_BACKWARD` | off | print backward timings |
| `AXONML_CKPT_LAYERS` | off (must be `1`) | per-layer checkpointing for LLaMA and Qwen3 |
| `AXONML_GGUF_QUANT` | F16 | `q8_0` exports smaller weights |

### GPU environment variables

| Variable | Default when unset | Effect |
|---|---|---|
| `AXONML_POOL_SAFE` | on; only `0` turns it off | `0` enables AxonML's GPU memory cache |
| `AXONML_TF32` | off (any value enables) | faster, less precise GPU matmul |
| `AXONML_NO_DIRECT_DEPTHWISE` | off (any value enables) | old depthwise convolution path |
| `AXONML_NORM_GRAD` | fused; `composed` changes it | unfused RMSNorm gradient |
| `AXONML_FP4`, `AXONML_FP4_BWD`, `AXONML_VQ_WARP_ROWS`, `AXONML_NH_MOE_DEDUP_SYNC`, `SUBBIT_TILED_WARP_W`, `PRG_SUBBIT_*` | see [9.8](#98-sub-bit-weights-axonml-subbit-) | sub-bit package only |

### 14.2 Numbers written in the code (edit and rebuild to change)

| Constant | Value | Meaning |
|---|---|---|
| parallel threshold for element operations | 4,096 elements | below it, one core |
| parallel threshold for matmul | 262,144 flops | below it, one call |
| single-row matmul parallel rule | `n >= 512` and `k >= 256` | |
| CPU matmul offload to CUDA | 4,000,000 flops | only in a `cuda` build |
| CPU convolution offload to CUDA | 500,000 flops | only in a `cuda` build |
| CUDA memory kept for reuse | 80% of the card | |
| prefetch queue | 2 batches | |
| FlashAttention block size | 64, used only above 128 tokens | |
| DDP bucket size | 25,000,000 elements | unused by DDP |

### 14.3 Options you set in your program

| Option | Default |
|---|---|
| gradient recording (`no_grad` turns it off) | on |
| AMP autocast | off |
| `DataLoader` `num_workers` / `shuffle` / `drop_last` | 0 / false / false |
| `Adam` betas, eps, weight decay | (0.9, 0.999), 1e-8, 0.0 |
| `AdamW` weight decay | 0.01 |
| `GradScaler` initial scale | 65536 |
| `TrainingConfig` | 10 epochs, batch 32, lr 0.001, no clipping ⚠️ no library code reads any of these fields |

---

## 15. Slow spots, traps and things that do nothing

### 15.1 Slow spots in the everyday path

Found by reading the code. **None of these was profiled**, so their real impact is unknown.

1. **Every `Linear` layer copies its weight matrix the slow way.** It transposes the weight (a view), and the multiply then needs it in order. The copy works out each element's position one at a time and allocates a small list for each element. A 4096×4096 layer would do that about 16.7 million times per forward pass. (`axonml-nn/src/layers/linear.rs`, `axonml-tensor/src/tensor.rs` `copy_data_to`) Measured later on 4 cores, forward pass only: batch 128 at width 48 took 0.138 ms against 0.051 ms without the copy, and at width 1024 62.8 ms against 6.0 ms.
2. **Broadcasting does the same per-element work.** Every bias addition takes this path.
3. Tensor `+ - * /` use one core.
4. `AdamW` uses one core. In a later measurement it was still about as fast as the parallel `Adam`, so this is not a priority.
5. Many operations copy their input before working on it.
6. In a GPU build, `max` and `argmax` panic, and AvgPool2d backward and gradient clipping go back to the CPU ([9.5](#95-where-the-gpu-build-is-slow-)).

### 15.2 Looks useful, but is not

| Item | Problem |
|---|---|
| CLI gradient clipping | computed, then discarded |
| CLI `num_workers`, `mixed_precision` | logged, not applied |
| `gradient_accumulation_steps` | never read |
| AMP on CPU | slower, saves nothing |
| `num_workers(n)` | only zero or non-zero matters |
| CLI `bench` model benchmark | does not run the model |
| CLI `quantize` | output is not smaller |
| Fusion optimizer | changes nothing that runs |
| FSDP | no memory saving |

---

## 16. A real example: the Feynman experiment

A small network (9 inputs, 8 layers of 48, 1 output, 16,993 numbers) trained on 80,000 rows with batch 128, on a machine with 4 cores. Time per epoch, **measured**:

| Setup | Time per epoch | Cores busy |
|---|---|---|
| 1 thread | 6.0 s | |
| 4 threads, library's own parallelism | 6.1 s | 1.28 |
| 4 threads, **batch split between cores by the experiment's own code** | 2.3 s | 3.41 |

The lesson in kitchen terms: asking four cooks to chop **one** onion together does not help. Giving each cook **their own** quarter of the orders does.

- The hidden layers do cross the matmul threshold ([6.2](#62-splitting-one-multiply-across-cores-)), but the pieces are so small that handing them out costs about as much as it saves.
- The fix was to split the **batch**: each core runs forward and backward on 32 rows, and the gradients are then averaged. It is [data parallelism](#121-data-parallel-ddp) on one machine. This code is in `experiments/feynman_i_9_18/`, not in the library.

**Rule of thumb:** first find out where the time goes, then turn one knob, then measure again.
