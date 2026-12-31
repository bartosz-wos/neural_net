# TODO

Short working list. Read this first; `EXPANSION_QUEUE.md` is long and only needed for history.

## Gradient correctness

`tests/test_core_gradients.cpp` checks every parameter and input gradient of the core
layers by finite differences, using `check_gradients()` in `utils/gradient_check.h`.
To cover another layer, add one `check_layer(...)` line.

Fixed on 2026-12-31: GELU's tail derivative, BatchNorm1D in eval mode, LSTM (and so
BiLSTM) cell-state gradient, GRU sequence mode.

### Needs a decision (changes behaviour, so not fixed)

- **Overwrite or accumulate?** `Dense`, `Conv2D`, `LayerNorm`, `RMSNorm` and attention
  add to their gradients on each `backward()`. `Embedding`, `BatchNorm1D`, `SimpleRNN`,
  `LSTM` and `GRU` overwrite them, so gradient accumulation silently drops batches.
- **`GRU::forward` does not train.** After the single-step `forward()`, `backward()`
  returns zero for every gradient. Only `forward_sequence()` trains, and `Model` calls
  `forward()`.
- **`MaxPool1D` / `AvgPool1D` output length.** `seq_out = (L + k - 1) / stride` creates
  windows past the end of the input: max pooling returns -1e100 there, average returns 0.
- **`Conv2D::update_weights`** clears `grad_weights` but not `grad_bias`. Harmless if the
  caller uses `zero_grad()`.
- **`Embedding::backward`** returns a tensor shaped like its output, not its input.

### Known failure

- `test_neural_ode` fails at line 561: ODERNN's `dense1.W` gradient disagrees with finite
  differences. It failed the same way before the 2026-12-31 fixes. Not diagnosed.

### Not checked yet

- Layers outside the core set. Start with the recurrent ones (`mogrifier_lstm`,
  `xlstm`, `min_lstm`, `tree_lstm`), which could share the LSTM and GRU mistakes.
- Private GELU derivatives in `axial_attention`, `moba`, `gqa`, `aft`, `gau` and others:
  compare each with its forward beyond |x| = 4.

## Next

Settle the decisions above, then profile matrix multiplication (`core/tensor.cpp`).
