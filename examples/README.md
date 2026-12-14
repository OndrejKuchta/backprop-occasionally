# Anticipated Feedback on FineWeb

[AnticipatedFeedback.py](AnticipatedFeedback.py) trains two small language models from the same initial weights on the same text. One uses ordinary backpropagation (BP). The other uses a learned gradient nine steps out of ten (AF). Watch how the decoder improves and how far the language model trails or leads BP.

## Try it on a CPU

From the repository root, use a Python virtual environment and run both commands with the same settings except for the feedback interval.

```sh
python -m pip install -r requirements.txt
python examples/AnticipatedFeedback.py --demo
python examples/AnticipatedFeedback.py --demo --anchor-every 40
```

Each demo runs 50 steps on generated sentences with a tiny byte vocabulary. It uses the same decoder, anchor and replay code as the FineWeb example. No data download, GPU or login is needed. Look for the first `exact` and `replay` rows in the output. With the default K = 10 they appear at steps 10 and 11. With K = 40 they appear at steps 40 and 41. Replay lets the decoder learn again from a saved example between exact measurements. The losses here only illustrate how training works. They cannot be compared with the FineWeb scores below.

## Run on one GPU

Use a Mac with Apple silicon or a machine with CUDA-enabled PyTorch. From the `examples/` directory, install PyTorch and NumPy, download one public [FineWeb training shard](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/tree/889765ea1f903759787add96995d81171b632d0c), then run the file.

```sh
python -m pip install torch numpy
curl -fL --retry 3 -o fineweb_train_000001.bin https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/889765ea1f903759787add96995d81171b632d0c/fineweb_train_000001.bin
python AnticipatedFeedback.py
```

The expected SHA-256 is `771fa4a99b9fe0946ffb6e848b4ba5c6a9b0fe87860ebf03bc2c1c7e45f8178e`. The 191 MiB shard contains 100 million tokens already encoded with GPT-2 byte-pair encoding. Training needs no separate tokenizer, login or network access. To turn IDs back into text, use [tiktoken](https://github.com/openai/tiktoken) with `get_encoding("gpt2")`. The model vocabulary has 50,257 entries.

| Try | Command |
|---|---|
| Quick check | `python AnticipatedFeedback.py --steps 100` |
| Longer run, 5.12 million training tokens per model | `python AnticipatedFeedback.py --steps 20000` |
| Fit the decoder only on new anchors | `python AnticipatedFeedback.py --no-replay` |
| Use an existing FineWeb shard | `python AnticipatedFeedback.py --data /path/to/fineweb_train_000001.bin` |

## Change the experiment

Edit the settings near the top of the file. The first line sets the width, number of blocks, attention heads and MLP expansion. Keep the width divisible by the head count.

```python
width, depth, heads, mlp_ratio = 128, 4, 4, 2   # default, 7M
# width, depth, heads, mlp_ratio = 256, 8, 8, 2  # intermediate, 17M
# width, depth, heads, mlp_ratio = 768, 12, 12, 4  # about 124M
```

Set `replay_size = 0` to disable replay, or `token_multiple = 20` to train on 20 tokens per non-embedding model parameter. With `token_multiple = None`, the run uses `steps`. You can also override the budget from the terminal.

```sh
python AnticipatedFeedback.py --x 20 --dry-run
python AnticipatedFeedback.py --steps 20000 --anchor-every 40 --no-replay
python AnticipatedFeedback.py --x 200 --data fineweb_train_000001.bin fineweb_train_000002.bin
```

The dry run prints the budget without allocating model weights or training. It still checks the local shard headers. The 124M setting is a size example for larger hardware. Two models, gradients, AdamW state, activations and a decoder have to fit. Start with a short run before scaling up.

The multiplier excludes token and position embeddings, the decoder and the BP comparison model. The default model has 530,176 remaining parameters. At 256 tokens per step, 20× takes 41,420 steps and 200× takes 414,200. The budget rounds up to a full batch. Each model sees the same tokens. The loader cycles through the supplied shards in order, skips incomplete batches and warns when text will repeat. Use distinct training shards. The first 16 batches of the first shard stay reserved for validation on every pass.

## How often to use true feedback

**Start with `anchor_every = 10`.** The lower layers train on the exact gradient once and the prediction nine times per ten steps. With `--anchor-every 40`, they use 39 predictions per exact gradient. Both models still update every step.

To change the interval during training, set `anchor_switch = (5000, 40)` near the top of the file and run `python AnticipatedFeedback.py --x 20`. The last ten-step anchor is at 5,000. The next is at 5,040. The optimizer, decoder and replay buffer all carry over. Set `anchor_switch = None` for a fixed interval. Anchors always fall on global multiples of the active interval.

## What the terminal shows

`lower` says which gradient trained the lower blocks on the displayed step. `decoder` says what trained the decoder. Look at steps 1, 10 and 11 first.

```text
step   lower       decoder   meaning
   1   predicted   idle      The proxy starts at identity. No anchors exist yet.
  10   exact       anchor    The true gradient updates the model and teaches the decoder.
  11   predicted   replay    The model uses a prediction. The decoder revisits step 10.
```

## Follow the gradient

Each model has four transformer blocks, width 128, four attention heads, QK normalization and tied input and output embeddings. The AF model has one cut after block two. Each batch contains four sequences of 64 tokens.

1. **Stop at the cut.** The upper blocks see a detached copy of the lower blocks’ output. The next-token loss trains the upper blocks and gives us the gradient at the top, `top.grad`.
2. **Predict feedback.** The decoder is a small residual transformer. PyTorch’s `autograd.grad` maps the top gradient back through this proxy. The result estimates the gradient at the cut. The decoder starts as an identity map.
3. **Update the lower blocks.** On ordinary steps, `cut.backward(feedback)` uses the estimate. Every tenth step the upper blocks also compute the true gradient at the cut. That gradient trains the lower blocks immediately and supplies the decoder’s target.
4. **Replay.** Between anchors, the decoder trains on one randomly selected batch from the last 16 anchors. It sees saved activations and gradients only. The BP comparison model supplies no training signal to AF.

### Which updates use the true gradient?

Edit `delivery` or pass `--delivery da1`, for example. All four modes fit the decoder on fresh feedback when it arrives. With replay enabled, other steps can also fit the decoder on one saved example.

| Delivery | At the anchor | One step later |
|---|---|---|
| `immediate` (default) | Replace the prediction with the exact gradient. | Resume predictions. |
| `decoder-only` | The lower blocks use the prediction. Only the decoder learns from the anchor. | Resume predictions. |
| `da1` | Use the prediction and save the input to the lower blocks. | Recompute from that detached input and apply the residual to the lower blocks once. |
| `delayed-abr` | Use the prediction and save the token IDs. | Recompute from those tokens so the residual also updates the input embeddings. |

The residual is the true gradient minus the prediction already used. Adding it to the current batch’s gradients before the optimizer step avoids applying a second full gradient. The weights have changed in the meantime, so delayed training can differ from immediate training.

This single-GPU example simulates a one-step delay by holding back the correction and decoder target. A final pending anchor has no next step and stays unapplied. Replay updates the decoder only. The terminal shows `pred+corr` when a correction arrives.

## Read the output

`val_AF` and `val_BP` are mean next-token losses in nats on the same 4,096 held-out targets. A positive `gap` means BP has lower loss. With the default batch and context sizes, the first 4,097 tokens supply validation inputs and targets. Training starts after them.

`grad_err` measures squared prediction error divided by squared true-gradient norm. `raw_err` uses the top gradient unchanged. Both use the same fresh anchors before fitting, averaged since the last report. At step 10 they should agree. Step 20 is the first fresh test after the decoder has learned.

## One Mac mini run

The two models each had 6,971,264 parameters. The decoder added 148,864 training-only parameters to AF. Both models trained on 1.28 million tokens in 5,000 steps. The paired run took 7 minutes 18 seconds on Apple Metal with PyTorch 2.15.0 and seed 42. The download time is excluded.

| Step | AF loss | BP loss | Gap | Decoder error | Raw error |
|---:|---:|---:|---:|---:|---:|
| 10 | 10.3120 | 10.3146 | −0.0026 | 0.0891 | 0.0891 |
| 100 | 7.8698 | 7.8812 | −0.0113 | 0.0130 | 0.0314 |
| 1,000 | 7.1151 | 7.0783 | +0.0368 | 0.0215 | 0.0932 |
| 5,000 | 6.4522 | 6.4363 | +0.0159 | 0.0342 | 0.7193 |

The decoder learned to correct a growing mismatch in the broadcast. Both models improved, and BP finished slightly ahead. Reloading the final weights on a separate 65,536-token slice starting at offset 90,000,000 gave AF 6.7964 and BP 6.7771. This is one short run. The precise gap varies across runs, and the comparison does not measure distributed speed or large-model quality.

## Longer FineWeb runs

**The gap widened more slowly after 20,000 steps, but the larger validation sample did not show a complete plateau.** All three fixed intervals finished without a blow-up. Use 10 by default. At 40 the model kept learning with one quarter as many anchors, at a higher final loss.

These are AF minus BP in nats per token on the same 65,536 separate targets from offset 90,000,000. Each pair used seed 42, immediate feedback, replay and a single RTX 4090. The final step is 20×, or 10,603,520 training tokens per model.

| Interval | 5k | 10k | 15k | 20k | 25k | 30k | 35k | 40k | 41,420 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | +.0093 | +.0229 | +.0346 | +.0338 | +.0370 | +.0401 | +.0393 | +.0430 | +.0436 |
| 20 | +.0070 | +.0276 | +.0336 | +.0399 | +.0368 | +.0469 | +.0456 | +.0492 | +.0540 |
| 40 | +.0196 | +.0284 | +.0357 | +.0536 | +.0499 | +.0529 | +.0570 | +.0598 | +.0633 |

[Interactive curves](../docs/try/index.html) · [All readings as CSV](../docs/try/results.csv). Open the HTML locally alongside the CSV. The regular script logs the 4,096-target validation set. For this comparison we also scored the larger slice every 5,000 steps and at the end, outside training. The five CUDA runs had matching BP losses at every logged comparison. The last BP loss on the larger slice was 5.9277. AF finished at 5.9713, 5.9817 and 5.9910 for fixed intervals of 10, 20 and 40.

On the smaller 4,096-target validation set, the average gap over steps 10k–20k and 30k–40k went from .0400 to .0366 at 10 and .0461 to .0550 at 40. The apparent plateau depends on the sample. A growing loss difference can occur while both models improve. One seed at this scale cannot establish long-run stability at 124M or 1B.

### Switching to 40 during a run

Starting at 10 and switching to 40 after 20,000 steps gave +.0492 at the end, between fixed 10 (+.0436) and fixed 40 (+.0633). Switching after 5,000 steps gave +.0546. The later switch used 2,535 exact gradients instead of 4,142, about 39% fewer. Each switched run matched the fixed-10 validation losses up to its switch. The first skipped anchor used a prediction and replay, and the next multiple of 40 used a true gradient. These checks demonstrate that switching works on this seed. They do not establish an optimal switch point.

The [network timing test](results/network.md) used a separate trainer and a different model. Reducing the number of anchors did little to remove waits for the gradients and activations that travel every step.

### Replay on the Mac mini

Four M2 runs each trained on 5.12 million tokens in 20,000 steps with seed 42. Each run took 27–29 minutes. We reloaded the saved AF, BP and decoder weights at 100, 1,000 and 20,000 steps. Both language models reproduced their logged validation losses at each checkpoint to within 0.00006.

| Interval | Replay | Final gap on 4,096 targets | Final gap on 65,536 targets | Final decoder error |
|---:|:---:|---:|---:|---:|
| 10 | On | +.0394 | +.0548 | .0650 |
| 10 | Off | +.0515 | +.0476 | .0926 |
| 40 | On | +.0526 | +.0444 | .0785 |
| 40 | Off | +.0486 | +.0524 | .1140 |

Replay reduced the decoder’s final relative squared error at both intervals. The language-model result depended on the interval and validation sample. The Mac BP controls varied slightly, so compare each AF loss to its paired BP run. These observations do not establish a consistent loss advantage for replay.

## Local weights

By default nothing is saved. To keep model and decoder weights, install `safetensors` and choose a new directory.

```sh
python -m pip install safetensors
python AnticipatedFeedback.py --out checkpoints
```

Each set contains AF, BP and decoder weights at step 100, step 1,000 and the final step when reached. These are snapshots for inspection and inference. They omit optimizer state and replay history. Run this snippet from the example directory to load the 5,000-step AF model.

```python
from AnticipatedFeedback import TinyGPT
from safetensors.torch import load_file

model = TinyGPT()
model.load_state_dict(load_file("checkpoints/af-5000.safetensors"))
model.eval()
```

The decoder is only used during training. The default run uses immediate full-precision anchors and one replay per intervening step after the first anchor. The example omits distributed communication and production recovery. The single-file format was inspired by [Andrej Karpathy’s microgpt](https://karpathy.github.io/2026/02/12/microgpt/).
