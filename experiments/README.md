# Reproduce the comparisons

Start with `python experiments/check_results.py`. It reads the published measurements and recomputes the percentage gaps without PyTorch or a GPU. A 5% gap means AF needed 5% more bits per byte to predict the validation text. Lower is better.

## Two full runs

| Run | Model layout | Validation data | Control and restart files |
|---|---|---|---|
| AF-124M | 12 layers, four groups of three, decoder width 768 | [Ten paired checkpoints](../docs/data/af124-100x.csv) | [Backprop weights](https://huggingface.co/xkucht04/backprop-occasionally/tree/2fb88c71c10c229abdf2884c2b7c0e49ffa18a18/Backprop-124M/100x) |
| AF-3B | 52 layers split 12/14/14/12, decoder width 1,024 | [Two dev scores and training windows](../docs/data/af3b-1x.csv) | [Backprop checkpoint](https://huggingface.co/xkucht04/AF-3B-research-checkpoints/tree/1854bcbdc34d897f470510873c666938147b1952/experiments/AF3B-1x/bp-diloco4-b300/step-046400) · [AF restart state](https://huggingface.co/xkucht04/AF-3B-research-checkpoints/tree/1854bcbdc34d897f470510873c666938147b1952/af/step-046400) |

For prediction loss use [the evaluation weights and scorer](../core/README.md#evaluation). The large restart files include additional training state. The [download manifest](weights.json) only covers evaluation weights.

Both AF runs used eight copies of the model on 32 RTX 4090s, measured feedback every ten steps and DiLoCo averaging every 50. The multiples count tokens per non-embedding parameter. The two settings below describe the recorded runs. The portable trainer is a later release and does not automate the original cluster deployment.

- **AF-124M** took 59,400 steps of 131,072 tokens. At the step-44,700 restart, radial projection was enabled on stage 2 only. The control used one B200. The [early timing snapshot](../docs/data/af124-timing.json) covers the first 2.33B tokens and includes interim projections.
- **AF-3B** took 46,400 steps of 65,536 tokens. The trainer used FP32 for decoder backward. After a restart at step 25,600, radial projection was enabled at all three cuts. The backprop control used four B300s and averaged four replicas every 200 steps. Use the two `dev_bpb` rows for validation. The other rows are training loss in nats per token. [Peak allocation](../docs/data/af3b-memory.csv) and [cross-site timings](../docs/data/af3b-placement.csv) are separate measurements.

## Controlled experiments

| Question | Data |
|---|---|
| What did the decoder and replay add? | [12 layers, five methods](../docs/data/af124-five-way.csv) · [Matched budgets](../docs/data/af124-matched.csv) |
| How often is feedback needed? | [K = 10, 20, 40 and 80](../docs/data/af124-intervals.csv) |
| Did the result hold in deeper models? | [48 layers, fresh runs](../docs/data/af48-projected.csv) · [Separate continuation](../docs/data/af48-recovery-101.csv) |
| Could one decoder serve several groups? | [97M prototype](../docs/data/af97-layer36.csv) · [Paired follow-ups](../docs/data/af97-paired.csv) |

For the 12-layer comparison each seed used the same initialization and text order across arms. Compute each method’s two-seed mean before dividing by the backprop mean. The 48-layer comparison uses a ProxyProp-style implementation and ends at the last matched evaluation. The [earlier four-way results](../docs/data/af124-four-way.json) are preliminary.

## Rebuild the plots

From the repository root, run

```sh
python -m pip install matplotlib
python tools/plot_training.py
```

The script reads [the measurement files](../docs/data/) and writes SVGs to `docs/figures/`. It requires no network access or model weights.
