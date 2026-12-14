# Training with Anticipated Feedback

The [toy example](../examples/README.md) shows one cut in a four-layer model. This trainer can put groups of layers in separate processes, compress messages, deliver gradients later and synchronize multiple copies with DiLoCo.

## Running

Run these commands from the repository root after installing [the dependencies](../requirements.txt). Pick a new output directory each time.

```sh
python core/tools/local_run.py runs/network
python core/tools/local_run.py runs/single --single
```

Both commands train a tiny model for 50 steps on deterministic random tokens. The first runs two CPU processes over loopback. The second keeps both groups in one process. This tests that the trainer runs, not how well it learns language.

In `runs/network/`, each stage has a JSON configuration, a log and a result. Compare `manifest.json` and `manifest_r0s1.json` for their shared configuration ID. To exercise the same split on two local CUDA GPUs, run `python core/tools/local_run.py runs/gpus --gpus`.

### Change the split

[local_run.py](tools/local_run.py) writes the complete input files and launches each stage with [solnet.py](sol/solnet.py). For a custom run, use a fresh output directory and pass one edited configuration per stage. The two processes must run concurrently.

```sh
python core/sol/solnet.py 0 runs/custom/result @stage0.json
# In another terminal
python core/sol/solnet.py 1 runs/custom/result @stage1.json
```

Set the same new `run_id` and `run_dir` for the whole run. Put the same ordered list of address and port pairs in `hosts` and give each stage its own matching `lport`. The stage index starts at zero. Each stage needs access to its local input files. For the single-process equivalent, use `python core/sol/sol.py runs/custom/result.json @single.json`.

**Use trusted machines only.** The trainer exchanges Python pickle messages. By default it binds to loopback. For multiple machines use an isolated, authenticated private network, restrict ports to the participating hosts and set `AF_BIND_ADDRESS` to each machine’s private interface. Never expose the trainer to the public internet. Load only trusted input files and checkpoints.

| Setting | Meaning |
|---|---|
| `anc` | Interval between full backward passes, called K in the paper |
| `K`, `nl`, `cuts` | Number of groups, total layers and optional split positions |
| `pdim`, `plr` | Decoder width and learning rate |
| `rep`, `rrr` | Saved examples per cut and replay work per step |
| `adelay`, `abits` | Feedback delay and boundary gradient precision |
| `wperp` | Set to 1 to remove the radial component of predicted feedback, 0 to disable |
| `diloco.H` | Steps between exchanges across replicas |
| `train`, `data54` | Local training token array and evaluation archive |

Inspect the [configuration overlays](configs/) with

```sh
python core/tools/mkcfg.py net layout_124m overlay_af124m
python core/tools/mkcfg.py net layout_3b
```

These show the layer layout, initial projection setting and feedback schedule. They omit the per-stage addresses, data paths, GPU placement, run budget and restart changes. The [RunPod launcher](../deploy/README.md) fills these in. The demo supplies its own settings. For the published schedules see [experiment notes](../experiments/README.md).

### Checks

```sh
python core/tests/hard/manifest_test.py
python core/tests/hard/test_stage_learning.py StageLearning.test_immediate_network StageLearning.test_projected_delayed StageLearning.test_delayed_resume
```

The first check verifies configuration identity and restart handling. The second compares real local and TCP training updates on identical input and exercises recovery. Both use temporary synthetic data. Run `python core/tests/hard/test_trainer_correctness.py` for additional optimizer and training checks.

## Evaluation

Use a fresh Python 3.13 environment with NumPy 2.5.5 to reproduce the exact reference archive. The scorer checks its SHA-256 before loading. Run the following from the repository root after installing PyTorch.

```sh
python -m pip install numpy==2.5.5 tiktoken
curl -fL --retry 3 -o fineweb_val_000000.bin https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/889765ea1f903759787add96995d81171b632d0c/fineweb_val_000000.bin
python core/tools/prepare_eval.py fineweb_val_000000.bin
python core/tests/hard/test_eval_bpb.py
python core/tools/download.py AF-124M
python core/tools/eval_bpb.py checkpoints/AF-124M/*.pt
```

The [download list](../experiments/weights.json) pins each file and checksum. Replace `AF-124M` in the last two commands with `BP-124M` for the control or `AF-3B` for the larger model. Allow about 466 MB for AF-124M, 620 MB for BP-124M or 12.61 GB for AF-3B. Each AF evaluation needs all four stage files from the same step. Keep training state separate.

The reference scorer uses CPU FP32 and a context of 1,024. It scores 127,634 targets across 250 development documents and divides the total prediction loss in bits by 574,568 bytes. The JSON includes per-document values and input hashes. GPU scores are cross-checks. The validation shard is only for evaluation.

## Source

The portable trainer is based on research revision `2dacb40a`. It includes the [local learner](sol/solcore.py), [TCP stages](sol/solnet.py), [outer optimizer](sol/diloco_core.py), [checkpoint logic](sol/solckpt.py) and [training guards](sol/bguard.py). This release keeps manifests and telemetry local. The launcher handles provisioning and checkpoint retrieval. Automatic uploads and remote steering are excluded. The code includes changes made after the full training runs.
