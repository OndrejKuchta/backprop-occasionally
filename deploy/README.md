# Train AF on 32 gaming GPUs

Each of eight replicas runs on four single-GPU workers. A worker talks to its three neighbors in that replica and to the corresponding stage in the other seven replicas. The trainer measures feedback every ten steps and averages every 50. Both runs use seed 100, context 1,024 and four microbatches.

| Setting | 124m | 3b |
|---|---:|---:|
| Steps | 59,400 | 46,400 |
| Batch per replica | 16 | 8 |
| Targets across all replicas | 7,785,676,800 | 3,040,870,400 |
| Layers per stage | 3/3/3/3 | 12/14/14/12 |
| Decoder width | 768 | 1,024 |
| Peak body learning rate | 0.001 | 0.0003 |
| Decoder learning rate | 0.0001 | 0.0001 |
| Project predicted gradients after | 44,700 on stage 2 (zero-based) | 25,600 at all three cuts |

These recipes reproduce the AF budgets and intervention points using the current trainer. It enables projection on schedule instead of deliberately reproducing crashes and rollbacks. Both recipes use the current FP32 decoder backward, including for 124M, which predates that fix. Expect numerical differences. The original supervisors, spare rotation, control runs and archival services are separate from this launcher. The full cloud workflow has not been tested on paid hardware.

## Prepare locally

Run from the repository root with Python 3.11+ and the project requirements. First build the verified evaluation fixture following [Evaluation](../core/README.md#evaluation) through the prepare_eval.py command. Use a fresh private directory **outside Git** for each run. These commands create no pods.

```sh
umask 077
MODEL=124m  # or 3b
STATE="$HOME/af-runs/$MODEL-01"
python deploy/cluster.py plan "$STATE" --model "$MODEL"
python deploy/recipe.py "$MODEL" "$STATE"
```

The plan prints rank zero with placeholder hosts. Preparation downloads the pinned public FineWeb training shards, checks their SHA-256 values and builds eight uint16 arrays with one lookahead token each. At 124M each replica starts one billion tokens after the previous one. At 3B the slices are contiguous. Allow 35 GB or 15 GB respectively for data, plus space for outputs. The controller uploads each slice to the first and last stages.

## RunPod

Use a dedicated trusted RunPod account or isolated project with global networking, a registered public key and direct SSH. Set RUNPOD_API_KEY in the controller environment through your secret manager. Set SITE to a data center with capacity and HOURS to an integer from 1 to 72, allowing time for upload, training and retrieval. Check current rates and the image in cluster.py first. Only SSH is published. Both trainer ports (29500 and 29501) bind to private interfaces. Use trusted peers only. The trainer authenticates connections with a fresh shared key but uses pickle and does not encrypt the streams itself. SSH pins keys on first use.

**Create rents 32 GPUs and starts billing immediately.** The scheduled stop is a safety limit. Local pod disks are ephemeral. Fetch results before the deadline. If creation stops partway, check the dashboard for the printed run prefix, including any requests that timed out, and destroy the partial fleet.

```sh
python deploy/cluster.py create "$STATE" --model "$MODEL" --site "$SITE" --hours "$HOURS" --apply
python deploy/cluster.py status "$STATE"
# Once all 32 have direct SSH and private networking
python deploy/cluster.py launch "$STATE" --apply
python deploy/cluster.py progress "$STATE"
```

Launch stages code and data on every host before starting any ranks. If a guard stops training, wait for all ranks to exit, inspect the logs and choose the same clean checkpoint on every host. With the original workers intact, run `python deploy/cluster.py launch "$STATE" --resume STEP --apply`, replacing STEP with the chosen integer. The trainer checks the manifest, checkpoint digest and replay state. There is no automatic replacement of lost disks.

## Collect and evaluate

Wait for 32 zero exits. Fetch copies the full output trees, including restart files, to the controller. Allow substantial space for optimizer and replay state. Keep logs, inventories and manifests private. Check the downloaded files before teardown.

```sh
python deploy/cluster.py fetch "$STATE"
# One synchronized replica, four final weight files
MARK=12.497
if [ "$MODEL" = 3b ]; then MARK=1; fi
python core/tools/eval_bpb.py "$STATE"/results/0[0-3]/output/model_p*_"$MARK"x.pt
```

After verifying your copy, delete only this run’s tracked workers and confirm removal in the RunPod console.

```sh
python deploy/cluster.py destroy "$STATE" --apply
```
