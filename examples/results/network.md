# Choosing an anchor interval for a network run

Start with `anc=10`. In these two-stage tests, spacing anchors farther apart did little to remove cross-region waits. Measure the waiting time for each message type before relaxing the feedback interval.

## What the clock measures

`anc` is the number of optimizer steps between requests. `adelay` determines when a correction is due. With `adelay=1`, a gradient requested at step 10 is due at step 11 for the stage just below the top, 12 for the next one and 13 for the next. An interval of 40 does not add another 30 steps to these deadlines. DA1 applies the correction once it arrives.

The lockstep trainer sends activations (`ACT`) and returns top gradients (`DTOP`) for **every microbatch**. The tied embedding also requires gradient and row messages (`EMBG`, `ROWS`). Only the downstream gradient chain (`BWISH`) runs at the anchor interval. A separate `bwish` wait counter measures explicit blocking on that chain. Some of its work can overlap other waits. Zero recorded `bwish` time does not make anchors free.

## Method

All tests used two RTX 4090s, one stage per GPU, one replica, two microbatches, seed 100 and the research trainer `945493903d2a` from Git revision `8b88467d`. The two-host tests used a direct SSH tunnel between pods. Each run used the same token order, QK-norm, delayed DA1, replay (`rrr=3`, `repk=1`, one eligible decoder), 4-bit anchors and the recipe’s compressed activation and top-gradient messages. Automatic recovery was off for timing. These are short pipeline measurements, independent of the 7M paired language-model comparison.

The main test used 12 layers of width 768, batch 8 and sequence length 256. The small test used 4 layers of width 128, batch 4 and sequence length 64. We discarded 40 warm-up and 40 end steps per 320-step run. Each of the six remaining 40-step windows used one interval. Each interval got two windows per run. The first schedule was 10, 20, 40, 40, 20, 10. Two further wide runs rotated the intervals so each occupied every window position once.

Throughput uses the total tokens divided by summed stage-0 step times. GPU utilization is sampled by NVIDIA’s monitor. Idle time counts explicit waits in the trainer. CPU work, transfer and synchronization mean the two percentages need not add to 100. The same-host GPU sampler sees both cards, so use its average for the pair. Network speed varied across windows. The same-host and cross-region machines also differed in host hardware.

## Czechia to Illinois

Three wide runs recorded median application round trips of 221, 190 and 209 ms. Each column below uses 80 measured steps per interval per run. Pooled throughput divides 491,520 tokens per interval by total measured time. Wait and GPU columns give stage 0 / stage 1.

| Interval | Run 1 tok/s | Run 2 tok/s | Run 3 tok/s | Pooled tok/s | GPU utilization | Waiting | MB sent per step, both directions |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 3,980 | 4,629 | 4,635 | 4,392 | 7.2% / 8.5% | 77.8% / 79.9% | 4.81 |
| 20 | 4,846 | 4,598 | 4,733 | 4,723 | 7.1% / 8.6% | 76.9% / 79.1% | 4.73 |
| 40 | 4,742 | 4,736 | 4,030 | 4,476 | 6.5% / 8.1% | 78.3% / 79.8% | 4.69 |

20 led by 7.5% in pooled throughput but trailed 10 in run 2. One slow window pair at 10 in run 1 accounts for much of that difference. The 40-step interval removed 75% of anchor requests and only about 2.5% of total transmitted bytes relative to 10. None kept these GPUs busy.

Across the three complete wide runs, stage 0 recorded 366.84 seconds waiting for the top gradient. Stage 1 waited 282.40 seconds for embedding gradients and 92.98 for activations. No stage logged a separate anchor wait. Each 320-step run sent 640 activations and 640 top gradients. The three schedules requested 22, 16 and 18 anchors including warm-up and end steps, exactly as expected.

The same-host wide run at 10, 20 and 40 reached 12,814, 13,195 and 13,463 tokens/s. The first wide cross-region run and its same-host control had exactly equal training losses at all 320 steps. The small runs also matched at every step. All tests completed with zero non-finite clipping skips. Equal loss on a fixed schedule checks the transport path. It does not compare long-run accuracy between schedules.

## Additional checks

- Small Czechia–Illinois, 178 ms median round trip. At 10, 20 and 40 the rates were 877, 907 and 891 tokens/s. Both GPUs averaged around 1.5% utilization.
- Small Romania–Czechia, 41 ms median round trip. At 10 and 40 the rates were 3,249 and 3,184 tokens/s. This was a separate 360-step run with 120 and 160 measured steps respectively.
- Same-host small runs with and without 20 ms of simulated one-way application delay matched all 1,200 losses. The trainer’s ping bypasses injected delay. The RTT in the CSV for these runs measures the underlying link. These runs used a separate 10→40→10 schedule and excluded steps 1–240 and 1,161–1,200.

## Decision

For this layout, keep 10 as the baseline. Treat 20 as a candidate to retest under a fixed bandwidth and repeated link conditions. Do not raise the interval solely from RTT. For a four-stage dry run, record wait seconds by reason, throughput, bytes by message, anchor deadlines, GPU utilization and validation loss. If top or embedding gradients dominate, first test keeping pipeline stages together and synchronizing replicas across regions with DiLoCo. That placement remains untested here.

[Timing data](timings.csv) · [Paired toy runs](../README.md#longer-fineweb-runs)
