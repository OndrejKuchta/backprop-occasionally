"""Rebuild the manuscript's training plots from the included evaluation marks."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "docs"
(ROOT / "figures").mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "svg.fonttype": "none", "svg.hashsalt": "af",
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, DARK = "#264f9e", "#a34515", "#253449"


TEAL, RED, SKY, GOLD = "#007268", "#b2374e", "#286ead", "#a75c00"


def read(name):
    return json.loads((ROOT / "data" / name).read_text())


def curve(ax, marks, label, color, style):
    ax.plot([m["tokens"] / 1e6 for m in marks], [m["bits_per_byte"] for m in marks],
            style, color=color, label=label, linewidth=1.8, markersize=4)


def ranked_legend(ax, *, at=None):
    """Order loss and time series by their value at the last shared checkpoint."""
    handles, _ = ax.get_legend_handles_labels()
    def score(line):
        x, y = line.get_data()
        return y[-1] if at is None else y[list(x).index(at)]
    return sorted(handles, key=score)


def finish(fig, filename):
    fig.savefig(ROOT / "figures" / filename, metadata={"Date": None})
    if filename in {"af3b-1x.svg", "af124-100x.svg", "af124-recovery.svg", "attention.svg", "af124-timing.svg", "af124-feedback.svg", "af124-k80.svg",
                    "anchor-interval.svg", "finish.svg", "replay.svg", "af124-k10-gap.svg", "af124-k10.svg", "af124-raw10.svg", "af124-proxy.svg", "af124-proxy-zoom.svg"}:
        path = ROOT / "figures" / filename
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


anchor = read("anchor-interval.json")
fig, axes = plt.subplots(2, 1, figsize=(7.1, 5.7), sharex=True, sharey=True,
                         layout="constrained")
for ax, seed in zip(axes, [100, 101]):
    for interval, color, style in [(10, TEAL, "o-"), (40, GOLD, "x--")]:
        marks = [m for m in anchor if m["seed"] == seed and m["anchor_interval"] == interval]
        curve(ax, marks, f"Every {interval} steps", color, style)
    shared = [{m["tokens"]: m["bits_per_byte"] for m in anchor
               if m["seed"] == seed and m["anchor_interval"] == k} for k in (10, 40)]
    last = max(shared[0].keys() & shared[1].keys())
    delta = shared[1][last] - shared[0][last]
    ax.set_title(f"Seed {seed}   ·   K40 minus K10 at {last/1e6:.0f}M tokens: {delta:+.5f} BPB",
                 loc="left", fontsize=11)
    ax.axvline(last/1e6, color=DARK, lw=.9, ls=":", alpha=.6)
    ax.grid(axis="y", alpha=.2)
    ax.set_ylabel("Validation BPB")
    ax.legend(handles=ranked_legend(ax, at=last/1e6), frameon=False)
axes[-1].set_xlabel("Training tokens (millions)")
finish(fig, "anchor-interval.svg")

replay = read("replay.json")
fig, ax = plt.subplots(figsize=(7.1, 3.65), layout="constrained")
for arm, label, color, style in [("bp", "Backpropagation", DARK, ".-"),
                                 ("anc", "Anchors alone", ORANGE, "x--"),
                                 ("rep16", "Anchors + replay", BLUE, "o-")]:
    curve(ax, [m for m in replay if m["method"] == arm], label, color, style)
ax.set(xlabel="Training tokens (millions)", ylabel="Validation BPB")
ax.grid(axis="y", alpha=.2)
ax.legend(handles=ranked_legend(ax), frameon=False)
finish(fig, "replay.svg")

# Both branches share the same history through 90% of the training text.
marks = read("finish.json")
fig, ax = plt.subplots(figsize=(7.1, 3.65), layout="constrained")
x = [m["budget_percent"] for m in marks]
cut = x.index(90)
ax.axvline(90, color=DARK, linestyle=":", linewidth=1)
ax.text(90, .079, "Same checkpoint at 90%", ha="center", color=DARK, backgroundcolor="white")
for field, label, color, style in [("af_bpb", "Every 10 steps", ORANGE, "x--"),
                                    ("finish_bpb", "Every step", BLUE, "o-")]:
    gap = [m[field] - m["bp_bpb"] for m in marks]
    ax.plot(x[cut:], gap[cut:], style, color=color, linewidth=2, markersize=5)
    if field == "finish_bpb":
        closed = 100 * (1 - gap[-1] / gap[cut])
        label = f"{label}\n{closed:.0f}% of the gap at 90% closed"
    ax.annotate(f"{label}\n{gap[-1]:.4f}", (100, gap[-1]), xytext=(9, 0),
                textcoords="offset points", va="center", color=color, fontsize=10)
ax.plot(x[:cut+1], gap[:cut+1], "o-", color=DARK, linewidth=2, markersize=5)
ax.set(xlim=(79, 116), ylim=(0, .088), xlabel="Share of training text used",
       ylabel="Gap to backprop (bits per byte)")
ax.set_xticks(x, [f"{v}%" for v in x])
ax.grid(axis="y", alpha=.2)
ax.set_title("12 layers  ·  Width 160  ·  646M tokens", loc="left", weight="bold", color=DARK)
finish(fig, "finish.svg")

# Each point is a held-out score, aligned by the actual training target count.
heads = read("attention.json")
x = [m["targets"]/1e6 for m in heads]
fig, (loss, gap) = plt.subplots(2, 1, figsize=(7.2, 5.35), sharex=True,
                                height_ratios=[1.55, 1], layout="constrained")
for key,label,color,style in [('af16_bpb','AF · 16',ORANGE,'x--'),
                               ('af64_bpb','AF · 64',BLUE,'o-'),
                               ('bp64_bpb','Backprop · 64',DARK,'s-')]:
    loss.plot(x,[m[key] for m in heads],style,label=label,color=color,
              linewidth=1.8,markersize=5,markerfacecolor='white')
loss.set_title('Prediction loss on the same 250 documents',loc='left',fontsize=13)
loss.legend(handles=ranked_legend(loss), ncol=3,frameon=False,fontsize=10,loc='upper right')
loss.set_ylabel('Bits per byte')
gap.set_title('Extra loss with AF at 64 channels per head',loc='left',fontsize=13)
y = [m['af64_gap_bpb'] for m in heads]
gap.plot(x,y,'o-',color=BLUE,markersize=4,linewidth=1.8)
gap.set(ylim=(0,.106),xlabel='Training targets (millions)',ylabel='Gap in bits per byte',
        xticks=[0,25,50,75,100,125,150],xlim=(0,161))
gap.set_yticks([0,.04,.08])
for i,offset,ha in [(3,(-3,-21),'center'),(-1,(0,-21),'right')]:
    gap.annotate(f'{y[i]:.5f}',(x[i],y[i]),xytext=offset,textcoords='offset points',
                 ha=ha,color=BLUE,fontsize=10)
for panel in (loss,gap):
    panel.grid(axis='y',alpha=.22)
finish(fig,'attention.svg')

timing = read('af124-timing.json')
training = read('af124-curves.json')['af_training']
fig, (ax,loss) = plt.subplots(2,1,figsize=(7.4,5.85),layout='constrained',sharex=True)
marks = timing['matched']
x = [m['targets']/1e9 for m in marks]
ax.set_title('AF-124M  ·  Time to process 2.33 billion tokens',loc='left',fontsize=13)
for key,label,color,style in [('bp_estimated_seconds','Backprop · 1 B200 (estimated)',DARK,'s--'),
                               ('af_seconds','AF · 32 RTX 4090s',BLUE,'o-')]:
    y = [m[key]/3600 for m in marks]
    ax.plot(x,y,style,color=color,label=label,linewidth=2,markersize=5)
    ax.annotate(f'{y[-1]:.2f} h',(x[-1],y[-1]),xytext=(7,0),textcoords='offset points',
                va='center',color=color,fontsize=10)
ax.set(ylabel='Elapsed hours',ylim=(0,4.45),yticks=[0,1,2,3,4])
ax.legend(handles=ranked_legend(ax), loc='upper left',frameon=False,fontsize=10)
loss.set_title('Training loss  ·  AF only, mean across eight copies',loc='left',fontsize=13)
loss.plot([r[0]/1e9 for r in training],[r[2] for r in training],color=BLUE,lw=.85,alpha=.86)
loss.set(ylabel='Nats per token',xlabel='Training tokens (billions)',xlim=(0,2.72))
for panel in (ax,loss):
    panel.grid(axis='y',alpha=.2)
    panel.set_axisbelow(True)
restart=next(r[0]/1e9 for r in training if r[3]==2)
ax.axvline(restart,0,.53,ls=':',color=ORANGE,lw=1.3)
ax.text(restart,.56,'21 min recovery',transform=ax.get_xaxis_transform(),color=ORANGE,ha='center',fontsize=10)
finish(fig,'af124-timing.svg')

# Keep the two studies independent, including their backpropagation controls.
feedback = read("af124-feedback.json")



def paired_chart(run, filename, title, series, reference, budget):
    fig, (loss, gap) = plt.subplots(2, 1, figsize=(8, 5.25), sharex=True,
                                    height_ratios=[1.55, 1])
    fig.subplots_adjust(left=.112, right=.974, top=.812, bottom=.114, hspace=.14)
    fig.text(.112, .935, title, fontsize=14, weight="bold", color=DARK)
    data = {}
    for method, k, label, color, style in series:
        points = {}
        for r in feedback:
            if (r["run"], r["method"], r["interval"]) == (run, method, k):
                assert r["tokens"] == 16384 * r["step"]
                pair = points.setdefault(r["step"], {})
                assert r["seed"] not in pair
                pair[r["seed"]] = r["bpb"]
        assert max(points) == budget
        assert sorted(points) == list(range(250, max(points)+1, 250))
        assert all(set(p) == {100, 101} for p in points.values())
        data[label] = {t: (p[100]+p[101])/2 for t,p in points.items()}
        steps = sorted(points)
        loss.fill_between(steps, [min(points[t].values()) for t in steps],
                          [max(points[t].values()) for t in steps], color=color,
                          alpha=.11, linewidth=0)
        loss.plot(steps, [data[label][t] for t in steps], label=label,
                  color=color, lw=2, ls=style)
    if run == "follow-up":
        fig.subplots_adjust(right=.875)
    baseline = data[reference]
    assert max(baseline) == budget
    for _, _, label, color, style in series:
        steps = sorted(data[label])
        delta = [100*(data[label][t]/baseline[t]-1) for t in steps]
        gap.plot(steps, delta, color=color, ls=style, lw=1.85)
        if run == "follow-up" and label != reference:
            gap.annotate(f"{delta[-1]:+.2f}%", (budget, delta[-1]),
                         xytext=(5, {"K = 10 (default)": -3, "K = 20": 3, "AF with decoder": 5, "AF with decoder + replay": -5}.get(label, 0)),
                         textcoords="offset points", va="center",
                         fontsize=10, weight="bold", color=color)
    for ax in (loss, gap):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe2ea", lw=.8)
        ax.tick_params(length=0, pad=5, colors=DARK)
        ax.set_xlim(0, budget)
        ax.margins(y=.08)
    gap.set_xticks([0,1000,2000,3000,4000,5000,5500] if budget == 5500 else range(0,10001,2000))
    gap.xaxis.set_major_formatter("{x:,.0f}")
    gap.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    gap.set_xlabel("Training steps", color=DARK)
    gap.set_ylabel("Gap to backprop" if reference == "Backprop" else "Gap to K = 10", color=DARK)
    loss.set_ylabel("Validation BPB", color=DARK)
    legend_lines = loss.lines if filename == "af124-feedback.svg" else ranked_legend(loss)
    fig.legend(handles=legend_lines, loc="upper left", bbox_to_anchor=(.098,.919), frameon=False,
               ncol=len(series), fontsize=10, handlelength=2.0, columnspacing=1.15)
    finish(fig, filename)


intervals = [("af", 10, "K = 10 (default)", TEAL, "-"),
             ("af", 20, "K = 20", SKY, "--"),
             ("af", 40, "K = 40", GOLD, "-."),
             ("af", 80, "K = 80", RED, "-")]
bp = ("bp", 0, "Backprop", DARK, "-")
if any(r["run"] == "follow-up" and r["method"] == "bp" for r in feedback):
    intervals.insert(0, bp)
paired_chart("follow-up", "af124-k10.svg", "AF-124M  ·  164M tokens  ·  Does the gap keep growing?",
             [bp, intervals[1]], "Backprop", 10000)
paired_chart("follow-up", "af124-feedback.svg", "AF-124M  ·  164M tokens  ·  How often do I need feedback?",
             intervals, intervals[0][2], 10000)
paired_chart("follow-up", "af124-raw10.svg", "AF-124M  ·  164M tokens  ·  Decoder and replay at K = 10",
             [bp, ("raw", 10, "Raw", RED, "--"), ("decoder", 10, "AF with decoder", SKY, "-."),
              ("af", 10, "AF with decoder + replay", TEAL, "-")], "Backprop", 10000)
paired_chart("long", "af124-k80.svg", "K = 80  ·  What do the decoder and replay add?",
             [bp, ("raw", 80, "Raw", RED, "--"), ("decoder", 80, "AF with decoder", SKY, "-."),
              ("af", 80, "AF with decoder + replay", TEAL, "-")], "Backprop", 5500)


def proxy_comparison():
    steps = list(range(250, 10001, 250))
    scores = {(r["method"], r["seed"], r["step"]): r["bpb"] for r in feedback
              if r["run"] == "follow-up" and r["interval"] in (0, 10)}
    def total(method, t):
        return sum(scores[method, seed, t] for seed in (100, 101))
    fig, fresh = plt.subplots(figsize=(8, 3.65))
    fig.subplots_adjust(left=.085, right=.97, top=.77, bottom=.16)
    zoom_fig, zoom = plt.subplots(figsize=(7.1, 3.75))
    zoom_fig.subplots_adjust(left=.1, right=.965, top=.75, bottom=.16)
    with (ROOT / "data/af48-projected.csv").open() as stream:
        checkpoints = sorted((int(row["step"]), float(row["bp"]), float(row["af"]), float(row["proxy"]))
                             for row in csv.DictReader(stream)
                             if row["seed"] == "101" and int(row["step"]) <= 20000)
    if [row[0] for row in checkpoints] != list(range(250, 20001, 250)):
        raise ValueError("Missing matched validation point in the 20,000-step figure")
    step = checkpoints[-1][0]
    for column, label, color, style in [(2, "AF with decoder + replay", TEAL, "-"),
                                         (3, "ProxyProp-style", ORANGE, "--")]:
        gaps = [100 * (row[column] / row[1] - 1) for row in checkpoints]
        fresh.plot([row[0] for row in checkpoints], gaps, color=color, ls=style, lw=2.1, label=label)
        fresh.plot(step, gaps[-1], "o", color=color, ms=4)
        fresh.annotate(f"{gaps[-1]:.2f}%", (step, gaps[-1]), xytext=(6, 0),
                       textcoords="offset points", va="center", color=color, weight="bold")
    fresh.set(xlim=(0, 22400), xticks=range(0,20001,5000), ylim=(0,18), yticks=[0,5,10,15],
              xlabel="Training steps", ylabel="Gap to backprop")
    fresh.xaxis.set_major_formatter("{x:,.0f}")
    fresh.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    fresh.spines[:].set_visible(False)
    fresh.tick_params(length=0, colors=DARK)
    fresh.grid(axis="y", color="#dbe2ea", lw=.8)
    fig.text(.085,.93,"48 layers  ·  Fresh seed 101", weight="bold", color=DARK, fontsize=14)
    fig.text(.085,.85,"Gap to backprop at 20,000 steps with radial projection enabled for AF", color=DARK)
    fresh.legend(loc="lower right", ncol=2, fontsize=9, frameon=False)
    finish(fig, "af124-proxy.svg")
    zoom.set_facecolor("#edf6f4")
    for method, label, color, style in [("proxy", "ProxyProp-style", ORANGE, "--"),
                                         ("decoder", "AF with decoder", SKY, "-."),
                                         ("af", "AF with decoder + replay", TEAL, "-")]:
        values = [100 * (total(method,t) / total("bp",t) - 1) for t in steps]
        zoom.plot(steps[-13:], values[-13:], color=color, ls=style,
                  lw=1.5 if method == "decoder" else 2.1, label=label)
        for idx, align in [(-13, "left"), (-1, "right")]:
            zoom.plot(steps[idx], values[idx], "o", color=color, ms=5)
            zoom.annotate(f"{values[idx]:.2f}%", (steps[idx], values[idx]), ha=align,
                          xytext=(0, -22 if method == "af" else 13 if method == "decoder" else 8), textcoords="offset points",
                          color=color, weight="bold", fontsize=10)
    zoom.set(xticks=range(7000, 10001, 1000), ylim=(5.76, 8.42), yticks=[6, 7, 8])
    zoom.tick_params(length=0, pad=5, colors=DARK, labelsize=9)
    zoom.spines[:].set_visible(False)
    zoom.grid(axis="y", color="#dbe2ea", lw=.8)
    zoom.xaxis.set_major_formatter("{x:,.0f}")
    zoom.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    zoom_fig.text(.1, .93, "AF-124M  ·  Final 3,000 steps", color=DARK, fontsize=14, weight="bold")
    zoom_fig.legend(handles=ranked_legend(zoom), loc="upper left", bbox_to_anchor=(.08,.91),
                    ncol=3, fontsize=10, frameon=False)
    zoom.set(xlabel="Training steps", ylabel="Gap to backprop")
    finish(zoom_fig, "af124-proxy-zoom.svg")


proxy_comparison()


def k10_closeup():
    """Zoom the K10 line from Figure 2, retaining its ratio-of-means convention."""
    steps = list(range(250, 10001, 250))
    scores = {(r['interval'], r['seed'], r['step']): r['bpb'] for r in feedback
              if r['run'] == 'follow-up' and (r['method'], r['interval']) in
              {('af', 10), ('bp', 0)}}
    assert len(scores) == 4 * len(steps)
    def gaps(seeds):
        return [100 * (sum(scores[10, s, t] for s in seeds) /
                       sum(scores[0, s, t] for s in seeds) - 1) for t in steps]
    combined = gaps([100, 101])
    peak = combined.index(max(combined))
    start = steps.index(2500)
    fig, ax = plt.subplots(figsize=(8, 3.55))
    fig.subplots_adjust(left=.105, right=.94, top=.79, bottom=.18)
    fig.text(.105, .924, 'AF-124M  ·  164M tokens  ·  The gap at K = 10, up close',
             color=DARK, weight='bold', fontsize=14)
    ax.axvspan(7000, 10000, color='#edf6f4', lw=0)
    for seed, color, style in [(100, '#62769d', '--'), (101, '#a36335', ':')]:
        ax.plot(steps[start:], gaps([seed])[start:], color=color, lw=1.55,
                ls=style, label=f'Seed {seed}')
    ax.plot(steps[start:], combined[start:], color=TEAL, lw=2.7, label='Both seeds')
    for i, offset, align in [(peak,(20,16),'left'),(-1,(-4,-36),'right')]:
        ax.plot(steps[i], combined[i], 'o', ms=6, color=TEAL, clip_on=False)
        ax.annotate(f'{combined[i]:.2f}%', (steps[i], combined[i]), xytext=offset,
                    ha=align, textcoords='offset points', weight='bold', color=TEAL)
    ax.text(8500, 7.34, 'Final 3,000 steps', color=TEAL, ha='center', weight='bold')
    ax.set(xlim=(2500,10000), ylim=(5.7,7.55), xlabel='Training steps',
           ylabel='Gap to backprop', xticks=[2500,3500,4500,5500,7000,8000,9000,10000],
           yticks=[5.8,6.2,6.6,7.0,7.4])
    ax.spines[:].set_visible(False)
    ax.grid(axis='y', color='#dbe2ea', lw=.8)
    ax.tick_params(length=0, pad=5, colors=DARK)
    ax.xaxis.set_major_formatter('{x:,.0f}')
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend([handles[i] for i in (2,0,1)], [labels[i] for i in (2,0,1)],
               loc='upper left', bbox_to_anchor=(.09,.907), frameon=False, ncol=3, fontsize=10)
    finish(fig, 'af124-k10-gap.svg')


k10_closeup()


def recovery_chart():
    """Independent runs share text order, not a checkpoint at the switch."""
    import csv
    from statistics import mean

    with (ROOT / "data/af124-intervals.csv").open() as stream:
        scores = {(r["arm"], int(r["step"]), int(r["seed"])): float(r["bpb"])
                  for r in csv.DictReader(stream)}
    steps = range(250, 10001, 250)
    def score(arm, step):
        return mean(scores[arm, step, seed] for seed in (100, 101))
    fig, ax = plt.subplots(figsize=(8, 3.45))
    fig.subplots_adjust(left=.105, right=.872, top=.795, bottom=.18)
    for arm, label, style, color, offset in [
        ("10", "K = 10", "-", TEAL, -6),
        ("switch", "K = 80 then 10", "--", SKY, 6),
        ("80", "K = 80", "-.", RED, 0),
    ]:
        gap = [100 * (score(arm, t) / score("bp", t) - 1) for t in steps]
        ax.plot(steps, gap, ls=style, color=color, label=label, lw=2.1)
        ax.annotate(f"{gap[-1]:.2f}%", (10000, gap[-1]), xytext=(5, offset),
                    textcoords="offset points", color=color, weight="bold", va="center")
    ax.axvline(1750, color=DARK, ls=":", lw=1.2)
    ax.text(1900, 25.5, "Switch after\nstep 1,750", color=DARK, fontsize=10)
    ax.set(xlim=(0, 10000), ylim=(0, 30), xticks=range(0,10001,2000),
           yticks=range(0,31,5), xlabel="Training steps", ylabel="Gap to backprop")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dbe2ea", lw=.8)
    ax.tick_params(length=0, pad=5, colors=DARK)
    fig.legend(handles=ranked_legend(ax), loc="upper center", ncol=3, frameon=False)
    finish(fig, "af124-recovery.svg")


recovery_chart()

# Canonical dev-set checkpoints from the completed AF-124M run.
with (ROOT / "data/af124-100x.csv").open() as stream:
    milestones = list(csv.DictReader(stream))
horizons = [int(row["tokens"]) / 1e9 for row in milestones]
fig, (loss, gap) = plt.subplots(2, 1, figsize=(7.1, 4.6), sharex=True, layout="constrained")
for key, label, style, color in [("af_bpb", "AF", "o-", TEAL), ("bp_c100_bpb", "Backprop", "s--", DARK)]:
    loss.plot(horizons, [float(row[key]) for row in milestones], style, color=color, ms=4, label=label)
loss.set_ylabel("Validation BPB")
loss.legend(frameon=False)
loss.set_title("AF-124M  ·  Long training run  ·  7.79B tokens", loc="left", fontweight="bold", color=DARK)
gap.plot(horizons, [float(row["gap_percent"]) for row in milestones], "o-", color=TEAL, ms=4)
gap.set(ylim=(0, 6), xticks=[1, 2, 3, 4, 5, 6, 7, horizons[-1]], xlabel="Training tokens (billions)", ylabel="Gap to backprop")
gap.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
gap.set_xticklabels(["1","2","3","4","5","6","7","7.79"])
for axis in (loss, gap):
    axis.grid(axis="y", alpha=.2)
finish(fig, "af124-100x.svg")

# AF-3B has dense training measurements and only two held-out evaluations.
with (ROOT / "data/af3b-1x.csv").open() as source:
    records = list(csv.DictReader(source))
training = [row for row in records if row["metric"] == "training_loss"]
validation = [row for row in records if row["metric"] == "dev_bpb"]
fig, (loss, heldout) = plt.subplots(1, 2, figsize=(7.6, 3.1), layout="constrained",
                                    gridspec_kw={"width_ratios": [1.35, 1]})
fig.suptitle("AF-3B  ·  52 layers  ·  3.04B tokens", x=.09, ha="left", weight="bold", color=DARK)
loss.set_title("Training loss", loc="left", fontweight="bold", fontsize=11)
heldout.set_title("Unseen text", loc="left", fontweight="bold", fontsize=11)
for field, label, color, style, marker in [
    ("af", "AF", TEAL, "-", "o"), ("backprop", "Backprop", DARK, "--", "s")
]:
    loss.plot([int(r["tokens_at_last_step"]) / 1e9 for r in training],
              [float(r[field]) for r in training], style, color=color, label=label, lw=2)
    for row in validation:
        x = int(row["tokens_at_last_step"]) / 1e9
        y = float(row[field])
        heldout.plot(x, y, marker, color=color, markersize=7)
        offset = 10 if field == "af" else -16
        heldout.annotate(f"{y:.4f}", (x, y), xytext=(0, offset), textcoords="offset points",
                         ha="center", color=color, fontsize=10)
loss.set(xlim=(0, 3.05), xticks=[0, 1, 2, 3], ylabel="Nats per token")
loss.legend(frameon=False, fontsize=10)
heldout.set(xlim=(0.8, 3.76), xticks=[1.52, 3.04], ylim=(0.94, 1.19), ylabel="Bits per byte")
for ax in (loss, heldout):
    ax.grid(axis="y", alpha=.2)
    ax.set_xlabel("Tokens (billions)")
finish(fig, "af3b-1x.svg")
