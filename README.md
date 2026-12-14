# Backprop, Occasionally.

<!-- Enable after Pages is live: [Read the paper](https://ondrejkuchta.github.io/backprop-occasionally/) · [Download PDF](https://ondrejkuchta.github.io/backprop-occasionally/backprop-occasionally.pdf) · -->
[Try it yourself](#try-it-yourself) · [Training code](core/README.md#running) · [Results](experiments/README.md) · [Hugging Face weights](#models)

**Anticipated Feedback (AF) lets different parts of one large language model learn in parallel without waiting for full backpropagation on every step.** I can train a model too big for one gaming GPU by splitting it across several, even when they’re thousands of kilometers apart and connected over the internet.

The last layer shares a signal about the prediction error. A small neural network called a decoder turns that signal into feedback for each earlier group of layers. Every ten steps, I run full backpropagation to teach all the decoders at once.

![The decoder combines its own layer output with the shared error signal. In a four-GPU split, three decoders receive the signal in parallel every step and exact feedback every tenth step.](docs/figures/feedback.svg)

**[Read the paper](https://ondrejkuchta.github.io/backprop-occasionally/)** · [Download PDF](https://ondrejkuchta.github.io/backprop-occasionally/backprop-occasionally.pdf)

## Models

| Model | Training tokens | AF validation BPB | Backprop BPB | Hugging Face |
|---|---:|---:|---:|---|
| AF-124M | 7.79B | 1.20411 | 1.14575 | [100× weights](https://huggingface.co/xkucht04/backprop-occasionally/tree/2fb88c71c10c229abdf2884c2b7c0e49ffa18a18/AF-124M/100x) |
| AF-3B | 3.04B | 1.09142 | 0.98809 | [1× weights](https://huggingface.co/xkucht04/AF-3B-research-checkpoints/tree/1854bcbdc34d897f470510873c666938147b1952/eval/af/step-046400) · [Training checkpoint](https://huggingface.co/xkucht04/AF-3B-research-checkpoints/tree/1854bcbdc34d897f470510873c666938147b1952/af/step-046400) |

BPB means bits per byte on the FineWeb development split. Lower is better. Each row compares equal amounts of training text. The 3B runs used different hardware, replica counts and averaging schedules.

## Try it yourself

The demo runs 50 training steps on your CPU using generated text. With Python 3.11 or newer on macOS or Linux, run these commands from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/AnticipatedFeedback.py --demo
```

Look at steps 10 and 11. At step 10 the decoder sees the answer. At step 11 the model has moved on to new text, but the decoder gets another go at step 10. That’s replay.

Try adding `--anchor-every 40` or `--no-replay`.

| If you want to… | Start here |
|---|---|
| Understand the learning rule | [Single-file example](examples/AnticipatedFeedback.py) · [Walkthrough and FineWeb instructions](examples/README.md) |
| Split the model across processes | [Network trainer](core/README.md#running) |
| Train AF-124M or AF-3B on RunPod | [Training schedules and RunPod launcher](deploy/README.md) |
| Check the results or redraw the figures | [Experiments and measurements](experiments/README.md) |
| Score a checkpoint yourself | [Evaluation guide](core/README.md#evaluation) |

You can check the reported gaps without installing PyTorch. Run `python3 experiments/check_results.py` from the repository root.

## License

The code is available under the [MIT License](LICENSE). The Transformer in [model.py](core/sol/model.py) adapts [Andrej Karpathy’s llama2.c](https://github.com/karpathy/llama2.c). Its [original MIT notice](LICENSE.llama2.c) is included. Check the separate terms for datasets and model weights.
