# Training a GPT over home internet in under an hour

Code for our design in the [Pluralis Protocol NanoGPT](https://github.com/PluralisResearch/ProtocolNanoGPT) speedrun: a 203M-parameter GPT trained as an 8-stage pipeline (one H100 per stage) where every stage boundary is a simulated 200 Mb/s, 50 ms link.

`train_gpt.py` is a drop-in replacement for the competition's `train_gpt.py`. The frozen meter, data loader and validation code are unchanged.

## The design in one table

| Part | Setting |
| --- | --- |
| Layout | blocks per GPU `1:1:1:1:1:4:4:4` (each stage 5–25% of body parameters) |
| Boundary codec | shared orthonormal basis + learned per-stage token anchor; 24 coordinates on links 1–6, 40 on link 7 |
| Forward quantiser | per-token RMS normalisation, 3-bit Lloyd–Max levels (≈ 9 B/token on links 1–6) |
| Backward quantiser | EDEN: random rotation + 2-bit unbiased rounding, 1-byte log scale (≈ 7 B/token) |
| Token ids | not sent: every stage reads them from its own copy of the batch |
| Schedule | asynchronous, 2 microbatches per step, 3 extra in flight, greedy arrival-ordered execution, weight stashing |
| Last stage | FP8 matmuls (e4m3 forward, e5m2 gradients) |
| Learning per step | context across 256 rows with a growing sliding window, n-gram hints with learned trust (3/5/8/12/20-grams, lag 8), value embeddings, partial key offset, sigmoid logit cap, NorMuon, final Muon momentum 0.95 |

All settings are environment defaults at the top of `train_gpt.py`; any of them can be overridden from the shell.

## Run

From a checkout of [ProtocolNanoGPT](https://github.com/PluralisResearch/ProtocolNanoGPT), copy `train_gpt.py` over the original, then:

```bash
uv run python data/cached_fineweb10B.py
WAN_MODE=off uv run torchrun --standalone --nproc_per_node=8 train_gpt.py   # loss run
WAN_MODE=on  uv run torchrun --standalone --nproc_per_node=8 train_gpt.py   # timing run
```

Optional evaluation-time n-gram mixture (counts only from already-trained batches):

```bash
NGX=1 TRAIN_STEPS=2900 WAN_MODE=off uv run torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## Known issue

On 8×H100 with full-size messages, the 2-microbatch greedy schedule can deadlock at the end of the timing run's first 10-step window. It does not appear on smaller GPUs with smaller microbatches. The projected 48–57 min comes from single-GPU twin runs and a step-time simulator calibrated on H100, not from a completed 8×H100 run.

## Credits

Built on [ProtocolNanoGPT](https://github.com/PluralisResearch/ProtocolNanoGPT) by Pluralis Research, itself based on Keller Jordan's [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt). MIT licence.
