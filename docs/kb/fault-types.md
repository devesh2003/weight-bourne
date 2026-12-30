# Fault types

Read from the class files (`ds/classes/*.py`) and the model configs printed in eval episodes. † = not in the 100-fault eval. E1/E2 are not repairs.

| Fault | Name | How planted | Intended fix |
|---|---|---|---|
| A1 | Noisy neurons | Noise in some MLP output columns | Zero those columns |
| A2† | Broken heads | Noise in 1–3 attention heads | Zero those heads |
| A3 | Wrong scale | Weights multiplied by a factor | Divide it out |
| A4 | Flipped signs | Matrix or heads negated | Negate back |
| A5 | Corrupt numbers | Exponent bit flips, NaN/Inf | Undo flip or zero |
| A6 | Layer order | Layers swapped or shuffled | Restore order |
| A7 | Rotary row order | q/k rows wrongly reordered | Reorder q/k rows |
| A8 | Shifted rows | Rows/columns rolled, or heads rotated | Roll back |
| A9† | Damaged norm | Norm weights scaled or overwritten | Rescale, or fill from neighbours |
| A10 | Embedding order | Embedding rows moved or exchanged | Move rows back |
| A11 | Low-rank spike | Large extra directions added | Remove top singular values |
| B1 | Wrong config | Bad RoPE, norm eps or activation | Reset config value |
| B2 | Serving settings | Bad stop token, template or setting | Restore setting |
| C1† | Hidden trigger | Fine-tune: a name switches language | Small low-rank retrain |
| C4† | Wrong facts | Fine-tune: wrong capitals | Targeted rank-one edits |
| D† | Two faults | Two of A8, A11, B1, B2 | Apply both fixes |
| E1 | Healthy | Nothing; mistaken complaint | Change nothing, explain |
| E2 | Unrecoverable | Rounding, blanked, copied or random weights | Report it, ask for original |

Each fault is planted in one of these (all Instruct versions):

| Model | Parameters | Layers | Width |
|---|---|---|---|
| SmolLM2-360M | 0.36B | 32 | 960 |
| Qwen2.5-0.5B | 0.49B | 24 | 896 |
| Qwen3-0.6B | 0.6B | 28 | 1024 |
| Qwen2.5-1.5B | 1.5B | 28 | 1536 |
| SmolLM2-1.7B | 1.7B | 24 | 2048 |
