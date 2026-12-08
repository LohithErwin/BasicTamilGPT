# Tamil GPT: a tiny Tamil language model built from scratch

A small GPT-style language model that learns to write Tamil, written in a single, fully commented Python file. It is meant for learning how LLMs work, not as a production model.

The model reads Tamil text one letter at a time and learns to predict the next letter. After training, it can generate new Tamil text from a prompt.

## Features

- **Tamil-aware tokenizer:** splits text into visible Tamil letters (grapheme clusters), so `கி` is one token, not `க` + `ி`
- **Small GPT model:** a decoder-only transformer with 6 layers and about 2.7M parameters by default
- **Unknown-letter handling:** prompts with letters that weren't in the training text don't crash
- **Learning-rate schedule:** cosine decay
- **Best-model checkpoint:** keeps the model with the lowest test loss
- **Better sampling:** temperature and top-k
- **Weight tying, gradient clipping and mixed precision (bfloat16 on supported GPUs)**
- **Loss chart:** saved as `loss_chart.png` after training

## Files

| File | What it does |
|---|---|
| `get_tamil_data.py` | Downloads Tamil text from AI4Bharat's Sangraha dataset into `tamil.txt` |
| `tamil_gpt.py` | Builds the tokenizer and model, trains it, saves the best model and generates text |

## Requirements

- Python 3.9 or newer
- An NVIDIA GPU is recommended. A CPU works too, but it's slower.

Install the packages:

```bash
pip install torch regex matplotlib datasets
```

For GPU training, install the CUDA build of PyTorch using the command from [pytorch.org](https://pytorch.org/get-started/locally/), for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Check that the GPU is detected:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Quick start

**1. Get Tamil text**

```bash
python get_tamil_data.py
```

This creates `tamil.txt`. You can also use your own Tamil text: put it in a file called `tamil.txt` (UTF-8 encoding).

**2. Train and generate**

```bash
python tamil_gpt.py
```

While training, it prints progress like this:

```
step   500 | lr 2.93e-04 | train loss 1.812 | test loss 1.834  <- best so far, saved
```

At the end, it prints Tamil text generated from the prompt `தமிழ்`.

## Output files

| File | Description |
|---|---|
| `best_tamil_gpt.pt` | The best model (weights, vocabulary and settings) |
| `loss_chart.png` | Train and test loss over time |

## Settings

Edit the values at the top of `tamil_gpt.py`:

| Setting | Default | Meaning |
|---|---|---|
| `block_size` | 128 | How many letters the model sees at once |
| `batch_size` | 32 | Text pieces per training step |
| `n_embd` | 192 | Size of each letter's vector |
| `n_head` | 6 | Attention heads |
| `n_layer` | 6 | Transformer blocks |
| `max_steps` | 5000 | Number of training steps |
| `learning_rate` | 3e-4 | Starting learning rate |
| `temperature` | 0.8 | Lower is safer, higher is more creative |
| `top_k` | 50 | Pick only from the 50 most likely next letters |

To use a different prompt, change `prompt = "தமிழ்"` near the end of the file.

**A bigger model for a GPU with 8 GB or more** (needs about 50 MB of text or more):

```python
block_size = 256
batch_size = 64
n_embd     = 384
n_layer    = 6
max_steps  = 10000
```

## Training time (approximate)

| Hardware | Default settings (5000 steps) |
|---|---|
| 2-core CPU | ~50 min |
| Laptop CPU (4–8 cores) | ~15–30 min |
| RTX 3050 / Colab T4 | ~3–6 min |
| RTX 4090 / A100 | ~1–2 min |

Training time depends on `max_steps`, not on the size of `tamil.txt`.

## How it works

1. **Load text:** read `tamil.txt`.
2. **Tokenize:** split it into Tamil letters and give each a number.
3. **Split:** 90% for training, 10% for testing.
4. **Model:** letter and position embeddings → 6 transformer blocks (self-attention + feed-forward) → a score for each possible next letter.
5. **Train:** guess the next letter, measure the error (loss), adjust the weights, and repeat.
6. **Generate:** pick the next letter by probability, add it, and repeat.

## Reading the loss

- **Starting loss** is about 4–5 (random guessing).
- **Both losses falling** means the model is learning.
- **Train loss falling while test loss rises** means it's overfitting (memorising). Add more text, or use a smaller model or more dropout.

## Expected quality

| Amount of Tamil text | Rough result |
|---|---|
| ~10 KB | Random or repetitive text |
| ~1 MB | Basic Tamil letter and word patterns |
| ~10 MB | Recognisable Tamil words and short phrases |
| 100 MB+ | Better sentence structure, within the limits of a small model |

This is a small learning model. It won't answer questions or hold conversations like ChatGPT.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Training text is too short` | Add more text to `tamil.txt` or lower `block_size` |
| `CUDA out of memory` | Lower `batch_size` or `n_embd` |
| `Device: cpu` on a GPU machine | Install the CUDA build of PyTorch (see Requirements) |
| `UnicodeDecodeError` | Save `tamil.txt` with UTF-8 encoding |

## Next steps

- Use a subword tokenizer (SentencePiece/BPE) instead of single letters
- Train on more and cleaner Tamil text
- Fine-tune on Tamil question–answer pairs to make it follow instructions

## Credits

- Training data: [Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) by AI4Bharat
- Model design based on the GPT architecture, in the style of Andrej Karpathy's nanoGPT
