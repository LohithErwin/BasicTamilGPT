
import regex
import torch
import torch.nn as nn
from torch.nn import functional as F

block_size = 128
batch_size = 32
n_embd     = 192
n_head     = 6
n_layer    = 6
dropout    = 0.1
learning_rate = 3e-4
max_steps  = 5000
eval_every = 500
grad_clip  = 1.0
temperature = 0.8
top_k      = 50
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)

use_amp = device == 'cuda' and torch.cuda.is_bf16_supported()
amp_ctx = (torch.autocast(device_type='cuda', dtype=torch.bfloat16)
           if use_amp else torch.autocast(device_type='cpu', enabled=False))


with open('tamil.txt', 'r', encoding='utf-8') as f:
    text = f.read()
print(f"Text length: {len(text):,} Unicode code points")


def split_letters(s):
    return regex.findall(r'\X', s)

letters = split_letters(text)
UNK = '<UNK>'
vocab = [UNK] + sorted(set(letters))
vocab_size = len(vocab)
print(f"Text length: {len(letters):,} letters | Vocabulary: {vocab_size} unique letters")

letter_to_id = {ch: i for i, ch in enumerate(vocab)}
id_to_letter = {i: ch for i, ch in enumerate(vocab)}
unk_id = letter_to_id[UNK]

def encode(s):
    return [letter_to_id.get(c, unk_id) for c in split_letters(s)]

def decode(ids):
    return ''.join('' if i == unk_id else id_to_letter[i] for i in ids)


data = torch.tensor([letter_to_id[c] for c in letters], dtype=torch.long)
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]

assert len(train_data) > block_size + 1, "Training text is too short: add more text or lower block_size"
assert len(val_data)   > block_size + 1, "Test text is too short: add more text or lower block_size"

def get_batch(which):
    """Pick random chunks of text.
    x = the input letters, y = the same chunk shifted by one,
    so for every position the model learns: 'given x, predict y'."""
    d = train_data if which == 'train' else val_data
    starts = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i     : i + block_size]     for i in starts])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)



class SelfAttention(nn.Module):
    """Lets every letter 'look at' the letters before it
    and decide which ones matter for predicting the next one."""
    def __init__(self):
        super().__init__()
        self.qkv  = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(n_embd, dim=2)
        q = q.view(B, T, n_head, C // n_head).transpose(1, 2)
        k = k.view(B, T, n_head, C // n_head).transpose(1, 2)
        v = v.view(B, T, n_head, C // n_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                             dropout_p=dropout if self.training else 0)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(out))


class FeedForward(nn.Module):
    """A small neural network applied to each position: 'think' about what attention found."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One transformer block = attention + feed-forward (with shortcuts)."""
    def __init__(self):
        super().__init__()
        self.ln1  = nn.LayerNorm(n_embd)
        self.attn = SelfAttention()
        self.ln2  = nn.LayerNorm(n_embd)
        self.ff   = FeedForward()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class TamilGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb   = nn.Embedding(block_size, n_embd)
        self.blocks    = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_final  = nn.LayerNorm(n_embd)
        self.head      = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.token_emb.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)
        x = self.blocks(x)
        x = self.ln_final(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, vocab_size).float(), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_letters, temperature=1.0, top_k=None):
        """Write text one letter at a time."""
        for _ in range(max_new_letters):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float() / temperature
            logits[:, unk_id] = -float('inf')
            if top_k is not None:
                kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits[logits < kth_best] = -float('inf')
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


model = TamilGPT().to(device)
print(f"Model size: {sum(p.numel() for p in model.parameters())/1e6:.2f} million parameters")
print(f"Device: {device} | mixed precision: {use_amp}")


optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)

config = {'block_size': block_size, 'n_embd': n_embd, 'n_head': n_head,
          'n_layer': n_layer, 'dropout': dropout}

@torch.no_grad()
def estimate_loss():
    """Average loss on train and test data (without learning)."""
    model.eval()
    result = {}
    for which in ['train', 'val']:
        losses = []
        for _ in range(50):
            with amp_ctx:
                losses.append(model(*get_batch(which))[1].item())
        result[which] = sum(losses) / len(losses)
    model.train()
    return result

best_val_loss = float('inf')
history = {'step': [], 'train': [], 'val': []}

for step in range(max_steps + 1):
    if step % eval_every == 0 or step == max_steps:
        l = estimate_loss()
        history['step'].append(step); history['train'].append(l['train']); history['val'].append(l['val'])
        note = ''
        if l['val'] < best_val_loss:
            best_val_loss = l['val']
            torch.save({'model': model.state_dict(), 'vocab': vocab, 'config': config},
                       'best_tamil_gpt.pt')
            note = '  <- best so far, saved'
        print(f"step {step:5d} | lr {scheduler.get_last_lr()[0]:.2e} | "
              f"train loss {l['train']:.3f} | test loss {l['val']:.3f}{note}")
    if step == max_steps:
        break

    x, y = get_batch('train')
    with amp_ctx:
        _, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    scheduler.step()

print(f"Best test loss: {best_val_loss:.3f} (saved in best_tamil_gpt.pt)")

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.plot(history['step'], history['train'], label='train loss')
    plt.plot(history['step'], history['val'], label='test loss')
    plt.xlabel('step'); plt.ylabel('loss'); plt.legend(); plt.title('Tamil GPT training')
    plt.savefig('loss_chart.png', dpi=120)
    print("Saved loss chart to loss_chart.png")
except ImportError:
    print("Install matplotlib to get a loss chart: pip install matplotlib")


checkpoint = torch.load('best_tamil_gpt.pt', map_location=device)
model.load_state_dict(checkpoint['model'])
model.eval()

prompt = "தமிழ்"
start = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
with amp_ctx:
    output = model.generate(start, max_new_letters=300, temperature=temperature, top_k=top_k)
print("\n----- Generated text -----")
print(decode(output[0].tolist()))