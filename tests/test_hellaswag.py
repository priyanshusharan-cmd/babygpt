import torch

from babygpt.config import ModelConfig
from babygpt.eval.hellaswag import evaluate, predict, render
from babygpt.model.gpt import GPT
from babygpt.tokenizer.bpe import BPETokenizer

TEXT = "the cat sat on the mat. "
EXAMPLE = {"ctx": "the cat sat on the", "endings": ["dog", "mat.", "sky", "car"], "label": 1}


def test_render_masks_only_the_ending():
    tok = BPETokenizer.train(TEXT * 20, vocab_size=256 + 20 + 4)
    rows, masks, label = render(EXAMPLE, tok)
    assert label == 1 and len(rows) == 4
    for row, mask in zip(rows, masks, strict=True):
        ending = tok.decode([t for t, m in zip(row, mask, strict=True) if m])
        assert ending.strip() in EXAMPLE["endings"]


def test_hellaswag_toy():
    """A model that memorised 'the cat sat on the mat.' must pick 'mat.'."""
    tok = BPETokenizer.train(TEXT * 20, vocab_size=256 + 20 + 4)
    torch.manual_seed(0)
    model = GPT(
        ModelConfig(vocab_size=tok.vocab_size, block_size=32, n_layer=2, n_head=2, d_model=32)
    )
    ids = torch.tensor([[tok.special_tokens["<|bos|>"], *tok.encode_ordinary(TEXT * 3)]])[:, :32]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(200):
        _, loss = model(ids[:, :-1], ids[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    rows, masks, label = render(EXAMPLE, tok)
    assert predict(model, rows, masks) == label
    assert evaluate(model, tok, [EXAMPLE]) == 1.0
