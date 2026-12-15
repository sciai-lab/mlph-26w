"""GPT-2 small and a pretrained sparse autoencoder, for Exercise Sheet 9.

Install the dependencies once:

    pip install torch transformers datasets safetensors huggingface_hub

Usage:

    from sae_gpt2 import load, residual, corpus_tokens, KEYWORDS
    model, tok, sae = load()
    x = residual(model, tok, "The planet Mercury")   # (n_tokens, 768)

The SAE (https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted, MIT license)
was trained on the residual stream x entering block LAYER = 8 of GPT-2 small
(counting from 0), i.e. the input of model.transformer.h[8]. Its tensors,
in the notation of the sheet, are

    sae["W_enc"] = W_e  (24576, 768)    sae["b_enc"] = c  (24576,)
    sae["W_dec"] = W_d  (768, 24576)    sae["b_dec"] = b  (768,)

Column j of W_dec is the decoder direction d_j. For x of shape (..., 768),
the encoder is torch.relu((x - b) @ W_e.T + c).

To change the residual stream while the model runs, register a forward
pre-hook on model.transformer.h[LAYER]; it receives the block's input
hidden states as its first positional argument and may return a modified
tuple of arguments. During model.generate, the KV cache stores the earlier
positions: after the first forward pass, the hook receives only the newest
token, shape (batch, 1, 768), and position 0 is then no longer the
begin-of-text token.
"""

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

LAYER = 8
SAE_REPO = "jbloom/GPT2-Small-SAEs-Reformatted"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Regular expressions for the three meanings of "Mercury", applied to the
# lower-cased continuation. A continuation counts for a meaning if the
# expression matches anywhere in it.
KEYWORDS = {
    "planet": r"planet|solar|\bsun\b|orbit|nasa|venus|mars\b|telescope|astronom|galax",
    "element": r"element|metal|chemic|toxic|thermometer|liquid|mineral|compound|substance|poison|oxide|vapou?r",
    "singer": r"song|album|singer|\bband\b|music|queen|freddie|guitar|concert|vocal|lyric",
}


def load(device=DEVICE):
    """Return GPT-2 small, its tokenizer and the SAE tensors (as a dict)."""
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()
    path = hf_hub_download(SAE_REPO, f"blocks.{LAYER}.hook_resid_pre/sae_weights.safetensors")
    sae = {k: v.to(device) for k, v in load_file(path).items()}
    # The file stores the weights transposed; use the sheet's convention.
    sae["W_enc"], sae["W_dec"] = sae["W_enc"].T, sae["W_dec"].T
    return model, tok, sae


def tokenize(tok, text, device=DEVICE):
    """Token ids of `text` with GPT-2's begin-of-text token in front, shape (1, n)."""
    return torch.tensor([[tok.bos_token_id] + tok(text)["input_ids"]], device=device)


@torch.no_grad()
def residual(model, tok, text_or_ids):
    """Residual stream x entering block LAYER at every token position.

    Accepts a string or a tensor of token ids of shape (batch, n). Returns
    shape (n, 768) for a string and (batch, n, 768) for ids. The begin-of-text
    token is position 0; it behaves very differently from all other tokens,
    so leave it out of your analysis.

    The mean over the 768 components is subtracted from every vector. The SAE
    was trained on activations from the TransformerLens library, which
    removes this mean; it does not change the model's computation, because
    every block first applies a layer norm.
    """
    ids = tokenize(tok, text_or_ids) if isinstance(text_or_ids, str) else text_or_ids
    hs = model(ids, output_hidden_states=True).hidden_states[LAYER]
    hs = hs - hs.mean(-1, keepdim=True)
    return hs[0] if isinstance(text_or_ids, str) else hs


def corpus_tokens(tok, n_docs=500, ctx=128, device=DEVICE):
    """Token ids of the first n_docs documents of the Pile sample
    NeelNanda/pile-10k that have at least ctx - 1 tokens, each cut to ctx
    tokens including the begin-of-text token. Shape (n_docs, ctx)."""
    ds = load_dataset("NeelNanda/pile-10k", split="train")
    rows = []
    for ex in ds:
        ids = tok(ex["text"])["input_ids"]
        if len(ids) >= ctx - 1:
            rows.append([tok.bos_token_id] + ids[: ctx - 1])
            if len(rows) == n_docs:
                break
    return torch.tensor(rows, device=device)
