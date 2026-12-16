"""Frozen causal language models with a trainable conditional memory residual.

Memory rows are addressed by hashed word n-grams of the decoded text, not by tokenizer
pieces, so a row denotes the same context for every backbone in a heterogeneous federation.
"""

import hashlib
import unicodedata
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)

from .config import MemoryConfig


def hash_words(words: tuple[str, ...], rows: int) -> tuple[int, int]:
    """Two independent row addresses for a word bigram (slots 0, 1) or trigram (slots 2, 3)."""
    payload = b"".join(len(word.encode()).to_bytes(4, "big") + word.encode() for word in words)
    slot = (len(words) - 2) * 2
    return tuple(int.from_bytes(hashlib.blake2b(
        payload, digest_size=8, person=bytes([index])
    ).digest(), "big") % rows for index in (slot, slot + 1))


def special_ids(tokenizer) -> set[int]:
    """Named special tokens plus added tokens flagged special (Phi-4 lists <|end|> only there)."""
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    return set(tokenizer.all_special_ids) | {index for index, token in added.items() if token.special}


class Engram(nn.Module):
    def __init__(self, config: MemoryConfig, hidden_size: int):
        super().__init__()
        self.shared = nn.Parameter(torch.zeros(config.shape))
        self.private = nn.Parameter(torch.empty(config.shape))
        nn.init.normal_(self.private, std=0.02)
        self.key = nn.Linear(8 * config.width, hidden_size, bias=False)
        self.value = nn.Linear(8 * config.width, hidden_size, bias=False)
        self.conv = nn.Conv1d(hidden_size, hidden_size, 3, groups=hidden_size, bias=False)

    def forward(self, hidden, indexes):
        slots = torch.arange(4, device=indexes.device)
        mask = indexes.ge(0).unsqueeze(-1)
        indexes = indexes.clamp_min(0)
        shared = (self.shared[slots, indexes] * mask).flatten(-2)
        private = (self.private[slots, indexes] * mask).flatten(-2)
        embedding = torch.cat((shared, private), dim=-1)
        key = F.rms_norm(self.key(embedding), (hidden.size(-1),))
        query = F.rms_norm(hidden.float(), (hidden.size(-1),))
        gate = ((query * key).sum(-1, keepdim=True) / hidden.size(-1)**0.5).sigmoid()
        value = (gate * self.value(embedding)).transpose(1, 2)
        residual = self.conv(F.pad(value, (2, 0))).transpose(1, 2)
        return hidden + residual.to(hidden.dtype)


SPECIAL = "\x00"  # Chat-template special tokens differ across backbones; they only end a word.


def complete_words(texts) -> list[tuple[str, ...]]:
    """After each token's text, the words completed so far (NFKC, casefolded).

    Word characters accumulate until whitespace, a special token or punctuation ends the word;
    each punctuation character is a word of its own. Replacement characters from partial
    UTF-8 byte tokens are skipped.
    """
    words, buffer, states = [], "", []

    def flush():
        nonlocal buffer
        if buffer:
            words.append(unicodedata.normalize("NFKC", buffer).casefold())
            buffer = ""

    for text in texts:
        for char in text:
            if char == "\ufffd":
                continue
            if char.isalnum() or char == "_":
                buffer += char
            else:
                flush()
                if not (char == SPECIAL or char.isspace()):
                    words.append(unicodedata.normalize("NFKC", char).casefold())
        states.append(tuple(words[-3:]))
    return states


class QwenEngram(nn.Module):
    """A frozen decoder (Qwen3, Phi-3/4, Granite, Llama-style) with an Engram residual."""

    def __init__(self, config: MemoryConfig, device: str, *, mixed_precision: bool = False):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        backbone_config = AutoConfig.from_pretrained(config.model_id, revision=config.revision)
        if backbone_config.model_type == "qwen3":
            loader = AutoModelForCausalLM
            text_config = backbone_config
            dtype = torch.bfloat16 if mixed_precision else torch.float32
        elif backbone_config.model_type == "qwen3_5":
            from transformers import Qwen3_5ForConditionalGeneration

            loader = Qwen3_5ForConditionalGeneration
            text_config = backbone_config.text_config
            dtype = "auto"
        else:
            # Decoder-only checkpoints that expose model.layers (Phi-3/4, Granite, Llama, Mistral).
            loader = AutoModelForCausalLM
            text_config = backbone_config
            dtype = torch.bfloat16 if mixed_precision else torch.float32
        if config.layer >= text_config.num_hidden_layers:
            raise ValueError("Configured Engram insertion layer is outside the text decoder")
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_id, revision=config.revision)
        self.backbone = loader.from_pretrained(
            config.model_id, config=backbone_config, revision=config.revision,
            use_safetensors=True, torch_dtype=dtype, device_map={"": self.device},
        )
        self.backbone.requires_grad_(False).eval()
        self.memory = Engram(config, text_config.hidden_size).to(self.device)
        # Granite divides logits by logits_scaling; the selected-position path must match.
        self.logits_scaling = float(getattr(text_config, "logits_scaling", None) or 1.0)
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        if self.tokenizer.eos_token_id is None or self.pad_id is None:
            raise ValueError("The tokenizer needs an end-of-sequence token")
        self._special = special_ids(self.tokenizer)
        self._text = lru_cache(maxsize=65536)(self._token_text)
        self._hashed = lru_cache(maxsize=65536)(hash_words)

    def _token_text(self, token: int) -> str:
        if token in self._special:
            return SPECIAL
        return self.tokenizer.decode([token], clean_up_tokenization_spaces=False)

    def indexes(self, sequences: list[list[int]]) -> torch.Tensor:
        length = max(map(len, sequences))
        rows = []
        for sequence in sequences:
            hashes = []
            for words in complete_words(map(self._text, sequence)):
                bigram = self._hashed(words[-2:], self.config.rows) if len(words) >= 2 else (-1, -1)
                trigram = self._hashed(words, self.config.rows) if len(words) >= 3 else (-1, -1)
                hashes.append([*bigram, *trigram])
            hashes.extend([[-1] * 4 for _ in range(length - len(sequence))])
            rows.append(hashes)
        return torch.tensor(rows, dtype=torch.long, device=self.device).reshape(len(sequences), length, 4)

    def forward(self, input_ids, attention_mask, indexes, *, positions=None):
        def inject(_module, _inputs, output):
            if isinstance(output, tuple):
                return (self.memory(output[0], indexes), *output[1:])
            return self.memory(output, indexes)

        decoder = self.backbone.model
        if self.backbone.config.model_type == "qwen3_5":
            decoder = decoder.language_model
        layer = decoder.layers[self.config.layer]
        with layer.register_forward_hook(inject):
            if positions is not None:
                hidden = decoder(
                    input_ids=input_ids, attention_mask=attention_mask, use_cache=False
                ).last_hidden_state
                return self.backbone.get_output_embeddings()(hidden[positions]) / self.logits_scaling
            return self.backbone(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits

    def batch(self, sequences: list[list[int]]):
        indexes = self.indexes(sequences)
        length = indexes.size(1)
        ids = torch.full(
            (len(sequences), length), self.pad_id,
            dtype=torch.long, device=self.device,
        )
        mask = torch.zeros_like(ids)
        for row, sequence in enumerate(sequences):
            ids[row, :len(sequence)] = torch.tensor(sequence, device=self.device)
            mask[row, :len(sequence)] = 1
        return ids, mask, indexes
