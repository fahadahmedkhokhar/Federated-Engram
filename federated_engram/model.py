"""Frozen Qwen3 with a trainable conditional memory residual."""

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


class QwenEngram(nn.Module):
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
            raise ValueError("Expected a Qwen3 or Qwen3.8 Transformers checkpoint")
        if config.layer >= text_config.num_hidden_layers:
            raise ValueError("Configured Engram insertion layer is outside the text decoder")
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_id, revision=config.revision)
        self.backbone = loader.from_pretrained(
            config.model_id, config=backbone_config, revision=config.revision,
            use_safetensors=True, torch_dtype=dtype, device_map={"": self.device},
        )
        self.backbone.requires_grad_(False).eval()
        self.memory = Engram(config, text_config.hidden_size).to(self.device)
        self._normalized = lru_cache(maxsize=8192)(self._normalize_token)
        self._hashed = lru_cache(maxsize=32768)(self._hash_ngram)

    def _hash_ngram(self, suffix: tuple[int, ...]) -> tuple[int, int]:
        payload = b"".join(len(piece).to_bytes(4, "big") + piece
                           for piece in map(self._normalized, suffix))
        slot = (len(suffix) - 2) * 2
        return tuple(int.from_bytes(hashlib.blake2b(
            payload, digest_size=8, person=bytes([index])
        ).digest(), "big") % self.config.rows for index in (slot, slot + 1))

    def _normalize_token(self, token: int) -> bytes:
        if token in self.tokenizer.all_special_ids:
            return f"special:{token}".encode()
        piece = self.tokenizer.convert_ids_to_tokens(token)
        piece = piece.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")
        normalized = " ".join(unicodedata.normalize("NFKC", piece).casefold().split())
        return ("text:" + (normalized or " ")).encode()

    def indexes(self, sequences: list[list[int]]) -> torch.Tensor:
        length = max(map(len, sequences))
        rows = []
        for sequence in sequences:
            hashes = [[-1, -1, -1, -1]] if sequence else []
            for end in range(1, len(sequence)):
                bigram = self._hashed(tuple(sequence[end - 1:end + 1]))
                trigram = self._hashed(tuple(sequence[end - 2:end + 1])) if end >= 2 else (-1, -1)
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
                return self.backbone.get_output_embeddings()(hidden[positions])
            return self.backbone(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits

    def batch(self, sequences: list[list[int]]):
        indexes = self.indexes(sequences)
        length = indexes.size(1)
        ids = torch.full(
            (len(sequences), length), self.tokenizer.pad_token_id,
            dtype=torch.long, device=self.device,
        )
        mask = torch.zeros_like(ids)
        for row, sequence in enumerate(sequences):
            ids[row, :len(sequence)] = torch.tensor(sequence, device=self.device)
            mask[row, :len(sequence)] = 1
        return ids, mask, indexes
