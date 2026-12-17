"""Text tower of the vision-language models: KOS-V5-Instruct + the model's trained LoRA.

As KOS-V5-Retriever is used: the causal mask is replaced by a padding-only (bidirectional)
mask, and the sentence embedding is the attention-masked mean of the last hidden states,
L2-normalized ([n, 2560]). The 3.7B base runs in bfloat16 by default (as in training and the
CT evaluation; the thesis MR evaluation ran it in float32) and is downloaded from Hugging Face
at a pinned revision; the LoRA adapter (and tokenizer) ship with each Strata model in
its ``text_adapter/`` folder. Tokenization: right padding to the longest sentence of each
batch, truncation at 512 tokens.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

KOS_BASE = "Kentucky-Open-Science/KOS-V5-Instruct"
# Weights identical to the revision used in training (f61a4165); this revision also carries
# rope_theta at the top level of config.json.
KOS_BASE_REVISION = "b62946d3de353589fafd13bfdaee677e9bcc6508"
MAX_LENGTH = 512
TEXT_DIM = 2560


class KOSTextEncoder(nn.Module):
    """``list[str] -> [n, 2560]`` L2-normalized sentence embeddings."""

    def __init__(self, adapter_dir: str, base: str = KOS_BASE, revision: str | None = KOS_BASE_REVISION,
                 cache_dir: str | None = None, token: str | bool | None = None,
                 dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        from peft import PeftModel
        from transformers import AutoModel, AutoTokenizer

        model = AutoModel.from_pretrained(base, revision=revision, dtype=dtype,
                                          cache_dir=cache_dir, token=token)
        self.backbone = PeftModel.from_pretrained(model, adapter_dir).eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = 0
        self.tokenizer.padding_side = "right"

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    @torch.no_grad()
    def forward(self, sentences: list[str]) -> torch.Tensor:
        t = self.tokenizer(list(sentences), max_length=MAX_LENGTH, padding="longest",
                           truncation=True, return_tensors="pt")
        ids, am = t["input_ids"].to(self.device), t["attention_mask"].to(self.device)
        dt = self.backbone.get_input_embeddings().weight.dtype
        # padding-only additive mask (no causal mask): every token sees every non-pad token
        mask = (1.0 - am[:, None, None, :].to(dt)) * torch.finfo(dt).min
        h = self.backbone(input_ids=ids, attention_mask={"full_attention": mask},
                          use_cache=False).last_hidden_state
        m = am.unsqueeze(-1).to(h.dtype)
        mean = ((h * m).sum(1) / m.sum(1).clamp(min=1.0)).float()
        return F.normalize(mean, dim=1)
