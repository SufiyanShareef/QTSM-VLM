"""Integration tests for QTSMSmolVLMWrapper and QTSMMoondream2Wrapper.

Uses lightweight PyTorch mock models mirroring the exact Hugging Face
SmolVLM (vision_model -> connector -> inputs_merger -> text_model) and
Moondream2 (classic & modular) interfaces, including multi-step KV-cache
decoding to verify attention_mask, position_ids, and cache_position alignment.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import QTSMMoondream2Wrapper, QTSMSmolVLMWrapper
from src.pruner import QueryGuidedTokenPruner


class _DummyCache:
    """Minimal KV cache tracking sequence length across prefill + decode."""

    def __init__(self, seq_len: int = 0) -> None:
        self._seq_len = seq_len

    def get_seq_length(self) -> int:
        return self._seq_len

    def advance(self, n: int) -> None:
        self._seq_len += n


class _DummyTextModel(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_dim: int = 64) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.recorded_prefill_shapes = []
        self.recorded_decode_checks = []

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.Tensor] = None,
        past_key_values: Optional[_DummyCache] = None,
        **_: Any,
    ) -> SimpleNamespace:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_tokens(input_ids)

        cur_len = inputs_embeds.shape[1]
        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        expected_total = past_len + cur_len

        if attention_mask is not None:
            assert attention_mask.shape == (inputs_embeds.shape[0], expected_total), (
                f"attention_mask mismatch: got {attention_mask.shape}, "
                f"expected {(inputs_embeds.shape[0], expected_total)}"
            )
        if position_ids is not None:
            assert position_ids.shape == (inputs_embeds.shape[0], cur_len), (
                f"position_ids mismatch: got {position_ids.shape}, "
                f"expected {(inputs_embeds.shape[0], cur_len)}"
            )
        if cache_position is not None:
            assert cache_position.shape == (cur_len,)
            if past_len > 0:
                assert int(cache_position[0].item()) == past_len, (
                    f"cache_position {cache_position} != past_len {past_len}"
                )

        if past_len == 0:
            self.recorded_prefill_shapes.append(tuple(inputs_embeds.shape))
        else:
            self.recorded_decode_checks.append((past_len, cur_len, attention_mask.shape[1]))

        if past_key_values is not None:
            past_key_values.advance(cur_len)

        return SimpleNamespace(last_hidden_state=self.proj(inputs_embeds))


class _DummySmolVLMCore(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        hidden_dim: int = 64,
        image_token_id: int = 99,
    ) -> None:
        super().__init__()
        self.image_token_id = image_token_id
        self.vision_model = nn.Linear(16, 32)
        self.connector = nn.Linear(32, hidden_dim)
        self.text_model = _DummyTextModel(vocab_size=vocab_size, hidden_dim=hidden_dim)

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        pixel_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # pixel_values: (B, N_v, 16) -> (B, N_v, hidden_dim)
        return self.connector(self.vision_model(pixel_values))

    def inputs_merger(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        image_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        merged = inputs_embeds.clone()
        img_mask = input_ids == self.image_token_id
        merged[img_mask] = image_hidden_states.reshape(-1, merged.shape[-1]).to(
            dtype=merged.dtype
        )
        return merged

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_attention_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.Tensor] = None,
        past_key_values: Optional[_DummyCache] = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.text_model.get_input_embeddings()(input_ids)
            if pixel_values is not None:
                vis = self.get_image_features(pixel_values, pixel_attention_mask)
                inputs_embeds = self.inputs_merger(input_ids, inputs_embeds, vis)

        return self.text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
            past_key_values=past_key_values,
            **kwargs,
        )


class _DummySmolVLMForConditionalGeneration(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_dim: int = 64) -> None:
        super().__init__()
        self.config = SimpleNamespace(image_token_id=99)
        self.model = _DummySmolVLMCore(vocab_size=vocab_size, hidden_dim=hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, **kwargs: Any) -> SimpleNamespace:
        out = self.model(**kwargs)
        logits = self.lm_head(out.last_hidden_state)
        return SimpleNamespace(logits=logits)

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 3,
        **_: Any,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            bsz, prompt_len, _ = inputs_embeds.shape
            device = inputs_embeds.device
        else:
            assert input_ids is not None
            bsz, prompt_len = input_ids.shape
            device = input_ids.device

        if attention_mask is None:
            attention_mask = torch.ones((bsz, prompt_len), dtype=torch.long, device=device)

        cache = _DummyCache(0)
        pos_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        cache_pos = torch.arange(prompt_len, dtype=torch.long, device=device)

        out = self.forward(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            past_key_values=cache,
        )

        generated = []
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_tok)

        cur_mask = attention_mask
        for step in range(1, max_new_tokens):
            cur_mask = torch.cat(
                [cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=1
            )
            step_pos = torch.full((bsz, 1), prompt_len + step - 1, dtype=torch.long, device=device)
            step_cache_pos = torch.tensor([prompt_len + step - 1], dtype=torch.long, device=device)
            out = self.forward(
                input_ids=next_tok,
                pixel_values=None,
                attention_mask=cur_mask,
                position_ids=step_pos,
                cache_position=step_cache_pos,
                past_key_values=cache,
            )
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_tok)

        return torch.cat(generated, dim=1)


class _DummyMoondreamClassic(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_dim: int = 64) -> None:
        super().__init__()
        self.vision_encoder = nn.Linear(16, hidden_dim)
        self.text_model = _DummyTextModel(vocab_size=vocab_size, hidden_dim=hidden_dim)
        self.text_model.generate = self._text_generate
        self.last_input_embeds_shape = None

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        return self.vision_encoder(image)

    def input_embeds(
        self, prompt: str, image_embeds: torch.Tensor, tokenizer: Any
    ) -> torch.Tensor:
        toks = tokenizer(prompt, return_tensors="pt")["input_ids"].to(image_embeds.device)
        txt_emb = self.text_model.get_input_embeddings()(toks)
        merged = torch.cat([image_embeds, txt_emb], dim=1)
        self.last_input_embeds_shape = tuple(merged.shape)
        return merged

    def _text_generate(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, **_: Any
    ) -> torch.Tensor:
        assert inputs_embeds.shape[:2] == attention_mask.shape
        return torch.zeros((inputs_embeds.shape[0], 3), dtype=torch.long)


class _DummyMoondreamModular(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_dim: int = 64) -> None:
        super().__init__()
        self._vis_enc = nn.Linear(16, hidden_dim)
        # Match vikhyatk/moondream2 main where text.wte is an nn.Parameter
        self.text = nn.ParameterDict({"wte": nn.Parameter(torch.randn(vocab_size, hidden_dim))})
        self.last_prefill_tokens = None
        self.model = self

    def _run_vision_encoder(self, image: torch.Tensor) -> torch.Tensor:
        return self._vis_enc(image)

    def _prefill(self, img_embs: torch.Tensor) -> SimpleNamespace:
        self.last_prefill_tokens = img_embs.shape[0] if img_embs.ndim == 2 else img_embs.shape[1]
        return SimpleNamespace(pos=self.last_prefill_tokens, caches=[])

    def encode_image(self, image: torch.Tensor) -> SimpleNamespace:
        img_embs = self._run_vision_encoder(image)
        return self._prefill(img_embs)

    def query(
        self, encoded: SimpleNamespace, question: str = "", **kwargs: Any
    ) -> Dict[str, Any]:
        del question, kwargs
        return {"answer": "ok", "encoded_pos": encoded.pos}


class _DummyTokenizer:
    def __call__(self, prompt: str, return_tensors: str = "pt") -> Dict[str, torch.Tensor]:
        n = max(2, len(prompt.split()))
        return {"input_ids": torch.arange(1, n + 1, dtype=torch.long).unsqueeze(0)}


class TestModelWrappers(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)

    def _make_smolvlm_inputs(
        self, bsz: int = 1, n_vis: int = 64, n_txt: int = 12, image_token_id: int = 99
    ) -> Dict[str, torch.Tensor]:
        # [2 prefix text tokens] + [n_vis image slots] + [n_txt - 2 question tokens]
        prefix = torch.tensor([[10, 11]]).expand(bsz, -1)
        vis_slots = torch.full((bsz, n_vis), image_token_id, dtype=torch.long)
        suffix = torch.arange(20, 20 + (n_txt - 2), dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        input_ids = torch.cat([prefix, vis_slots, suffix], dim=1)
        attention_mask = torch.ones_like(input_ids)
        pixel_values = torch.randn(bsz, n_vis, 16)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
        }

    def test_smolvlm_prepare_pruned_inputs_and_generate(self) -> None:
        model = _DummySmolVLMForConditionalGeneration(hidden_dim=64)
        n_vis, n_txt = 64, 12
        inputs = self._make_smolvlm_inputs(bsz=1, n_vis=n_vis, n_txt=n_txt)

        for rho in (0.0, 0.50, 0.70, 0.85):
            expected_k = max(1, math.floor(round((1.0 - rho) * n_vis, 9)))
            expected_len = expected_k + n_txt
            pruner = QueryGuidedTokenPruner(
                hidden_dim=64,
                pruning_ratio=rho,
                training_free=True,
                use_spatial_smoothing=True,
            )
            wrapper = QTSMSmolVLMWrapper(model, pruner)
            prepared = wrapper.prepare_pruned_inputs(**inputs)

            self.assertEqual(prepared["inputs_embeds"].shape, (1, expected_len, 64))
            self.assertEqual(prepared["attention_mask"].shape, (1, expected_len))
            self.assertEqual(prepared["position_ids"].shape, (1, expected_len))
            self.assertEqual(prepared["cache_position"].shape, (expected_len,))
            self.assertTrue(
                torch.equal(
                    prepared["position_ids"][0],
                    torch.arange(expected_len, dtype=torch.long),
                )
            )
            self.assertIsNotNone(wrapper.last_telemetry)
            self.assertEqual(wrapper.last_telemetry.num_visual_tokens_before, n_vis)
            self.assertEqual(wrapper.last_telemetry.num_visual_tokens_after, expected_k)
            self.assertEqual(wrapper.last_telemetry.seq_len_after, expected_len)

            gen_out = wrapper.generate(**inputs, max_new_tokens=3)
            self.assertEqual(gen_out.shape, (1, 3))

    def test_smolvlm_hook_mode_prefill_and_multistep_decode(self) -> None:
        model = _DummySmolVLMForConditionalGeneration(hidden_dim=64)
        n_vis, n_txt = 64, 10
        inputs = self._make_smolvlm_inputs(bsz=2, n_vis=n_vis, n_txt=n_txt)

        pruner = QueryGuidedTokenPruner(
            hidden_dim=64,
            pruning_ratio=0.75,
            training_free=False,
            proj_dim=32,
            use_spatial_smoothing=True,
        )
        wrapper = QTSMSmolVLMWrapper(model, pruner)
        wrapper.attach_hooks()
        self.assertTrue(wrapper.is_hooked)

        # Call raw model.generate() directly; hook prunes prefill and aligns decode steps.
        gen_out = model.generate(**inputs, max_new_tokens=3)
        self.assertEqual(gen_out.shape, (2, 3))

        expected_k = 16
        expected_len = expected_k + n_txt
        self.assertEqual(model.model.text_model.recorded_prefill_shapes[-1], (2, expected_len, 64))
        # Two decode steps recorded after prefill with aligned KV-cache lengths
        self.assertEqual(
            model.model.text_model.recorded_decode_checks[-2:],
            [(expected_len, 1, expected_len + 1), (expected_len + 1, 1, expected_len + 2)],
        )

        # Detaching hooks restores unpruned prefill length
        wrapper.detach_hooks()
        self.assertFalse(wrapper.is_hooked)
        model.generate(**inputs, max_new_tokens=2)
        self.assertEqual(model.model.text_model.recorded_prefill_shapes[-1], (2, n_vis + n_txt, 64))

    def test_smolvlm_batched_left_padding_and_uneven_visual_counts(self) -> None:
        model = _DummySmolVLMForConditionalGeneration(hidden_dim=64)
        # Sample 0 has 16 image tokens (2 left pads), Sample 1 has 16 image tokens (no pad)
        ids_0 = torch.tensor([[0, 0] + [99] * 16 + [10, 11, 12, 13]])
        ids_1 = torch.tensor([[10, 11] + [99] * 16 + [12, 13, 14, 15]])
        input_ids = torch.cat([ids_0, ids_1], dim=0)
        attention_mask = torch.cat(
            [
                torch.tensor([[0, 0] + [1] * 20]),
                torch.tensor([[1] * 22]),
            ],
            dim=0,
        )
        pixel_values = torch.randn(2, 16, 16)

        pruner = QueryGuidedTokenPruner(pruning_ratio=0.5, training_free=True)
        wrapper = QTSMSmolVLMWrapper(model, pruner)
        prepared = wrapper.prepare_pruned_inputs(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
        )
        # 8 visual kept + 6 non-image slots = 14
        self.assertEqual(prepared["inputs_embeds"].shape, (2, 14, 64))
        # Left pad zeros on sample 0 must remain [0, 0, 1, ..., 1]
        self.assertEqual(prepared["attention_mask"][0, :2].tolist(), [0, 0])
        self.assertEqual(prepared["position_ids"][0, :3].tolist(), [0, 0, 0])
        self.assertEqual(prepared["position_ids"][0, -1].item(), 11)

    def test_moondream2_classic_and_modular_wrappers(self) -> None:
        tok = _DummyTokenizer()
        pruner = QueryGuidedTokenPruner(
            hidden_dim=64, pruning_ratio=0.75, training_free=True
        )

        # 1. Classic backend
        classic_model = _DummyMoondreamClassic(hidden_dim=64)
        classic_wrapper = QTSMMoondream2Wrapper(classic_model, pruner, tokenizer=tok)
        out_classic = classic_wrapper.generate(
            image=torch.randn(1, 64, 16), prompt="What is in this image?"
        )
        self.assertEqual(out_classic.shape, (1, 3))
        # 64 -> 16 visual + 7 formatted prompt tokens ("Question: ... Answer:") = 23
        self.assertEqual(classic_model.last_input_embeds_shape, (1, 23, 64))
        self.assertEqual(classic_wrapper.last_telemetry.num_visual_tokens_after, 16)

        # 2. Modular 2025+ backend
        modular_model = _DummyMoondreamModular(hidden_dim=64)
        modular_wrapper = QTSMMoondream2Wrapper(modular_model, pruner, tokenizer=tok)
        out_modular = modular_wrapper.generate(
            image=torch.randn(64, 16), prompt="Read the sign"
        )
        self.assertEqual(out_modular["encoded_pos"], 16)
        self.assertEqual(modular_model.last_prefill_tokens, 16)

    def test_smolvlm_layer0_qk_and_special_token_filtering(self) -> None:
        model = _DummySmolVLMForConditionalGeneration(hidden_dim=64)
        # Attach a mock GQA Layer-0 (4 query heads, 2 kv heads, head_dim=16)
        attn = SimpleNamespace(
            head_dim=16,
            q_proj=nn.Linear(64, 64, bias=False),
            k_proj=nn.Linear(64, 32, bias=False),
        )
        layer0 = SimpleNamespace(input_layernorm=nn.LayerNorm(64), self_attn=attn)
        model.model.text_model.layers = [layer0]
        model.model.image_seq_len = 64

        mock_processor = SimpleNamespace(
            tokenizer=SimpleNamespace(all_special_ids=[0, 1, 10, 11, 99])
        )
        # 2 * 64 = 128 visual tokens + [10, 11] excluded template tokens + 4 question tokens
        input_ids = torch.tensor([[10] + [99] * 128 + [11, 21, 22, 23, 24]])
        attention_mask = torch.ones_like(input_ids)
        pixel_values = torch.randn(1, 128, 16)

        pruner = QueryGuidedTokenPruner(pruning_ratio=0.5, training_free=True)
        wrapper = QTSMSmolVLMWrapper(
            model, pruner, processor=mock_processor, use_llm_layer0=True
        )
        prepared = wrapper.prepare_pruned_inputs(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
        )
        # 64 kept visual tokens + 6 non-visual tokens = 70
        self.assertEqual(prepared["inputs_embeds"].shape, (1, 70, 64))
        self.assertEqual(wrapper.tile_shape, (8, 8))
        # Excluded special template IDs [10, 11] should leave only 4 question tokens
        self.assertEqual(wrapper.last_telemetry.num_text_tokens, 4)

    def test_smolvlm_query_text_override(self) -> None:
        model = _DummySmolVLMForConditionalGeneration(hidden_dim=64)

        class _QueryMockTok:
            all_special_ids = [0, 1, 99]

            def __call__(
                self, text: str, add_special_tokens: bool = False, return_tensors: str = "pt"
            ) -> Dict[str, torch.Tensor]:
                del add_special_tokens, return_tensors
                n = len(text.split())
                return {"input_ids": torch.arange(30, 30 + n, dtype=torch.long).unsqueeze(0)}

        input_ids = torch.tensor([[10] + [99] * 64 + [11, 21, 22, 23, 24, 25, 26]])
        attention_mask = torch.ones_like(input_ids)
        pixel_values = torch.randn(1, 64, 16)

        pruner = QueryGuidedTokenPruner(
            pruning_ratio=0.5, scoring_mode="norm_guided", training_free=True
        )
        wrapper = QTSMSmolVLMWrapper(model, pruner, processor=_QueryMockTok())
        out = wrapper.generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            query_text="Read the sign",
            max_new_tokens=2,
        )
        self.assertEqual(out.shape, (1, 2))
        self.assertEqual(wrapper.last_telemetry.num_text_tokens, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
