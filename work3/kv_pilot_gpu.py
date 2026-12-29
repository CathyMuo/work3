"""Qwen2.5 四卡分题的单卡后端。仅在 Engine 构造时加载离线 GPU 依赖。"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


PAGE = 32
LIMIT = 128
CHECK_STEPS = 4
SWAP_ARMS = ("mean", "diagonal", "joint")


@dataclass(frozen=True)
class Layout:
    lengths: tuple[int, ...]
    width: int
    cache_width: int
    padding: tuple[int, ...]

    @classmethod
    def make(cls, batch, dense):
        lengths = tuple(len(row) - 1 for row in batch)
        if not lengths or min(lengths) < 1024:
            raise ValueError("每题须有至少 1024 个真实前缀词元和最后一个提示词元")
        width = (max(lengths) + 127) // 128 * 128
        if len(batch) > 16 or width * len(batch) > 32768 or width * 8 > min(lengths) * 9:
            raise ValueError("批大小、填充或总物理长度超限")
        # 各组均保留首个真实页，故紧排后仅有该页内的左填充。
        padding = tuple(width - n if dense else (width - n) % PAGE for n in lengths)
        return cls(lengths, width, width if dense else width // 4, padding)


def _through_eos(row, eos):
    for pos, token in enumerate(row):
        if token in eos:
            return row[:pos + 1]
    return row


def _owned_bytes(tensors):
    """拒绝切片、扩大视图或多个指向同一底层存储的张量。"""
    pointers = set()
    total = 0
    for tensor in tensors:
        storage = tensor.untyped_storage()
        size = storage.nbytes()
        ptr = storage.data_ptr()
        if (not tensor.is_contiguous() or tensor.storage_offset() or ptr in pointers
                or size != tensor.numel() * tensor.element_size()):
            raise RuntimeError("缓存或元数据未紧排，或仍共享旧存储")
        total += size
        pointers.add(ptr)
    return total


def _cache_bytes(cache, batch_size, width):
    tensors = [t for layer in cache.layers for t in (layer.keys, layer.values)]
    if len(tensors) != 2 * 28 or any(
        tuple(t.shape) != (batch_size, 4, width, 128) or t.element_size() != 2 for t in tensors
    ):
        raise RuntimeError("物理 KV 层数、头数、宽度或精度与冻结规格不符")
    return _owned_bytes(tensors)


def _validate_errors(max_abs, rmse, top1_gap):
    bounds = ((max_abs, 1.0), (rmse, 0.125), (top1_gap, 0.5))
    if not all(math.isfinite(x) and 0 <= x <= limit for x, limit in bounds):
        raise RuntimeError(f"逐步校验失败，最大绝对差 {max_abs}，最大均方根差 {rmse}，首选差 {top1_gap}")


class _Meter:
    """事件统一在阶段末读取。显存按分配器的实际分配峰值，另记保留峰值。"""

    def __init__(self, cuda):
        self.cuda = cuda
        self.events = []
        self.peaks = {}
        self.reserved = 0
        self.selection_extra = 0
        cuda.reset_peak_memory_stats()
        self.start = self.mark()

    def mark(self):
        event = self.cuda.Event(enable_timing=True)
        event.record()
        return event

    @contextmanager
    def timer(self, name):
        start = self.mark()
        yield
        self.events.append((name, start, self.mark()))

    def finish_phase(self, name):
        peak = self.cuda.max_memory_allocated()
        self.peaks[name] = max(self.peaks.get(name, 0), peak)
        self.reserved = max(self.reserved, self.cuda.max_memory_reserved())
        self.cuda.reset_peak_memory_stats()
        return peak

    def report(self, prefilled, first, end):
        values = dict(observe=0.0, select=0.0, move=0.0)
        for name, start, stop in self.events:
            values[name] += start.elapsed_time(stop) / 1000
        prefill = self.start.elapsed_time(prefilled) / 1000
        return {
            "prefill_s": max(0.0, prefill - sum(values.values())),
            "observe_s": values["observe"], "select_s": values["select"], "move_s": values["move"],
            "ttft_s": self.start.elapsed_time(first) / 1000,
            "decode_s": prefilled.elapsed_time(end) / 1000,
            "peak_bytes": max(self.peaks.values()), "peak_reserved_bytes": self.reserved,
            "decode_peak_bytes": self.peaks["decode"],
            "selection_peak_bytes": self.peaks.get("selection", 0),
            "selection_extra_bytes": self.selection_extra,
            "prefill_peak_bytes": self.peaks["prefill"],
        }


@dataclass
class _State:
    cache: object
    lengths: object
    mask: object
    writes: object
    last: object
    checks: dict


class Engine:
    def __init__(self, model_path, rank):
        import torch
        import transformers
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from transformers import AutoTokenizer, DynamicCache, Qwen2ForCausalLM
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

        if transformers.__version__ != "4.56.2" or not Path(model_path).is_dir():
            raise RuntimeError("需使用 Transformers 4.56.2 与本地模型目录")
        if rank not in range(4) or torch.cuda.device_count() != 4:
            raise RuntimeError("需恰好可见四张卡")
        torch.cuda.set_device(rank)
        torch.cuda.set_per_process_memory_fraction(0.92, rank)
        self.device = torch.device("cuda", rank)
        self.gpu = torch.cuda.get_device_name(rank)
        if "H800" not in self.gpu or not torch.cuda.is_bf16_supported():
            raise RuntimeError("本协议要求四张支持 BF16 的 H800")
        self.torch = torch
        self.flash = lambda: sdpa_kernel(SDPBackend.FLASH_ATTENTION)
        self.cache_class = DynamicCache
        self.rotate = apply_rotary_pos_emb
        torch.backends.cuda.matmul.allow_tf32 = False
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=False, local_files_only=True
        )
        self.model = Qwen2ForCausalLM.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True, attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
        ).to(self.device).eval().requires_grad_(False)
        self.cfg = cfg = self.model.config
        if ((cfg.model_type, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads,
             cfg.hidden_size, cfg._attn_implementation) != ("qwen2", 28, 28, 4, 3584, "sdpa")
                or any(kind != "full_attention" for kind in cfg.layer_types)
                or self.model.dtype != torch.bfloat16):
            raise RuntimeError("模型须为 Qwen2.5-7B-Instruct、全注意力、BF16、SDPA")
        eos = self.model.generation_config.eos_token_id
        self.eos = tuple(eos) if isinstance(eos, list) else (eos,)
        if not self.eos or any(not isinstance(t, int) or not 0 <= t < cfg.vocab_size for t in self.eos):
            raise RuntimeError("缺少有效的生成终止符")
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.eos[0]

    def _long(self, values):
        return self.torch.tensor(values, device=self.device, dtype=self.torch.long)

    def _attention(self, layer, hidden, rope, layout, offset, dense):
        """只对有效片段做完整因果注意力，投影和前馈仍按整批计算。"""
        torch = self.torch
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (*x.shape[:2], -1, attn.head_dim)
        q = attn.q_proj(x).view(shape).transpose(1, 2)
        k = attn.k_proj(x).view(shape).transpose(1, 2)
        v = attn.v_proj(x).view(shape).transpose(1, 2)
        del x
        q, k = self.rotate(q, k, *rope)
        output = torch.zeros_like(hidden)
        # 禁止数学内核回退。未经填充的片段与原模型具有相同因果边界。
        with self.flash():
            for i, n in enumerate(layout.lengths):
                valid = (slice(i, i + 1), slice(None), slice(-n, None))
                values = torch.nn.functional.scaled_dot_product_attention(
                    q[valid], k[valid], v[valid], is_causal=True, enable_gqa=True, scale=attn.scaling
                )
                output[i, -n:] = values.transpose(1, 2).reshape(n, -1)
                del values
        end = layout.width - offset
        window = None if dense else q[:, :, end - 64:end].clone()
        del q
        return hidden + attn.o_proj(output), window, k, v

    def _select(self, layer, window, k, v, lengths, arm, offset, meter):
        from .kv_pilot_pages import select_pages

        torch = self.torch
        attn = layer.self_attn
        n = k.shape[-2]
        meter.finish_phase("prefill")
        before = torch.cuda.memory_allocated()
        pages, stats = select_pages(
            window, k, v, lengths, arm, offset, attn.o_proj.weight,
            layer_idx=attn.layer_idx, layers=self.cfg.num_hidden_layers, timer=meter.timer
        )
        if pages.shape != (len(lengths), 4, n // 128) or pages.dtype != torch.long:
            raise RuntimeError("页数、共享组或索引类型异常")
        with meter.timer("select"):
            first = (n - lengths[:, None]) // PAGE
            tail = torch.arange(n // PAGE - 3, n // PAGE, device=self.device)
            invalid = (
                (pages[..., 0] != first).sum() + (pages[..., -3:] != tail).sum()
                + (pages[..., 1:] <= pages[..., :-1]).sum() + stats["invalid"]
            )
            audit = torch.stack((stats["swaps"], invalid, stats["pool_check"]))
            pages = pages.clamp(0, n // PAGE - 1)
        peak = meter.finish_phase("selection")
        meter.selection_extra = max(meter.selection_extra, peak - before)
        return pages, audit

    def _pack(self, cache, i, k, v, pages):
        """同一 KV 头下的全部查询头复用紧排页，无常驻页表。"""
        scratch = 0
        if pages is not None:
            slots = self.torch.arange(PAGE, device=self.device)
            indices = (pages[..., None] * PAGE + slots).flatten(2)
            scratch = _owned_bytes((pages, slots, indices))
            gather = indices[..., None].expand(-1, -1, -1, k.shape[-1])
            k = k.gather(2, gather)
            v = v.gather(2, gather)
        cache.update(k, v, i)
        # 首次写入可能源自转置投影，所有臂均在搬运阶段确保存储连续。
        layer = cache.layers[i]
        layer.keys = layer.keys.contiguous()
        layer.values = layer.values.contiguous()
        return scratch

    def _prefill(self, batch, layout, arm, offset, meter, witness=None):
        torch = self.torch
        n, width = layout.width, layout.cache_width
        lengths = self._long(layout.lengths)
        inputs = self._long([[self.pad_id] * (n - len(row) + 1) + list(row[:-1]) for row in batch])
        positions = (torch.arange(n, device=self.device) + lengths[:, None] - n).clamp_min_(0)
        model = self.model.model
        hidden = model.embed_tokens(inputs)
        rope = model.rotary_emb(hidden, positions)
        del inputs, positions
        cache = self.cache_class(config=self.cfg)
        audits = []
        scratch = 0
        for i, layer in enumerate(model.layers):
            hidden, window, k, v = self._attention(layer, hidden, rope, layout, offset, arm == "dense")
            pages = None
            if window is not None:
                pages, audit = self._select(layer, window, k, v, lengths, arm, offset, meter)
                audits.append(audit)
            # 仅额外校验复算保留完整副本与同集掩码，正常推理不持有。
            if witness is not None:
                full, masks = witness
                full.update(k, v, i)
                visible = torch.zeros((len(batch), 4, n // PAGE), device=self.device, dtype=torch.bool)
                visible.scatter_(2, pages, True)
                visible = visible.repeat_interleave(PAGE, dim=-1)
                visible &= torch.arange(n, device=self.device) >= (n - lengths[:, None, None])
                masks.append(torch.nn.functional.pad(visible, (0, CHECK_STEPS), value=True))
                del visible
            with meter.timer("move"):
                scratch = max(scratch, self._pack(cache, i, k, v, pages))
            del k, v, window, pages
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        del hidden, rope
        checks = {"swaps": 0, "invalid": 0, "pool_checks": [0] * 28, "temporary_index_bytes": scratch}
        if audits:
            counts = torch.stack(audits).tolist()
            checks.update(swaps=sum(a[0] for a in counts), invalid=sum(a[1] for a in counts),
                          pool_checks=[a[2] for a in counts])
            expected = 4 * len(batch) if arm in SWAP_ARMS else 0
            if checks["invalid"] or any(a[0] != expected for a in counts):
                raise RuntimeError("选页越界、保护页缺失、非有限值或实际交换次数不合规")
        mask = torch.arange(width + LIMIT, device=self.device) >= self._long(layout.padding)[:, None]
        writes = torch.arange(width, width + LIMIT, device=self.device)
        last = self._long([[row[-1]] for row in batch])
        return _State(cache, lengths, mask, writes, last, checks)

    def _step(self, state, token, step, width):
        if state.cache.get_seq_length() != width + step:
            raise RuntimeError("物理缓存写位不连续")
        out = self.model(
            input_ids=token, attention_mask=state.mask[:, None, None, :width + step + 1],
            position_ids=state.lengths[:, None] + step,
            cache_position=state.writes[step:step + 1], past_key_values=state.cache,
            use_cache=True, logits_to_keep=1, output_attentions=False,
        )
        return out.logits[:, -1].float()

    def _generate(self, state, layout, meter):
        torch = self.torch
        done = torch.zeros(len(layout.lengths), device=self.device, dtype=torch.bool)
        finite = []
        output = []
        token = state.last
        eos = self._long(self.eos)
        for step in range(LIMIT):
            logits = self._step(state, token, step, layout.cache_width)
            finite.append(torch.isfinite(logits).all())
            token = logits.argmax(-1, keepdim=True)
            del logits
            output.append(token)
            done |= (token == eos).any(-1)
            if step == 0:
                first = meter.mark()
            if done.all().item():
                break
        end = meter.mark()
        if not torch.stack(finite).all().item():
            raise RuntimeError("生成 logits 出现非有限值")
        ids = torch.cat(output, dim=1).tolist()
        return [_through_eos(row, self.eos) for row in ids], first, end

    def _measure(self, batch, layout, arm, offset):
        cuda = self.torch.cuda
        cuda.synchronize()
        baseline = cuda.memory_allocated()
        start = time.perf_counter()
        meter = _Meter(cuda)
        state = self._prefill(batch, layout, arm, offset, meter)
        width = layout.cache_width
        b = len(batch)
        kv = _cache_bytes(state.cache, b, width)
        meta = _owned_bytes((state.lengths, state.mask, state.writes))
        # 最后一个提示词元是首次解码的公共输入，单列其存储，计入分配峰值。
        last_bytes = _owned_bytes((state.last,))
        bytes_per_token = 2 * 28 * 4 * 128 * 2
        if kv != bytes_per_token * b * width or meta != 8 * b + b * (width + LIMIT) + 8 * LIMIT:
            raise RuntimeError("实测缓存或元数据字节与预期不一致")
        prefilled = meter.mark()
        meter.finish_phase("prefill")
        ids, first, end = self._generate(state, layout, meter)
        counts = [len(row) for row in ids]
        final = _cache_bytes(state.cache, b, width + max(counts))
        meter.finish_phase("decode")
        cuda.synchronize()
        texts = self.tokenizer.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        elapsed = time.perf_counter() - start
        stats = {
            **state.checks, **meter.report(prefilled, first, end),
            "gpu": self.gpu, "batch_size": b, "valid_samples": b,
            "nonempty_samples": sum(bool(text.strip()) for text in texts),
            "prompt_tokens": sum(layout.lengths) + b, "padded_prefix_tokens": layout.width * b,
            "prefix_width": layout.width, "cache_width": width,
            "baseline_bytes": baseline, "kv_bytes": kv, "metadata_bytes": meta,
            "last_input_bytes": last_bytes,
            "persistent_bytes": kv + meta, "index_bytes": 0, "final_kv_bytes": final,
            "dense_kv_bytes": bytes_per_token * b * layout.width,
            "padding_bytes": bytes_per_token * sum(layout.padding),
            "generated_tokens": sum(counts), "decode_steps": max(counts), "decode_slots": max(counts) * b,
            "total_s": elapsed, "end_to_end_tokens_per_s": sum(counts) / elapsed,
            "validation": None,
        }
        stats["tokens_per_s"] = sum(counts) / stats["decode_s"]
        stats["prefill_tokens_per_s"] = sum(layout.lengths) / sum(
            stats[key] for key in ("prefill_s", "observe_s", "select_s", "move_s")
        )
        return texts, counts, stats, ids

    def _masked_step(self, witness, layout, token, step):
        """保持完整 K/V 的独立参考，逐层将所选组页展开到各查询头。"""
        cache, masks = witness
        model = self.model.model
        hidden = model.embed_tokens(token)
        positions = self._long([[n + step] for n in layout.lengths])
        physical = self._long([layout.width + step])
        rope = model.rotary_emb(hidden, positions)
        for layer, mask in zip(model.layers, masks):
            visible = mask[:, :, None, :layout.width + step + 1].repeat_interleave(7, dim=1)
            hidden = layer(
                hidden, attention_mask=visible, position_ids=positions, past_key_values=cache,
                use_cache=True, cache_position=physical, position_embeddings=rope
            )
        return self.model.lm_head(model.norm(hidden))[:, -1].float()

    def _original(self, batch, tokens):
        """原模独立前向。每题无填充，原始提示含最后一个词元，由 HF 自定位置。"""
        rows = []
        with self.flash():
            for i, row in enumerate(batch):
                out = self.model(input_ids=self._long([row]), use_cache=True, logits_to_keep=1)
                values = [out.logits[:, -1].float()]
                for token in tokens[:-1]:
                    out = self.model(input_ids=token[i:i + 1], past_key_values=out.past_key_values,
                                     use_cache=True, logits_to_keep=1)
                    values.append(out.logits[:, -1].float())
                rows.append(self.torch.stack(values))
                del out
        return self.torch.cat(rows, dim=1)

    def _verify(self, batch, layout, arm, offset, generated):
        torch = self.torch
        cuda = torch.cuda
        cuda.synchronize()
        start = time.perf_counter()
        meter = _Meter(cuda)
        witness = None if arm == "dense" else (self.cache_class(config=self.cfg), [])
        state = self._prefill(batch, layout, arm, offset, meter, witness)
        outputs, references, teachers = [], [], []
        token = state.last
        for step in range(CHECK_STEPS):
            logits = self._step(state, token, step, layout.cache_width)
            outputs.append(logits)
            if witness is not None:
                references.append(self._masked_step(witness, layout, token, step))
            token = logits.argmax(-1, keepdim=True)
            teachers.append(token)
        replay = torch.cat(teachers, dim=-1).tolist()
        if any(actual[:CHECK_STEPS] != tested[:len(actual)] for actual, tested in zip(generated, replay)):
            raise RuntimeError("额外校验复算与实测前四步不一致")
        actual = torch.stack(outputs)
        reference = self._original(batch, teachers) if witness is None else torch.stack(references)
        diff = actual - reference
        max_abs = diff.abs().max().item()
        rmse = diff.square().mean(-1).sqrt().max().item()
        top1_gap = (reference.amax(-1) - reference.gather(
            -1, actual.argmax(-1, keepdim=True)
        ).squeeze(-1)).max().item()
        _validate_errors(max_abs, rmse, top1_gap)
        meter.finish_phase("verify")
        cuda.synchronize()
        return {
            "kind": "original" if witness is None else "masked", "passed": True, "steps": CHECK_STEPS,
            "peak_bytes": max(meter.peaks.values()), "seconds": time.perf_counter() - start,
            "max_abs": max_abs, "rmse": rmse, "top1_gap": top1_gap,
            "absolute_starts": list(layout.lengths), "physical_start": layout.cache_width,
        }

    def run(self, batch, arm, offset, validate=False):
        from .kv_pilot_pages import COMPRESSED

        if (arm not in ("dense", *COMPRESSED) or offset not in (0, 16, 32)
                or (arm == "dense" and offset) or (validate and (arm not in ("dense", "joint") or offset))):
            raise ValueError("未冻结的对照、观察窗或校验组合")
        layout = Layout.make(batch, arm == "dense")
        if max(layout.lengths) + LIMIT > self.cfg.max_position_embeddings:
            raise ValueError("生成末位超出模型上下文")
        with self.torch.inference_mode():
            texts, counts, stats, ids = self._measure(batch, layout, arm, offset)
            if validate:
                stats["validation"] = self._verify(batch, layout, arm, offset, ids)
        return texts, counts, stats
