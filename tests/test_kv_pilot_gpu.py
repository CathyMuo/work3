"""仅用标准库检查 GPU 边界与计费契约。真实 SDPA 数值由厂内校验。"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from work3 import kv_pilot_gpu as gpu
from work3.kv_pilot_judge import audit_call


class Storage:
    """无数据的存储替身，供所有权、形状和字节断言使用。"""

    def __init__(self, shape, size=2):
        self.shape = shape
        self.size = size
        self.ptr = id(self)
        self.extra = 0

    def numel(self):
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    def untyped_storage(self):
        return self

    def element_size(self):
        return self.size

    def nbytes(self):
        return self.size * self.numel() + self.extra

    def data_ptr(self):
        return self.ptr

    def storage_offset(self):
        return 0

    def is_contiguous(self):
        return True


def cache(width):
    shape = (2, 4, width, 128)
    return SimpleNamespace(layers=[
        SimpleNamespace(keys=Storage(shape), values=Storage(shape)) for _ in range(28)
    ])


class BackendContract(unittest.TestCase):
    def test_padding_and_physical_width(self):
        batch = [range(2050), range(2081)]
        full = gpu.Layout.make(batch, True)
        compact = gpu.Layout.make(batch, False)
        self.assertEqual(full.lengths, (2049, 2080))
        self.assertEqual(full.padding, (127, 96))
        self.assertEqual(compact.padding, (31, 0))
        self.assertEqual(full.width, full.cache_width)
        self.assertEqual(full.width, compact.cache_width * 4)
        self.assertEqual(compact.cache_width % 32, 0)
        for bad in ([], [range(1024)], [range(2050), range(4096)],
                    [range(2049)] * 17, [range(16385)] * 3):
            with self.assertRaises(ValueError):
                gpu.Layout.make(bad, False)

    def test_real_storage_required(self):
        expected = 2 * 28 * 2 * 4 * 512 * 128 * 2
        kv = cache(512)
        self.assertEqual(gpu._cache_bytes(kv, 2, 512), expected)
        with self.assertRaises(RuntimeError):
            gpu._cache_bytes(kv, 2, 128)
        kv.layers[0].keys.extra = 1024
        with self.assertRaises(RuntimeError):
            gpu._cache_bytes(kv, 2, 512)
        kv.layers[0].keys = kv.layers[4].values
        with self.assertRaises(RuntimeError):
            gpu._cache_bytes(kv, 2, 512)

    def test_absolute_positions_and_physical_writes(self):
        engine = object.__new__(gpu.Engine)
        engine.model = MagicMock()
        lengths, mask = MagicMock(), MagicMock()
        writes = list(range(512, 640))
        state = gpu._State(SimpleNamespace(get_seq_length=lambda: 515), lengths, mask, writes, 42, {})
        engine._step(state, 71, 3, 512)
        args = engine.model.call_args.kwargs
        self.assertIs(args["position_ids"], lengths[:, None] + 3)
        lengths.__getitem__.return_value.__add__.assert_called_with(3)
        self.assertEqual(args["cache_position"], [515])
        mask.__getitem__.assert_called_once_with((slice(None), None, None, slice(None, 516)))
        self.assertEqual(args["input_ids"], 71)
        self.assertFalse(args["output_attentions"])
        with self.assertRaises(RuntimeError):
            engine._step(state, 71, 2, 512)

    def test_eos_and_error_gates(self):
        self.assertEqual(gpu._through_eos([1, 2, 3], (2, 4)), [1, 2])
        self.assertEqual(gpu._through_eos([1, 3], (2, 4)), [1, 3])
        gpu._validate_errors(1, .125, .5)
        for errors in ((1.1, 0, 0), (0, .126, 0), (0, .1, .51), (0, float("nan"), 0)):
            with self.assertRaises(RuntimeError):
                gpu._validate_errors(*errors)

    def test_billed_execution_with_substitute_tensors(self):
        engine = object.__new__(gpu.Engine)
        engine.torch = MagicMock()
        engine.torch.cuda.memory_allocated.return_value = 1
        engine.gpu = "替身"
        engine.tokenizer = MagicMock()
        engine.tokenizer.batch_decode.return_value = ["", "回答"]
        batch = [range(2050), range(2081)]
        layout = gpu.Layout.make(batch, False)
        width = layout.cache_width
        state = gpu._State(
            cache(width), Storage((2,), 8), Storage((2, width + 128), 1),
            Storage((128,), 8), Storage((2, 1), 8),
            dict(swaps=224, invalid=0, pool_checks=[5] * 28, temporary_index_bytes=4096)
        )
        engine._prefill = MagicMock(return_value=state)

        def generate(state_arg, layout_arg, meter):
            self.assertIs(state_arg.last, state.last)
            self.assertEqual(layout_arg, layout)
            state_arg.cache = cache(width + 3)
            return [[1], [2, 3, 1]], 1, 2

        engine._generate = generate
        with patch.object(gpu, "_Meter") as meter:
            meter.return_value.report.return_value = dict(
                observe_s=.1, select_s=.1, move_s=.1, prefill_s=.4, ttft_s=.8, decode_s=.5,
                peak_bytes=200_000_000, selection_peak_bytes=180_000_000,
                decode_peak_bytes=170_000_000
            )
            texts, counts, stats, _ = engine._measure(batch, layout, "joint", 0)
        self.assertEqual(texts, ["", "回答"])
        self.assertEqual(stats["valid_samples"], 2)
        self.assertEqual(stats["last_input_bytes"], 16)
        self.assertEqual(stats["nonempty_samples"], 1)
        self.assertEqual(stats["decode_slots"], 6)
        self.assertEqual(stats["generated_tokens"], 4)
        audit_call([{"ids": row} for row in batch], "joint", 0, counts, stats, False)


if __name__ == "__main__":
    unittest.main()
