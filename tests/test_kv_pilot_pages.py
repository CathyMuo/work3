"""标准库核对页边界、因果可见性和三个目标的差别。"""

from statistics import fmean
from types import SimpleNamespace
import unittest

from work3 import kv_pilot_pages as pages


class Rows(list):
    """单个交换候选的标量行替身，按张量同样的轴执行归约。"""

    def clamp_min(self, floor):
        return Rows(max(floor, x) for x in self)

    def square(self):
        return Rows(x * x for x in self)

    def __truediv__(self, mass):
        return Rows(x / y for x, y in zip(self, mass))

    def __sub__(self, other):
        return Rows(x - y for x, y in zip(self, other))

    def __getitem__(self, key):
        if isinstance(key, tuple):
            assert len(key) == 3 and key[0] is Ellipsis and key[2] == slice(None)
            return Rows(super().__getitem__(key[1]))
        return super().__getitem__(key)

    def sum(self, dim):
        assert dim == -2
        return Rows(map(sum, zip(*self)))

    def unflatten(self, dim, shape):
        assert dim == -1 and shape[0] == -1 and len(self) % shape[1] == 0
        return Rows(self[i:i + shape[1]] for i in range(0, len(self), shape[1]))

    def mean(self, dim):
        assert dim == -1
        if isinstance(self[0], list):
            return Rows(map(fmean, self))
        return fmean(self)

    def amax(self, dim):
        assert dim == -1
        return max(self)


class PageTest(unittest.TestCase):
    def test_all_arms_and_layers_match_physical_budget(self):
        self.assertEqual(len(set(pages.COMPRESSED)), 10)
        self.assertEqual(pages.EXCHANGE, ("mean", "diagonal", "joint"))
        for arm in pages.COMPRESSED:
            for width in (2048, 6144, 16384):
                for layer in range(28):
                    keep, tail = pages.page_budget(width, arm, layer, 28)
                    self.assertEqual(keep * pages.PAGE * 4, width)
                    self.assertGreaterEqual(keep - tail - 1, pages.DROP)
                    self.assertGreaterEqual(tail, 3)
                    if arm != "pyramid":
                        self.assertEqual(tail, 3)
        self.assertEqual(pages.page_budget(8192, "pyramid", 27, 28), (64, 33))

    def test_left_padding_and_causality(self):
        n = 6144
        for padding in (0, 1, 31, 32, 63, 65, 512):
            first = padding // pages.PAGE
            protected = [i for i in range(n // pages.PAGE)
                         if pages._protected(i, first, n // pages.PAGE, pages.TAIL)]
            self.assertEqual(protected, [first, 189, 190, 191])
            self.assertEqual(padding - protected[0] * 32, padding % 32)
            for offset in pages.OFFSETS:
                for query in range(n - offset - pages.WINDOW, n - offset):
                    self.assertIn(query // pages.PAGE, protected)
                    self.assertFalse(pages._visible(padding - 1, padding, query))
                    self.assertTrue(pages._visible(padding, padding, query))
                    self.assertTrue(pages._visible(query, padding, query))
                    self.assertFalse(pages._visible(query + 1, padding, query))

    def test_worst_head_after_averaging_positions(self):
        # 两个头的高误差落在不同位置。先取逐位置最大值会得到错误的结果。
        mass = Rows([.5] * 128)
        numerator = Rows([0, 2] * 32 + [1, 0] * 32)
        self.assertEqual(pages._loss(numerator, mass, "mean"), 3)
        self.assertEqual(pages._loss(numerator, mass, "joint"), 7)
        self.assertEqual(pages._loss(numerator, mass, "diagonal"), 7)

    def test_cancellation_and_denominator(self):
        mass = Rows([.5] * 64)
        signed = Rows([(1 - 1)**2] * 64)
        diagonal = Rows([1**2 + (-1)**2] * 64)
        self.assertEqual(pages._loss(signed, mass, "joint"), 0)
        self.assertEqual(pages._loss(diagonal, mass, "diagonal"), 16)
        self.assertEqual(pages._loss(diagonal, Rows([.25] * 64), "diagonal"), 64)

    def test_signed_projection_uses_all_eight_blocks(self):
        vector = Rows([0.] * 128)
        for block in range(8):
            vector[16 * block + block] = block + 1
        self.assertEqual(pages._project(vector), [1, -2, 3, -4, 5, -6, 7, -8] + [0.] * 8)

    def test_bad_inputs_rejected_before_device_import(self):
        def tensor(*shape):
            return SimpleNamespace(shape=shape, ndim=len(shape))

        q, kv, lengths = tensor(2, 28, 64, 128), tensor(2, 4, 2048, 128), tensor(2)
        for args in ((q, kv, kv, lengths, "joint", 1, None),
                     (q, kv, kv, lengths, "laprox", 0, tensor(4, 4)),
                     (q, kv, kv, lengths, "dense", 0, None),
                     (q, kv, kv, tensor(1), "joint", 0, None),
                     (tensor(2, 27, 64, 128), kv, kv, lengths, "joint", 0, None),
                     (tensor(2, 28, 2048, 128), kv, kv, lengths, "joint", 0, None)):
            with self.assertRaises(ValueError):
                pages.select_pages(*args)
        for length in (0, 896, 2049):
            with self.assertRaises(ValueError):
                pages.page_budget(length, "snap", 0, 28)
