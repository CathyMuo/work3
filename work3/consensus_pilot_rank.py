"""同答类的条件增量、交叉拟合与同池选择器。推理接口只接收题面和模型输出。"""

import itertools
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from statistics import fmean

from work3.continual_rlvr_data import digest, rational

K = 8
CAP = 768
RATES = (0.001, 0.003)
METHOD = "conditional"
BASELINES = ("majority", "probability", "cluster", "direct", "pooled", "z", "shuffle")
LEARNED = ("direct", "pooled", "z", "shuffle", METHOD)
ALL_ARMS = BASELINES + (METHOD,)
# 零除、单位、区间、符号值和含义不明的空格数字都拒绝。
NUMBER = re.compile(r"[+-]?\\(?:d|t)?frac\{[+-]?\d+\}\{[+-]?\d+\}|"
                    r"[+-]?(?:\d+/\d+|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d*)?|\.\d+)")
TOKEN = re.compile(r"\\[a-zA-Z]+|[a-zA-Z]+|\d+(?:\.\d+)?|[=+*/^()-]")
OPS = {"+", "-", "*", "/", "^", "=", r"\times", r"\div", r"\cdot", r"\frac", r"\sqrt"}


def final_box(text):
    """取最后一个完整框。末尾仅有不闭合的新框时，回到上一个完整框。"""
    for match in reversed(list(re.finditer(r"\\boxed\{", text))):
        depth = 1
        for i in range(match.end(), len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if not depth:
                return match.start(), text[match.end():i]
    return len(text), ""


def parsed(text):
    _, box = final_box(text)
    if re.search(r"\d\s+\d", box):
        return None
    answer = rational(box)
    return str(answer) if answer is not None else None


@dataclass(frozen=True)
class Route:
    words: tuple
    numbers: dict
    equations: frozenset
    operations: frozenset
    length: int
    logprob: float


def strip_route(question, sample, answer):
    """删除模型自己的末答、同值数值及照抄的题干。只对可投票解提取特征。"""
    start, boxed = final_box(sample["text"])
    body = sample["text"][:start].replace(question, " ")
    body = re.sub(r"(?i)\b(?:therefore|thus|hence|the final answer is|the answer is)\b", " ", body)
    body = body.replace(r"\,", "").replace(r"\left", "").replace(r"\right", "")
    boxed = boxed.strip()
    if boxed.startswith("\\"):
        body = body.replace(boxed, " ")
    numbers = {}
    target = abs(Fraction(answer))

    def mask(match):
        value = rational(match[0])
        sign = match[0][0] if match[0][0] in "+-" else ""
        if value is not None and abs(value) == target:
            return sign + " "
        if value is not None:
            context = body[max(0, match.start() - 9):match.end() + 9]
            numbers.setdefault(str(value), (match.start() / max(len(body), 1), context))
        return match[0]

    clean = NUMBER.sub(mask, body)
    words = tuple(TOKEN.findall(clean.lower()))
    equations = frozenset("eq:" + " ".join(words[max(0, i - 4):i + 5])
                          for i, token in enumerate(words) if token == "=" and 0 < i < len(words) - 1)
    ops = [token for token in words if token in OPS]
    triples = frozenset("op:" + " ".join(triple) for triple in zip(ops, ops[1:], ops[2:]))
    return Route(words, numbers, equations, triples, sample["length"], sample["logprob"])


def group_routes(question, samples):
    if len(samples) != K:
        raise ValueError("每题每种子应有八解")
    groups = defaultdict(list)
    for sample in samples:
        answer = parsed(sample["text"])
        if answer is not None:
            groups[answer].append(strip_route(question, sample, answer))
    return dict(sorted(groups.items(), key=lambda item: digest(item[0])))


def build_idf(pools):
    counts = Counter()
    for groups in pools.values():
        fragments = set()
        for routes in groups.values():
            for route in routes:
                fragments.update(route.operations)
                fragments.update(route.equations)
        counts.update(fragments)
    return {fragment: 1 + math.log((1 + len(pools)) / (1 + count))
            for fragment, count in counts.items()}


def overlap(a, b, idf):
    def weight(items):
        return math.fsum(idf.get(key, 1.) for key in items)
    return weight(a & b) / weight(a | b) if a or b else 0.


def pair_features(a, b, idf):
    common = a.numbers.keys() & b.numbers.keys()
    first = min((max(a.numbers[v][0], b.numbers[v][0]) for v in common), default=1.)
    contexts = sum(a.numbers[v][1] != b.numbers[v][1] for v in common)
    prefix = sum(1 for _ in itertools.takewhile(lambda pair: pair[0] == pair[1], zip(a.words, b.words)))
    return (overlap(a.operations, b.operations, idf), overlap(a.equations, b.equations, idf),
            1. - first, contexts / max(1, len(common)), prefix / max(1, len(a.words), len(b.words)))


def cluster_votes(routes, idf):
    """仅合并同答且算式 Jaccard 至少一半的连通分量。"""
    labels = list(range(len(routes)))
    for i, j in itertools.combinations(range(len(routes)), 2):
        if overlap(routes[i].equations, routes[j].equations, idf) >= .5:
            labels = [labels[i] if label == labels[j] else label for label in labels]
    return len(set(labels))


@dataclass(frozen=True)
class Candidate:
    answer: str
    votes: int
    probability: float
    clusters: int
    z: tuple
    pairs: tuple

    @property
    def shared(self):
        return fmean(x[0] for x in self.pairs) if self.pairs else 0.


def candidates(groups, idf):
    valid = sum(map(len, groups.values()))
    choices = []
    for answer, routes in groups.items():
        logprobs = [r.logprob for r in routes]
        z = (1., len(routes) / K, valid / K, len(groups) / K,
             fmean(r.length for r in routes) / CAP, fmean(logprobs), max(logprobs))
        pairs = tuple(pair_features(a, b, idf) for a, b in itertools.combinations(routes, 2))
        choices.append(Candidate(answer, len(routes), sum(math.exp(p) for p in logprobs),
                                 cluster_votes(routes, idf), z, pairs))
    return choices


def dot(weights, vector):
    if len(weights) != len(vector):
        raise ValueError("线性头特征维数不符")
    return sum(a * b for a, b in zip(weights, vector))


def train_linear(examples, rate, seed, *, pair):
    """按题批量 AdamW。二元头每个同答类等权。多元头保留固定零 logit 的全错类。"""
    examples = [question for question in examples if question]
    if not examples:
        raise ValueError("缺少可拟合的题或同答解对")
    if pair and len({label for question in examples for _, label, _ in question}) < 2:
        raise ValueError("同答二元头训练折缺正确或错误标签")
    dim = len(examples[0][0][0])
    weights, first, second = [0.] * dim, [0.] * dim, [0.] * dim
    rng = random.Random(seed)
    step = 0
    for _ in range(10):
        rng.shuffle(examples)
        for offset in range(0, len(examples), 128):
            batch = examples[offset:offset + 128]
            gradient = [0.] * dim
            for question in batch:
                logits = [dot(weights, row[0]) for row in question]
                if pair:
                    probs = [1 / (1 + math.exp(-score)) for score in logits]
                else:
                    shift = max(0., max(logits))
                    values = [math.exp(score - shift) for score in logits]
                    denom = math.exp(-shift) + sum(values)
                    probs = [value / denom for value in values]
                for (features, label, factor), prob in zip(question, probs):
                    residual = (prob - label) * factor
                    for j, value in enumerate(features):
                        gradient[j] += residual * value
            step += 1
            for j, value in enumerate(gradient):
                g = value / len(batch)
                first[j] = .9 * first[j] + .1 * g
                second[j] = .999 * second[j] + .001 * g * g
                update = first[j] / (1 - .9 ** step) / (math.sqrt(second[j] / (1 - .999 ** step)) + 1e-8)
                weights[j] -= rate * (update + .01 * weights[j])
    if not all(map(math.isfinite, weights)):
        raise ValueError("线性头权重非有限")
    return weights


def fit_pairs(data, gold, rate, seed):
    rows = []
    for key, choices in data.items():
        eligible = [c for c in choices if c.pairs]
        rows.append([(c.z, x, int(c.answer == gold[key]), 1 / (len(eligible) * len(c.pairs)))
                     for c in eligible for x in c.pairs])
    shuffled = [x for question in rows for _, x, _, _ in question]
    random.Random(seed + 100).shuffle(shuffled)
    models = {}
    for mode in ("xz", "z", "shuffle"):
        examples = []
        for question in rows:
            features = []
            for z, x, label, weight in question:
                if mode == "shuffle":
                    x = shuffled.pop()
                features.append((z if mode == "z" else z + x, label, weight))
            examples.append(features)
        models[mode] = train_linear(examples, rate, seed, pair=True)
    return models


def features(c, heads):
    """同容量直接头使用 x,z 的未经条件相减的分数。另给汇聚原始 x 的强线。"""
    base = dot(heads["z"], c.z)
    raw = [dot(heads["xz"], c.z + x) for x in c.pairs]
    residual = [value - base for value in raw]
    shuffled = [dot(heads["shuffle"], c.z + x) - base for x in c.pairs]

    def aggregate(values):
        return (fmean(values), min(values), 0.) if values else (0., 0., 1.)

    pooled = tuple(v for column in zip(*c.pairs) for v in (fmean(column), min(column)))
    return {METHOD: c.z + aggregate(residual), "direct": c.z + aggregate(raw),
            "shuffle": c.z + aggregate(shuffled), "z": c.z,
            "pooled": c.z + (pooled or (0.,) * 10) + (float(not c.pairs),)}


def fit(pools, gold, rate, seed):
    if len(pools) < 5 or set(pools) != set(gold):
        raise ValueError("五折题键或标签缺失")
    order = sorted(pools, key=lambda key: digest("consensus.fold|" + key))
    examples = {arm: [] for arm in LEARNED}
    for fold in range(5):
        held = order[fold::5]
        held_keys = set(held)
        train = {key: value for key, value in pools.items() if key not in held_keys}
        idf = build_idf(train)
        heads = fit_pairs({k: candidates(v, idf) for k, v in train.items()},
                          {k: gold[k] for k in train}, rate, seed)
        for key in held:
            items = [(features(c, heads), int(c.answer == gold[key])) for c in candidates(pools[key], idf)]
            for arm in LEARNED:
                examples[arm].append([(vectors[arm], label, 1.) for vectors, label in items])
    ranking = {arm: train_linear(rows, rate, seed, pair=False) for arm, rows in examples.items()}
    idf = build_idf(pools)
    data = {k: candidates(v, idf) for k, v in pools.items()}
    shared = sorted(c.shared for choices in data.values() for c in choices if c.pairs)
    if not shared or shared[0] == shared[-1]:
        raise ValueError("拟合区共享强度无方差，分层不可测")
    return dict(idf=idf, heads=fit_pairs(data, gold, rate, seed), ranking=ranking,
                threshold=shared[math.ceil(.75 * len(shared)) - 1])


def predict(groups, models, rates):
    """返回无标签选择和机制读数。同分时按规范答案的 SHA-256 排序。"""
    primary = models[rates[METHOD]]
    choices = candidates(groups, primary["idf"])
    if not choices:
        return {arm: None for arm in ALL_ARMS}, []
    scores = {"majority": [c.votes for c in choices], "probability": [c.probability for c in choices],
              "cluster": [c.clusters for c in choices]}
    by_rate = {rate: [features(c, model["heads"]) for c in choices] for rate, model in models.items()}
    for arm in LEARNED:
        rate = rates[arm]
        scores[arm] = [dot(models[rate]["ranking"][arm], row[arm]) for row in by_rate[rate]]
    picks = {arm: choices[max(range(len(values)), key=values.__getitem__)].answer for arm, values in scores.items()}
    details = []
    for c, row in zip(choices, by_rate[rates[METHOD]]):
        details.append(dict(answer=c.answer, counts=c.votes, shared=c.shared,
                            high=bool(c.pairs) and c.shared > primary["threshold"],
                            r_mean=row[METHOD][-3], r_min=row[METHOD][-2]))
    return picks, details
