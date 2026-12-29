"""预填后按物理 KV 组选择整页。所有臂只接收前缀投影和有效长度。"""

from contextlib import nullcontext


COMPRESSED = ("window", "snap", "pyramid", "adaptive", "delete", "entropy",
              "laprox", "mean", "diagonal", "joint")
EXCHANGE = ("mean", "diagonal", "joint")
PAGE = 32
WINDOW = 64
OFFSETS = (0, 16, 32)
TAIL = 3
DROP = 4
ADD = 8
SHORTLIST = 8
PROJECTION = 16
EPS = 1e-6
CHECK_MOD = 2**31 - 1


def page_budget(length, arm, layer_idx, layers):
    """初始缓存占填充后物理前缀的四分之一。每个层、组独立选等量页。"""
    if arm not in COMPRESSED or not 0 <= layer_idx < layers:
        raise ValueError("未知压缩臂或层号越界")
    if length % (4 * PAGE) or length < (1 + TAIL + DROP) * 4 * PAGE:
        raise ValueError("物理前缀须至少 1024 且为 128 的倍数")
    keep = length // (4 * PAGE)
    extra = 0
    if arm == "pyramid" and layers > 1:
        extra = (keep - 1 - TAIL) * layer_idx // (2 * (layers - 1))
    return keep, TAIL + extra


def _visible(key, first, query):
    return (first <= key) & (key <= query)


def _protected(page, first, count, tail):
    return (page == first) | (page >= count - tail)


def _attention(q, k, lengths, offset):
    """展平同组的头和位置，保留全部真实、因果可见的键参与归一化。"""
    import torch

    batch, heads, width, dim = q.shape
    length = k.shape[1]
    keys = torch.arange(length, device=q.device)
    query = keys[length - offset - width:length - offset]
    valid = _visible(keys, (length - lengths)[:, None, None], query[:, None])
    scores = torch.bmm(q.float().flatten(1, 2), k.float().transpose(1, 2))
    scores = scores.view(batch, heads, width, length)
    scores.mul_(dim ** -0.5).masked_fill_(~valid[:, None], float("-inf"))
    return scores.softmax(dim=-1)


def _residuals(attention, values):
    """按页一次矩阵乘法，返回 [组,页,头×窗] 的质量与带符号归一残差。"""
    import torch

    batch, length, dim = values.shape
    count = length // PAGE
    rows = attention.shape[1] * WINDOW
    weights = attention.view(batch, rows, count, PAGE).transpose(1, 2)
    mass = weights.sum(-1)
    weighted = torch.bmm(weights.reshape(batch * count, rows, PAGE),
                         values.float().reshape(batch * count, PAGE, dim))
    residual = weighted.view(batch, count, rows, dim)
    output = residual.sum(1, keepdim=True)
    norm = torch.linalg.vector_norm(output, dim=-1, keepdim=True).clamp_min_(EPS)
    residual.addcmul_(mass[..., None], output, value=-1).div_(norm)
    return mass, residual


def _gram(o_weight, groups, heads, dim):
    # ||W_h v||² = vᵀ(W_hᵀW_h)v，避免展开到 [组,头,长度,模型宽度]。
    weight = o_weight.float().T.reshape(groups, heads, dim, -1)
    return weight @ weight.transpose(-1, -2)


def _light_score(attention, arm, first, values=None, gram=None):
    import torch

    if arm == "laprox":
        values = values.float()[:, None]
        energy = (values @ gram).mul_(values).sum(-1).clamp_min_(0)
        strength = torch.linalg.vector_norm(attention, dim=2)
        score = strength.mul_(energy.sqrt_()).sum(1)
        return score.unflatten(-1, (-1, PAGE)).sum(-1)
    token = attention.mean(2)
    if arm == "adaptive":
        return token.unflatten(-1, (-1, PAGE)).sum(-1).amax(1)
    if arm == "entropy":
        # 在头权重的计算中排除起始页，按温度 1 的碰撞熵加权。
        page = torch.arange(token.shape[-1], device=token.device) // PAGE
        rest = token.masked_fill(page <= first[:, None], 0)
        rest.div_(rest.sum(-1, keepdim=True).clamp_min_(EPS))
        weight = rest.square().sum(-1, keepdim=True).clamp_min_(EPS)
        weight.div_(weight.sum(1, keepdim=True))
        score = (token * weight).sum(1)
    else:
        score = torch.nn.functional.avg_pool1d(
            token.mean(1, keepdim=True), kernel_size=5, stride=1, padding=2).squeeze(1)
    return score.unflatten(-1, (-1, PAGE)).amax(-1)


def _rank(score, first, keep, tail):
    import torch

    count = score.shape[1]
    page = torch.arange(count, device=score.device)
    protected = _protected(page, first, count, tail)
    ranked = score.masked_fill(page < first, float("-inf")).masked_fill_(protected, float("inf"))
    order = ranked.argsort(dim=1, descending=True, stable=True)
    invalid = (~torch.isfinite(score)).sum()
    return order[:, :keep], order[:, keep:keep + ADD], invalid


def _project(vectors):
    """每 16 维一段，交替加减折到 16 维。只用于共同的候选筛选。"""
    blocks = vectors.unflatten(-1, (-1, PROJECTION))
    return blocks[..., ::2, :].sum(-2) - blocks[..., 1::2, :].sum(-2)


def _loss(numerator, mass, arm):
    # 候选各自按保留质量归一；先在同一个头内平均查询行，再汇总头。
    rows = numerator / mass.clamp_min(EPS).square()
    head_error = rows.unflatten(-1, (-1, WINDOW)).mean(-1)
    mean = head_error.mean(-1)
    return mean if arm == "mean" else mean + head_error.amax(-1)


def _sum_selected(field, mask):
    import torch

    return torch.bmm(mask[:, None], field.flatten(2)).view(
        field.shape[0], 1, *field.shape[2:])


def _lookup(field, pages):
    import torch

    row = torch.arange(field.shape[0], device=field.device)
    return field[row[:, None], pages]


def _screen(mass, residual, kept_mass, kept_vector, drop, add):
    """四个出页与八个入页做笛卡尔积。三种交换共用同一投影排名。"""
    import torch

    subtotal = _project(kept_vector) - _project(_lookup(residual, drop))
    proposal = subtotal[:, :, None] + _project(_lookup(residual, add))[:, None]
    remaining = kept_mass - _lookup(mass, drop)
    denom = remaining[:, :, None] + _lookup(mass, add)[:, None]
    numerator = torch.linalg.vector_norm(proposal, dim=-1).square_()
    score = _loss(numerator, denom, "joint").flatten(1)
    best = score.argsort(dim=1, stable=True)[:, :SHORTLIST]
    return drop.gather(1, best // ADD), add.gather(1, best % ADD), (~torch.isfinite(score)).sum()


def _pool_check(selected, drop, add, flat_groups, layer_idx, group_count):
    """位置敏感的同池诊断，按层累加，分块边界不影响结果。"""
    import torch

    pairs = torch.stack((drop, add), dim=-1).flatten(1)
    slots = torch.cat((selected, pairs), dim=1)
    start = (flat_groups + layer_idx * group_count) * slots.shape[1]
    pos = start[:, None] + torch.arange(slots.shape[1], device=slots.device) + 1
    return ((slots + 1) * (pos.square() % CHECK_MOD)).sum() % CHECK_MOD


def _exchange(arm, selected, add, mass, residual, norms, flat_groups, layer_idx, group_count):
    import torch

    mask = mass.new_zeros(mass.shape[:2]).scatter_(1, selected, 1)
    kept_mass = _sum_selected(mass, mask)
    kept_vector = _sum_selected(residual, mask)
    drop, add, invalid = _screen(mass, residual, kept_mass, kept_vector,
                                 selected[:, -DROP:], add)
    check = _pool_check(selected, drop, add, flat_groups, layer_idx, group_count)
    denom = kept_mass - _lookup(mass, drop) + _lookup(mass, add)
    if arm == "diagonal":
        energy = norms.square()
        total = _sum_selected(energy, mask)
        numerator = (total - _lookup(energy, drop) + _lookup(energy, add)).clamp_min_(0)
    else:
        result = kept_vector - _lookup(residual, drop)
        result.add_(_lookup(residual, add))
        numerator = torch.linalg.vector_norm(result, dim=-1).square_()
    score = _loss(numerator, denom, arm)
    invalid = invalid + (~torch.isfinite(score)).sum()
    # 强制每组交换一次，不以分数改善与否改变计算量或交换数。
    best = score.argmin(1, keepdim=True)
    outgoing = drop.gather(1, best)
    incoming = add.gather(1, best)
    result = torch.where(selected == outgoing, incoming, selected)
    swaps = (result != selected).sum()
    return result, swaps, invalid, check


def _chunk(q, k, v, lengths, arm, offset, flat, keep, tail, gram, layer_idx, timer):
    """单块中最多计算 64×N 的每头注意力，不展开全预填注意力矩阵。"""
    import torch

    batch, groups, length, _ = k.shape
    with timer("select" if arm == "window" else "observe"):
        sample, group = flat // groups, flat % groups
        valid = lengths[sample]
        first = ((length - valid) // PAGE)[:, None]
        zero = flat.new_zeros(())
        if arm != "window":
            attention = _attention(q[sample, group], k[sample, group], valid, offset)
            if arm == "delete" or arm in EXCHANGE:
                mass, residual = _residuals(attention, v[sample, group])
                del attention
    with timer("select"):
        if arm == "window":
            score = torch.arange(length // PAGE, device=q.device, dtype=torch.float32)
            score = score.expand(flat.shape[0], -1)
        elif arm == "delete" or arm in EXCHANGE:
            norms = torch.linalg.vector_norm(residual, dim=-1)
            score = (norms / (1 - mass).clamp_min_(EPS)).mean(-1)
        elif arm == "laprox":
            score = _light_score(attention, arm, first, v[sample, group], gram[group])
        else:
            score = _light_score(attention, arm, first)
        selected, add, invalid = _rank(score, first, keep, tail)
        swaps, check = zero, zero
        if arm in EXCHANGE:
            selected, swaps, bad, check = _exchange(
                arm, selected, add, mass, residual, norms, flat, layer_idx, batch * groups)
            invalid = invalid + bad
        ordered = selected.sort(1).values
        invalid = invalid + (ordered[:, :1] != first).sum()
        invalid = invalid + (ordered[:, 1:] <= ordered[:, :-1]).sum()
        invalid = invalid + (ordered[:, -TAIL] != length // PAGE - TAIL).sum()
        invalid = invalid + ((valid > length) | (valid < 1024) | (valid * 4 < length * 3)).sum()
        return ordered, swaps, invalid, check


def select_pages(q, k, v, valid_lengths, arm, offset, o_weight, *,
                 layer_idx=0, layers=28, timer=None):
    """Q 为已旋转的 [B,H,64,D] 观察窗，K/V 为左填充的 [B,G,N,D]。

    返回升序物理页号 [B,G,N/128] 和设备标量。首个真实页可能包含左填充，
    紧排后仍须遮挡 (N−valid_lengths) % 32 个位置。调用方按层检查 invalid。
    """
    batch, groups, length, dim = k.shape
    keep, tail = page_budget(length, arm, layer_idx, layers)
    if (batch < 1 or groups < 1 or dim < PROJECTION or dim % PROJECTION
            or offset not in OFFSETS or k.shape != v.shape or valid_lengths.shape != (batch,)
            or q.ndim != 4 or q.shape[0] != batch or q.shape[1] < groups
            or q.shape[1] % groups or q.shape[2:] != (WINDOW, dim)):
        raise ValueError("观察窗、分组、前缀或有效长度张量形状异常")
    if arm == "laprox" and (o_weight is None or o_weight.ndim != 2
                            or o_weight.shape[1] != q.shape[1] * dim):
        raise ValueError("输出投影维度异常")
    import torch

    measure = timer or (lambda name: nullcontext())
    heads = q.shape[1] // groups
    q = q.unflatten(1, (groups, heads))
    with measure("select"):
        gram = _gram(o_weight, groups, heads, dim) if arm == "laprox" else None
        flat = torch.arange(batch * groups, device=q.device)
    blocks = []
    for chunk in flat.split(max(1, 8192 // length)):
        blocks.append(_chunk(q, k, v, valid_lengths, arm, offset, chunk,
                             keep, tail, gram, layer_idx, measure))
    with measure("select"):
        pages, swaps, invalid, check = zip(*blocks)
        indices = torch.cat(pages).view(batch, groups, keep)
        stats = {"swaps": torch.stack(swaps).sum(), "invalid": torch.stack(invalid).sum(),
                 "pool_check": torch.stack(check).sum() % CHECK_MOD}
    return indices, stats
