"""YOCO 论文图 2、图 3 的单头实验。运行 python phase3-training/yoco_numpy_demo.py

前两层使用 §3.2 的滑动窗口，后两层共享全局 K、V。省略位置编码和多头拆分。
权重随机且固定，只验证计算依赖和数值等价。配套教程见 papers/notes/yoco_2024.md。
"""

import sys

import numpy as np


def section(title: str) -> None:
    print("=" * 60)
    print(title)
    print("=" * 60)


class ValidationError(Exception):
    """两条计算路径未能得到预期的结果。"""


def require_close(name, actual, expected):
    if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-10, rtol=0):
        raise ValidationError(f"{name} 未通过，实际值 {actual}，预期值 {expected}")
    print(f"{name} 通过，最大绝对误差 {np.max(np.abs(actual - expected)):.2e}")


D, WINDOW = 4, 2
rng = np.random.default_rng(42)


def matrix():
    return rng.standard_normal((D, D)) / np.sqrt(D)


def norm(x):
    # RMSNorm 沿特征维计算，同一行的结果不依赖其他位置。
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-6)


def project_kv(x, wk, wv, past=None):
    """只投影本次送入的位置。已有缓存直接接到前面。"""
    h = norm(x)
    k, v = h @ wk, h @ wv
    if past is not None:
        k = np.vstack((past[0], k))
        v = np.vstack((past[1], v))
    return k, v


def attention(q, k, v, window=None):
    # Q 对齐 K 的末尾。4 行 K 配 1 行 Q 时，Q 的位置是 3，能看到 0、1、2、3。
    q_pos = np.arange(len(k) - len(q), len(k))[:, None]
    distance = q_pos - np.arange(len(k))
    visible = distance >= 0
    if window is not None:
        visible &= distance < window

    scores = q @ k.T / np.sqrt(q.shape[-1])
    scores[~visible] = -np.inf
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v, weights


class Block:
    """每层独有 Q 投影、输出投影和前馈网络。K、V 从哪里来由调用方决定。"""

    def __init__(self):
        self.wq, self.wo = matrix(), matrix()
        self.gate, self.up, self.down = matrix(), matrix(), matrix()

    def forward(self, x, k, v, window=None):
        ctx, weights = attention(norm(x) @ self.wq, k, v, window)
        y = x + ctx @ self.wo
        h = norm(y)
        gate = h @ self.gate
        swish = gate / (1 + np.exp(-gate))
        return y + (swish * (h @ self.up)) @ self.down, weights


embedding = rng.standard_normal((6, D))
self_layers = [(Block(), matrix(), matrix()) for _ in range(2)]
global_wk, global_wv = matrix(), matrix()
cross_layers = [Block(), Block()]
lm_head = rng.standard_normal((D, len(embedding))) / np.sqrt(D)


def self_decoder(ids, past=None):
    """图 2 下半部。每层有自己的滑窗缓存，只有边界输出会用于生成全局 KV。"""
    x = embedding[ids]
    local = []
    for i, (layer, wk, wv) in enumerate(self_layers):
        k, v = project_kv(x, wk, wv, None if past is None else past[i])
        x, _ = layer.forward(x, k, v, WINDOW)
        # 先算完这一批的每个位置，再只保留下一次要用的窗口。
        local.append((k[-WINDOW:].copy(), v[-WINDOW:].copy()))
    return x, local


def cross_decoder(x, k, v, show=False):
    """式 (3)。每层都更新 x，同一份 k、v 从头读到尾。"""
    for i, layer in enumerate(cross_layers, 1):
        x, weights = layer.forward(x, k, v)
        if show:
            print(f"后半段第 {i} 层，注意力矩阵 {weights.shape}，末行权重 {weights[-1]}")
    return norm(x) @ lm_head


def main():
    np.set_printoptions(precision=4, suppress=True)
    ids = [0, 1, 2, 3]
    section("1. 四个输入位置，共享一份全局 KV")
    m, local = self_decoder(ids)
    k, v = project_kv(m, global_wk, global_wv)  # 式 (2)，在后半段循环外做一次
    print(f"各层滑窗保留行数 {[len(pair[0]) for pair in local]}，全局 K {k.shape}，V {v.shape}")
    full = cross_decoder(m, k, v, show=True)

    section("2. 只要下一个 token，后半段能少算哪些行？")
    last = cross_decoder(m[-1:], k, v, show=True)
    print("全算再取末行", full[-1:])
    print("只算末行    ", last)
    require_close("首个新 token 的 logits", last, full[-1:])

    # 反例只改一件事。Q 仍是最后一行，却把它能查的历史记录也删了。
    wrong = cross_decoder(m[-1:], k[-1:], v[-1:])
    diff = np.max(np.abs(wrong - last))
    if not np.isfinite(diff) or diff < 1e-6:
        raise ValidationError("反例未显示出截断历史 KV 的影响")
    print(f"误删历史 KV 后，logits 最大绝对误差 {diff:.4f}")

    section("3. 把第一个新 token 喂回去，预测第二个")
    new_id = int(last.argmax())
    new_m, new_local = self_decoder([new_id], local)
    new_k, new_v = project_kv(new_m, global_wk, global_wv, (k, v))
    print(f"追加 ID {new_id}，全局 KV 从 {len(k)} 行增至 {len(new_k)} 行，"
          f"各层滑窗保留 {[len(pair[0]) for pair in new_local]} 行")
    step = cross_decoder(new_m, new_k, new_v, show=True)

    # 用五个位置从头重算作参照，检查局部状态更新、全局追加和末行读出。
    ref_m, _ = self_decoder(ids + [new_id])
    ref_k, ref_v = project_kv(ref_m, global_wk, global_wv)
    ref = cross_decoder(ref_m, ref_k, ref_v)
    require_close("追加后旧位置不变", ref[:-1], full)
    require_close("第二个新 token 的 logits", step, ref[-1:])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
