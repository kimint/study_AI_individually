"""공개 데이터셋 벤치마크 -> results_benchmarks.json

    python benchmarks.py download   # data/ 에 dSprites(약 26MB), MNIST(약 11MB) 받기
    python benchmarks.py            # 실험

dSprites : 흰 도형 이미지. 특성 = 모양(3), 크기(6), 가로 위치(8구간), 세로 위치(8구간). 특성을 하나씩 차례로 배운다.
           회전은 돌려도 같아 보이는 도형이 있어 정답이 애매하므로 묻지 않고, 이미지 안에서는 그대로 바뀐다.
           이미지는 64x64 를 32x32 로 줄여 쓴다.
Split MNIST : 0/1, 2/3, 4/5, 6/7, 8/9 다섯 과제를 차례로 배운다.
    과제 증분   : 과제마다 질문이 따로 있다 (과제 = 특성 = 평면). 답 후보는 그 과제의 두 숫자.
    클래스 증분 : 질문은 "무슨 숫자야?" 하나. 숫자가 나올 때마다 같은 평면에 값이 늘어난다. 답 후보는 지금까지 배운 모든 숫자.
"""

import gzip
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from plane_memory import PlaneMemory

DATA = Path(__file__).with_name("data")
SOURCES = {
    "dsprites.npz": "https://github.com/deepmind/dsprites-dataset/raw/master/dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz",
    **{f"mnist_{n}.gz": f"https://ossci-datasets.s3.amazonaws.com/mnist/{n}-ubyte.gz"
       for n in ("train-images-idx3", "train-labels-idx1", "t10k-images-idx3", "t10k-labels-idx1")},
}
SEEDS = range(3)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def download():
    DATA.mkdir(exist_ok=True)
    for name, url in SOURCES.items():
        path = DATA / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        print(f"{name}: {path.stat().st_size / 1e6:.1f} MB")


# ---- 데이터 -------------------------------------------------------------------
def load_dsprites():
    with np.load(DATA / "dsprites.npz", allow_pickle=False) as f:
        imgs, cls = f["imgs"], f["latents_classes"]
    assert imgs.shape == (737280, 64, 64) and cls.shape == (737280, 6)
    feats = [("모양", cls[:, 1], 3), ("크기", cls[:, 2], 6), ("가로 위치", cls[:, 4] // 4, 8), ("세로 위치", cls[:, 5] // 4, 8)]
    return imgs, feats


def small(imgs):
    """64x64 -> 32x32 (2x2 평균), 한 줄로 편다."""
    x = imgs.reshape(len(imgs), 32, 2, 32, 2).mean((2, 4))
    return x.reshape(len(imgs), -1).astype(np.float32)


def load_mnist():
    def read(name, offset, magic):
        with gzip.open(DATA / f"mnist_{name}.gz") as f:
            raw = f.read()
        assert int.from_bytes(raw[:4], "big") == magic
        return np.frombuffer(raw, np.uint8, offset=offset)
    xs = [read(f"{s}-images-idx3", 16, 2051).reshape(-1, 784).astype(np.float32) / 255 for s in ("train", "t10k")]
    ys = [read(f"{s}-labels-idx1", 8, 2049).astype(np.int64) for s in ("train", "t10k")]
    assert len(xs[0]) == 60000 and len(xs[1]) == 10000
    return xs[0], ys[0], xs[1], ys[1]


# ---- 비교 방법 ----------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, d_in, n_out, d=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, n_out))

    def forward(self, x):
        return self.net(x)


def fit(net, X, y, epochs, bs=64):
    X, y = torch.tensor(X, device=DEV), torch.tensor(y, device=DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(y), device=DEV).split(bs):
            opt.zero_grad()
            F.cross_entropy(net(X[i]), y[i]).backward()
            opt.step()
    return net


@torch.no_grad()
def predict(net, X, allowed):
    """답 후보를 `allowed` 로 한정한 예측."""
    out = net(torch.tensor(X, device=DEV))
    mask = torch.full_like(out, -torch.inf)
    mask[:, allowed] = 0
    return (out + mask).argmax(1).cpu().numpy()


def run_tasks(tasks, questions, epochs, seed, til, sheets=(1, 4, 16)):
    """tasks: [(Xtr, ytr, Xte, yte, 답 후보)] 를 차례로 배운다. 결과: 과제마다 배운 직후의 '지금까지 본 과제 평균 정확도'.

    til=True 면 과제마다 질문이 다르고 답 후보도 그 과제 것만, False 면 질문 하나에 답 후보는 지금까지 본 전부.
    보통 신경망은 [질문, 이미지] 를 이어붙여 받는다.
    """
    r = np.random.default_rng(seed)
    torch.manual_seed(seed)
    d_q = questions.shape[1]
    ask = lambda t, n: (questions[t] + 0.5 * r.normal(size=(n, d_q)) / np.sqrt(d_q)).astype(np.float32)
    n_out = 1 + max(max(c) for *_, c in tasks)
    d_in = d_q + tasks[0][0].shape[1]
    planes = {f"평면 {s}장": PlaneMemory(start_sheets=s) for s in sheets}
    planes["투영 없음"] = PlaneMemory(layout="full")
    seq, heads = MLP(d_in, n_out).to(DEV), []
    out = {k: [] for k in list(planes) + ["보통 신경망 (순차)"] + (["과제별 선형 분류기"] if til else [])}
    seen = []
    for t, (Xtr, ytr, Xte, yte, cand) in enumerate(tasks):
        q = ask(t, len(Xtr))
        for m in planes.values():
            for a, x, y in zip(q, Xtr, ytr):
                m.learn(a, x, int(y))
            m.finish()
        fit(seq, np.hstack([q, Xtr]), ytr, epochs)
        if til:
            heads.append(fit(nn.Linear(Xtr.shape[1], n_out).to(DEV), Xtr, ytr, epochs))
        seen.append(t)
        allowed_all = sorted({c for s in seen for c in tasks[s][4]})
        scores = {k: [] for k in out}
        for s in seen:
            _, _, Xs, ys, cs = tasks[s]
            qs = ask(s, len(Xs))
            allowed = cs if til else allowed_all
            for k, m in planes.items():
                scores[k].append(np.mean([m.predict(a, x) == y for a, x, y in zip(qs, Xs, ys)]))
            scores["보통 신경망 (순차)"].append(np.mean(predict(seq, np.hstack([qs, Xs]), allowed) == ys))
            if til:
                scores["과제별 선형 분류기"].append(np.mean(predict(heads[s], Xs, allowed) == ys))
        for k in out:
            out[k].append(float(np.mean(scores[k])))
    # 상한: 모든 과제를 한꺼번에 배운 보통 신경망
    Xall = np.vstack([np.hstack([ask(t, len(T[0])), T[0]]) for t, T in enumerate(tasks)])
    joint = fit(MLP(d_in, n_out).to(DEV), Xall, np.concatenate([T[1] for T in tasks]), epochs)
    out["보통 신경망 (한꺼번에)"] = float(np.mean([
        np.mean(predict(joint, np.hstack([ask(t, len(T[2])), T[2]]), T[4] if til else list(range(n_out))) == T[3])
        for t, T in enumerate(tasks)]))
    out["평면 수"] = len(planes["평면 1장"].planes)
    return out


def summary(rows):
    keys = rows[0].keys()
    return {k: {"mean": np.mean([x[k] for x in rows], 0).round(4).tolist(),
                "sd": np.std([x[k] for x in rows], 0).round(4).tolist()} for k in keys}


def bench_dsprites(n_train=5000, n_test=2000):
    imgs, feats = load_dsprites()
    res = []
    for seed in SEEDS:
        r = np.random.default_rng(seed)
        questions = r.normal(size=(len(feats), 32)) / np.sqrt(32)
        tasks, offset = [], 0
        for name, y, V in feats:
            idx = r.choice(len(imgs), n_train + n_test, replace=False)
            X = small(imgs[idx])
            Y = y[idx] + offset
            tasks.append((X[:n_train], Y[:n_train], X[n_train:], Y[n_train:], list(range(offset, offset + V))))
            offset += V
        res.append(run_tasks(tasks, questions, epochs=20, seed=seed, til=True))
        print("dSprites seed", seed, {k: (v[-1] if isinstance(v, list) else v) for k, v in res[-1].items()}, flush=True)
    return summary(res)


def bench_mnist(til):
    Xtr, ytr, Xte, yte = load_mnist()
    res = []
    for seed in SEEDS:
        r = np.random.default_rng(seed)
        n_q = 5 if til else 1
        questions = r.normal(size=(n_q, 32)) / np.sqrt(32)
        if not til:
            questions = np.repeat(questions, 5, 0)   # 모든 과제가 같은 질문
        tasks = []
        for t in range(5):
            a, b = 2 * t, 2 * t + 1
            tr, te = np.isin(ytr, (a, b)), np.isin(yte, (a, b))
            perm = r.permutation(tr.sum())
            tasks.append((Xtr[tr][perm], ytr[tr][perm], Xte[te], yte[te], [a, b]))
        res.append(run_tasks(tasks, questions, epochs=2, seed=seed, til=til))
        print("MNIST", "과제증분" if til else "클래스증분", "seed", seed,
              {k: (v[-1] if isinstance(v, list) else v) for k, v in res[-1].items()}, flush=True)
    return summary(res)


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
        sys.exit()
    res = {"dSprites": bench_dsprites(), "MNIST 과제증분": bench_mnist(True), "MNIST 클래스증분": bench_mnist(False)}
    Path(__file__).with_name("results_benchmarks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
