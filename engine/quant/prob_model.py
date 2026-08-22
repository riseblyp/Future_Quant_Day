"""
보정 확률모델 — P(SL 전에 TP 도달).

왜: 현재 진입 트리거는 AI의 보정 안 된 confidence(~72% 뭉침)다. 이를 **라벨된 결과로 학습한
보정확률**로 대체한다. 출력 p가 곧 sizing(Kelly)·EV의 입력이 된다.

설계(작은 표본 규율):
  - **정규화 L2 로지스틱**을 먼저(작은 표본에 자유도 적음). sklearn 미설치/3.14 휠 리스크
    회피 위해 scipy.optimize로 직접 구현. GBM은 워크포워드에서 underfit 확인 시에만.
  - **데이터 게이트**: MIN_SAMPLES 미만이면 fit이 None 반환 → edge_engine이 규칙기반(OU/vol)
    EV로 폴백. "11거래로 분류기 학습" 같은 과적합을 구조적으로 금지.
  - 피처 1개당 라벨 ≥ EVENTS_PER_FEATURE(기본 30) 요구 → 자유도 통제.
  - 검증: Brier score(낮을수록↑) + reliability(관측확률 vs 예측확률 binned). base-rate와
    AI의 ~72% 뭉침 히스토리를 이겨야만 출시.
  - 표준화(평균0/분산1) 계수와 함께 artifacts/json에 저장. 라이브가 로드해 predict만.

라이브에서 fit 금지(오프라인 research/train_prob_model.py). 라이브는 load+predict만.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy.optimize import minimize
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False

MIN_SAMPLES = 200          # 이 미만이면 학습 거부(폴백)
EVENTS_PER_FEATURE = 30    # 피처당 최소 라벨수(자유도 통제)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


@dataclass
class ProbModel:
    feature_names: List[str]
    weights: np.ndarray          # 표준화 공간 계수(절편 포함, [0]=bias)
    mean: np.ndarray             # 표준화 평균
    std: np.ndarray              # 표준화 표준편차
    n_train: int
    base_rate: float
    brier: float = float("nan")
    l2: float = 1.0

    def predict_proba(self, x: np.ndarray) -> float:
        """단일 피처벡터(표준화 전) → 확률."""
        xs = (np.asarray(x, float) - self.mean) / self.std
        z = self.weights[0] + float(np.dot(self.weights[1:], xs))
        return float(_sigmoid(np.array([z]))[0])

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, float) - self.mean) / self.std
        z = self.weights[0] + Xs @ self.weights[1:]
        return _sigmoid(z)

    # --- 직렬화 ---
    def to_dict(self) -> dict:
        return {
            "feature_names": self.feature_names,
            "weights": self.weights.tolist(),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "n_train": self.n_train,
            "base_rate": self.base_rate,
            "brier": self.brier,
            "l2": self.l2,
        }

    @staticmethod
    def from_dict(d: dict) -> "ProbModel":
        return ProbModel(
            feature_names=list(d["feature_names"]),
            weights=np.array(d["weights"], float),
            mean=np.array(d["mean"], float),
            std=np.array(d["std"], float),
            n_train=int(d["n_train"]),
            base_rate=float(d["base_rate"]),
            brier=float(d.get("brier", float("nan"))),
            l2=float(d.get("l2", 1.0)),
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @staticmethod
    def load(path: str) -> Optional["ProbModel"]:
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return ProbModel.from_dict(json.load(f))
        except Exception:
            return None


def fit(X: np.ndarray, y: np.ndarray, feature_names: List[str],
        l2: float = 1.0) -> Optional[ProbModel]:
    """L2 로지스틱 적합(오프라인). 데이터 게이트 미달이면 None."""
    if not _HAS_SCIPY:
        return None
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, d = X.shape
    # --- 데이터 게이트 ---
    if n < MIN_SAMPLES:
        return None
    if n < d * EVENTS_PER_FEATURE:
        return None
    if len(np.unique(y)) < 2:
        return None

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-9] = 1.0
    Xs = (X - mean) / std
    Xb = np.column_stack([np.ones(n), Xs])

    def neg_ll(w):
        z = Xb @ w
        p = _sigmoid(z)
        eps = 1e-12
        ll = -(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).sum()
        reg = 0.5 * l2 * np.dot(w[1:], w[1:])   # 절편 제외 L2
        return ll + reg

    def grad(w):
        z = Xb @ w
        p = _sigmoid(z)
        g = Xb.T @ (p - y)
        g[1:] += l2 * w[1:]
        return g

    w0 = np.zeros(d + 1)
    try:
        res = minimize(neg_ll, w0, jac=grad, method="L-BFGS-B",
                       options={"maxiter": 1000})
    except Exception:
        return None
    if not np.all(np.isfinite(res.x)):
        return None
    model = ProbModel(feature_names=list(feature_names), weights=res.x,
                      mean=mean, std=std, n_train=n, base_rate=float(y.mean()), l2=l2)
    model.brier = brier_score(model.predict_proba_batch(X), y)
    return model


def brier_score(p: np.ndarray, y: np.ndarray) -> float:
    """Brier = mean((p−y)^2). 낮을수록 보정·정확. base-rate Brier = p̄(1−p̄)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> List[Tuple[float, float, int]]:
    """reliability 곡선 점들: (예측확률 평균, 관측빈도, 표본수). 대각선 근접일수록 보정 양호."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum() > 0:
            out.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return out


def cross_val_brier(X: np.ndarray, y: np.ndarray, feature_names: List[str],
                    k: int = 5, l2: float = 1.0, embargo: int = 0) -> Optional[float]:
    """시간순 k-fold OOS Brier(누수 차단 embargo). 학습-검증 분리로 과적합 진단.
    base-rate Brier보다 낮아야 모델이 실제 정보 추가."""
    n = len(y)
    if n < MIN_SAMPLES:
        return None
    fold = n // k
    briers, ws = [], []
    for f in range(k):
        lo, hi = f * fold, (f + 1) * fold if f < k - 1 else n
        test_idx = np.arange(lo, hi)
        train_mask = np.ones(n, bool)
        train_mask[max(0, lo - embargo):hi + embargo] = False
        if train_mask.sum() < MIN_SAMPLES // 2 or len(test_idx) < 5:
            continue
        m = fit(X[train_mask], y[train_mask], feature_names, l2=l2)
        if m is None:
            continue
        p = m.predict_proba_batch(X[test_idx])
        briers.append(brier_score(p, y[test_idx]) * len(test_idx))
        ws.append(len(test_idx))
    if not briers:
        return None
    return float(sum(briers) / sum(ws))
