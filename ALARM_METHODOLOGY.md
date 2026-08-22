# 통계·기술지표 기반 알람 제작 방법론 (Playbook)

> 새 알람(streak/dominance/reversal류 정보성 신호)을 만들거나 기존 룰을 고칠 때 따르는 표준 절차.
> 핵심 철학: **감으로 임계값을 정하지 않는다. 저장된 실데이터로 검증하고, 데이터가 말하게 한다.**
>
> 이 문서는 2026-06-01 streak ADX·DI 게이트 작업(아래 §8 사례)에서 정립됨.
> 관련: [`STRATEGY.md`](STRATEGY.md) (시스템 전체), `engine/analysis/streak_alert.py` (구현 레퍼런스).

---

## 0. 언제 이 방법론을 쓰나

- 새 정보성 알람(텔레그램 알림)을 추가할 때
- 기존 알람이 **실제로 손실을 유발**했거나 신뢰가 의심될 때
- "이 신호 발생하면 베팅 방향이 뭐냐"를 룰로 정해야 할 때 (AI 미사용 경로)

> ⚠️ 이 경로는 **자동매매에 개입하지 않는 정보성 알람** 전용이다. 실매매 판단은 AI 파이프라인이 한다([`STRATEGY.md`](STRATEGY.md) §1). 알람은 트레이더에게 "근거 있는 한 줄"을 제공할 뿐이다.

---

## 1. 5대 원칙

1. **감 금지 (Data over intuition).** 임계값·방향은 백테스트로 정한다. 직감은 *가설*일 뿐 결론이 아니다.
   - 실제로 0601 작업에서 "과확장(VWAP 이격)=반전" 직감은 **데이터상 틀렸다**(corr +0.20, 반대 부호). 채택 안 함.
2. **미래 누설 금지 (No lookahead).** 발화 시점 `i`에서 관측 가능한 값만 피처로 쓴다. forward outcome 계산에만 미래 봉을 쓰고, 절대 피처에 섞지 않는다.
3. **베이스라인 대비 (Always compare).** "이 룰의 EV"가 아니라 "**아무것도 안 한 것 / 구 룰 / 반대로 한 것** 대비 얼마나 나은가"를 본다.
4. **표본·견고성 의심 (Distrust small n).** n<30, 단일 자산, 단기간 결과는 *잠정*. 승률 90%라도 n=4면 신뢰하지 않는다. 한계를 코드 주석·메모리에 명시한다.
5. **자산별로 생각 (Per-asset).** NQ·CL·GC는 다르게 움직인다. 한 자산에서 통한 룰이 다른 자산에서 반대일 수 있다(0601: 페이드가 NQ만 +EV, CL은 −EV). 전역 적용 전에 자산별로 쪼개 본다.

---

## 2. 데이터 인벤토리 (어디에 뭐가 있나)

| 데이터 | 경로 | 내용 | 주의 |
|---|---|---|---|
| 5분봉 OHLC | `memory_store/ig_bars_5m/{NQ,CL,GC}_F_5m.csv` | `ts,Open,High,Low,Close,Volume` | **Volume=0 다수** → VWAP/MFI/거래량 지표 신뢰불가 |
| Shadow trades | `memory_store/shadow_trades.jsonl` | AI 콜의 사후 검증(price_after, verdict_type) | AI 파이프라인용, 룰 알람과는 별개 |
| Reversal verdicts | `memory_store/reversal_verdicts.jsonl` | reversal 알람 발화 로그 | 알람별 발화 이력 추적용 |
| 지표 히스토리 | `trading_indicators_history.csv` | 봉별 adx/mfi/vix/regime 등 | 이미 계산된 지표 재활용 가능 |
| Streak state | `memory_store/streak_state.json` | 알람 상태머신 영속화 | idempotent 키 |

### 데이터 위험 체크리스트 (분석 전 반드시 확인)
- [ ] **Volume 신뢰성**: `(df.Volume==0).mean()` 확인. 높으면 거래량 파생 지표 배제.
- [ ] **데이터 기간**: 며칠치인가? GC는 2026-05-28 추가라 단기. 기간이 짧으면 단일 레짐에 과적합 위험.
- [ ] **결측/이상치**: `df[df.Open>0]`로 0가격 행 제거. 갭/스파이크 확인.
- [ ] **타임존**: ts는 UTC(`+00:00`). KST 변환 시 +9h.

---

## 3. 표준 워크플로우 (8단계)

### Step 0 — 문제를 손실/이벤트로 정의
"무엇이 잘못됐나"를 구체적 이벤트로. 예: *"20봉 중 16음봉 + ADX 높음에서 SHORT → 반등 손절"*.
→ 검증할 **가설**로 변환: *"dominance 이후 dominant 방향 추격은 우위가 없다"*.

### Step 1 — 이벤트를 재현 가능하게 정의 (production과 동일하게)
백테스트의 이벤트 탐지 로직은 **실제 알람 코드와 의미가 같아야** 한다. 다르면 검증이 무의미.
- production: `detect_dominance()` (window=20, ratio=0.80, net 방향 일치)
- 백테스트: 동일 조건을 봉 루프로 재현
- **중복(자기상관) 완화**: rolling 윈도우는 연속 봉에서 계속 발화 → 같은 추세를 N번 세면 통계 왜곡.
  - dominance: 직전 이벤트로부터 **cooldown(예 10봉)** 적용
  - streak_8: "연속 카운트가 *처음 8에 도달*한 봉만"(run당 1회) = production 발화 정책과 일치

### Step 2 — forward outcome 라벨링 (미래 누설 없이)
발화 봉 `i` 이후 **K봉**의 결과를 측정. 단위는 **ATR로 정규화**(자산·변동성 무관 비교).
```python
sgn = +1 if direction=="BULL" else -1     # dominant 방향
fwd = sgn * (c[i+K] - c[i]) / atr[i]       # +면 지속, -면 반전
```
- K는 여러 개(3/6/10봉) 보고 horizon 민감도 확인. 결론이 horizon에 안정적이어야 신뢰.
- 라벨: `지속 = fwd>0`. 또는 임계(>0.5 ATR)로 "유의미한 지속/반전"만.

### Step 3 — 후보 피처 (관측 가능·future-blind)
발화 시점에 알 수 있는 값만. dominant 방향으로 **부호 통일**(+면 "지속에 유리").
| 피처 | 의미 | 계산 |
|---|---|---|
| `adx` | 추세 강도 | DMI ADX |
| `di_spread` | 방향 확신 | `sgn*(plus_di - minus_di)` |
| `ext` | 평균 이격(과확장) | `sgn*(close-mean20)/atr` |
| `rsi_extreme` | 과매수/도 | `(50-rsi)*sgn` |
| `body_decay` | 모멘텀 둔화 | 최근3봉 몸통/이전5봉 몸통 |
| `counter_wick` | 역행 압력 | dominant 반대쪽 꼬리비율 |

> Volume 신뢰불가 환경에선 가격기반 피처만. VWAP/MFI/rvol 배제.

### Step 4 — 판별력 측정 (어떤 피처가 가르나)
각 피처가 outcome을 실제로 구분하는지:
1. **상관**: `corr(feature, fwd)` — 부호·크기
2. **분위수 승률**: 피처 상위 1/3 vs 하위 1/3의 지속 승률·평균 (선형성 안 봐도 단조성 보임)
3. **그룹 분리**: 고/저 그룹의 EV 차이

→ corr·분리가 큰 피처만 룰에 채택. 작거나 부호가 직감과 반대면 **버린다**.
(0601: adx +0.44, di_spread +0.37 채택 / ext +0.20·역부호·잡음 → 버림)

### Step 5 — 게이트/룰 설계 + 백테스트
채택 피처로 **확신 등급** 또는 게이트를 만들고, 전략 EV를 측정.
- 임계값을 격자(grid)로 스윕: 예 `adx ∈ {18,25,30,35,40} × di ∈ {0,5,10,15}`
- 각 조합의 **continuation 승률 / fade 승률 / 전체 기대값(ATR)** 표로.
- **반드시 비교**: 무조건 추격 / 무조건 보류 / 무조건 페이드 / 게이트.
```
게이트: STRONG→추격(큰타겟) / MODERATE→약한추격(작은타겟) / WEAK→보류 or 페이드
```

### Step 6 — 견고성 점검 (배포 전 필수)
- [ ] **표본 크기**: 각 분기 n 기록. n<10 분기는 "잠정" 표기.
- [ ] **자기상관**: cooldown/run당 1회 적용했나?
- [ ] **자산별**: NQ·CL·GC 각각 + 합산. **한 자산이 반대 부호면 전역 적용 금지** → 자산별 설정.
- [ ] **horizon 안정성**: K=3/6/10에서 결론 일관?
- [ ] **거래비용**: ATR 단위 EV에서 틱·슬리피지 차감해도 +인가? (작은 edge는 비용에 먹힘)
- [ ] **다중비교**: 피처·임계 많이 시도하면 우연한 승자 나옴. 사후 정당화 경계.

### Step 7 — 코드 반영 (수정 가능·안전)
- **임계값은 모듈 상수로 분리** (`_ADX_CONT_STRONG = 35.0` 등). 매직넘버 금지.
- **게이트는 단일 함수로** (`_trend_cont()`). 모든 분기가 이걸 통과 → 일관성·단일 수정점.
- **자산별 동작은 심볼 인자로** (`decide_bet(..., symbol)`, `_FADE_ON_WEAK_SYMBOLS`).
- **근거 문자열에 실증 사실 박제**: "추격 통계적 비우위(과거 승률 42%)" — 트레이더가 메시지에서 이유를 본다.
- 코드 주석에 **데이터 출처·표본·날짜** 명시.

### Step 8 — 테스트 + 재보정 경로
- [ ] 게이트 각 등급(STRONG/MODERATE/WEAK)·자산별 분기 **단위 테스트** 추가.
- [ ] 구 동작을 박제한 기존 테스트는 **새 동작으로 갱신**(그게 버그였으니).
- [ ] `python -m pytest tests/ -q` 전체 통과 확인.
- [ ] **재보정 스크립트를 남긴다**(`scratch_study_all.py`). 주석에 "데이터 쌓이면 재실행 → 표로 임계 갱신" 경로 명시.
- [ ] **메모리 기록**: `memory/project_*.md`에 실증 근거·한계·토글 위치.

---

## 4. 알람 메시지 표준

기존 컨벤션(streak_alert.py `format_*_message`) 따르기:
- 제목: `📊 [심볼] 이벤트명 — 핵심 수치`
- 컨텍스트: 가격 / ATR / Regime(ADX) / GEX / ZG
- 베팅: `아이콘 Bet: 방향 (라벨)` + **근거 한 줄** + `🎯 Target (방법)`
- 재발화 정책 + `ℹ️ 자동매매 미연동 정보 알림.` 푸터 필수
- 근거 문자열엔 **확신 등급/통계 사실**을 담아 신뢰도를 투명하게.

---

## 5. 재현 템플릿 (스크립트 스켈레톤)

`scratch_*.py`로 만들고(repo 루트, `memory_store/...` 상대경로라 루트에서 실행), 결론 후 재보정용으로 보존.

```python
"""실증 연구: <이벤트> 이후 <지속 vs 반전> — 어떤 실시간 지표가 가르나."""
import numpy as np, pandas as pd
WINDOW, RATIO, ATR_P, K = 20, 0.80, 14, 6
ASSETS = ["NQ", "CL", "GC"]

def load(sym):
    df = pd.read_csv(f"memory_store/ig_bars_5m/{sym}_F_5m.csv")
    df = df[df["Open"] > 0].reset_index(drop=True)
    return (df[x].values for x in ["Open","High","Low","Close"])

def indicators(o,h,l,c):   # ATR + DMI(plus_di/minus_di/adx), 전부 OHLC만
    ...                    # streak_alert.py / indicators.py 공식과 일치시킬 것
    return atr, pdi, mdi, adx

def collect(sym, kind):    # 이벤트 탐지(production과 동일) + cooldown + forward 라벨
    ...                    # rows: dict(adx, di, fwd, ...)
    return pd.DataFrame(rows)

# 1) 베이스라인(추격) 승률·EV  2) 피처 corr·분위수  3) 게이트 grid sweep  4) 자산별+합산
```

실제 완성본: `scratch_study_all.py`(다자산×이벤트), `scratch_dominance_study2.py`(NQ 게이트 상세).

---

## 6. 흔한 함정 (실패 모드)

| 함정 | 증상 | 방어 |
|---|---|---|
| **Lookahead bias** | 비현실적으로 높은 정확도 | 피처는 발화봉까지만. forward는 outcome 전용 |
| **Overfitting small n** | n=4에 승률 100% | n 기록, "잠정" 표기, 자산별 교차확인 |
| **자기상관** | rolling 윈도우 중복 카운트로 과대표본 | cooldown / run당 1회 |
| **Volume 맹신** | IG 봉 Volume=0인데 VWAP 신뢰 | 가격기반 지표만 |
| **단일 자산 일반화** | NQ에서 통한 룰 전역 적용 | 자산별 분리, 반대부호 자산 제외 |
| **다중비교 우승자** | 100개 임계 중 best가 우연 | 가설 선등록, 단순·이론정합 룰 선호 |
| **거래비용 무시** | ATR EV는 +지만 실거래 −  | 틱·슬리피지 차감 후 판단 |

---

## 7. 빠른 체크리스트 (작업 시 복붙)

```
[ ] Step0  문제→검증가능 가설
[ ] Step1  이벤트 정의 = production 로직 (+ cooldown/run당1회)
[ ] Step2  forward 라벨 ATR정규화, K 다중(3/6/10)
[ ] Step3  피처 future-blind, 부호 통일, Volume파생 배제
[ ] Step4  corr + 분위수승률 → 약한/역부호 피처 버림
[ ] Step5  게이트 grid sweep, 베이스라인(추격/보류/페이드) 대비
[ ] Step6  견고성: n / 자기상관 / 자산별 / horizon / 비용 / 다중비교
[ ] Step7  상수분리 + 게이트함수 + 심볼인자 + 근거박제
[ ] Step8  테스트(등급·자산별) + 전체 pytest + 재보정스크립트 + 메모리
```

---

## 8. 사례 연구: streak ADX·DI 게이트 (2026-06-01)

**문제(Step0):** "20봉중 16음봉 + ADX 42.8 + GEX 없음"에서 `TREND→continuation` 룰이 SHORT 지시 → 즉시 반등 손절.

**검증(Step1-5):** NQ 5m 3주 봉으로 dominance 이벤트 재현(cooldown 10봉) → forward 6봉 ATR 측정.
- 베이스라인: 추격 **승률 41.9%·EV −0.40 ATR(적자)**. 이 신호는 평균적으로 *소진*이었다.
- 피처 판별력: `adx`(+0.44)·`di_spread`(+0.37) 채택. `ext`(과확장)·`rsi`는 역부호/잡음 → 버림.
- grid: ADX≥35에서만 지속 우위(56~64%). 같은 고ADX라도 di_spread 약하면 50%(동전) → **사용자 케이스가 이것**.

**견고성(Step6):** NQ·CL·GC × dominance·streak8. streak8은 dominance보다 덜 적자(8봉 진짜연속이 더 건강). **페이드는 NQ만 +EV, CL은 반대** → 전역 금지.

**반영(Step7-8):** `_trend_cont()` 게이트(STRONG/MODERATE/WEAK), 임계 상수화, `decide_bet(symbol)` + `_FADE_ON_WEAK_SYMBOLS={"MNQ","NQ"}`(자산별 페이드). 테스트 94개 통과. 재보정: `scratch_study_all.py`. 메모리: `project_streak_adx_gate_0601.md`.

**교훈:** 직감(과확장=반전)은 틀렸고, 데이터는 "방향 확신(ADX·DI)이 살아있나"가 진짜 판별자라고 말했다. 그리고 한 자산의 결론을 전역 적용하면 안 된다.
