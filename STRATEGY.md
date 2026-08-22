# Future Quant Day Trading Engine v3.1 — 전체 전략 문서

## 1. 시스템 철학

**"고정 룰 없음. AI가 모든 매매 판단. 안전장치만 코드로 강제."**

기존 시스템(v1)은 볼린저밴드+MFI 같은 고정 기술적 지표 룰로 시그널을 생성하고 AI는 PASS/BLOCK만 했다. 이 접근은 역트레이딩에 취약하고, 뉴스/매크로/상관관계 변화를 반영하지 못했다.

v3.1은 AI가 가격 구조, 뉴스, 상관자산, 사회적 센티먼트, 과거 기억을 종합하여 직접 매매 판단을 내린다. 코드는 AI가 바꿀 수 없는 하드 안전장치만 강제한다.

---

## 2. 운영 모드 (5-Mode Dynamic Operation)

| 모드 | 조건 | 스캔 주기 | 뉴스 | 매매 |
|------|------|-----------|------|------|
| **A** Active | 본장 9:30-16:00 ET | 10-45초 | 30초 | 허용 |
| **B** Extended | 프리(4:00-9:30) / 애프터(16:00-20:00) | 30-60초 | 60초 | 허용 |
| **C** Overnight | 야간 CME (20:00-4:00) | 60-120초 | 120초 | 높은 허들 |
| **D** Weekend | 금 17:00 - 일 18:00 | 10분 | 10분 | 불가, 속보 알림만 |
| **E** News Surge | 5분 내 속보 3개+ | 10초 | 15초 | 즉시 T2 분석 |

### 동적 스캔 주기 계산

```
interval = base(시간대) × position(0.5/1.0) × news(0.4-1.0) × vix(0.7-1.3)
범위: 8초 ~ 300초
```

- base: 개장직후 15초, 오전 20초, 점심 45초, 야간 90초
- position: 포지션 있으면 ×0.5 (2배 빠르게)
- news: 속보 3개+ ×0.4, 1개 ×0.6, 없음 ×1.0
- vix: VIX>30 ×0.7, VIX<13 ×1.3

---

## 3. 데이터 수집 체계

### 3.1 가격 데이터

| 소스 | 데이터 | 지연 | 용도 |
|------|--------|------|------|
| **IG.com** | NQ=F, CL=F 실시간 mid price | <1초 | 현재가 (primary) |
| **Yahoo WebSocket** | QQQ, USO, NQ=F, CL=F, DXY, TNX, Gold, VIX 실시간 | <5초 | 보조 + 상관자산 |
| **Yahoo Download** | 5일 5m/1m, 1개월 일봉 | 15-30분 | 지표 계산 기반 |

**IG-Yahoo 퓨전**: IG 가격과 Yahoo 가격의 차이(offset)를 계산하여 Yahoo 과거 차트를 IG 가격 수준으로 평행이동. IG가 끊기면 마지막 offset 유지.

### 3.2 뉴스 소스 (속도순)

| Tier | 소스 | 지연 | 캐시 |
|------|------|------|------|
| **A+** | ForexLive RSS, ZeroHedge RSS | 1-3분 | 30초 |
| **A** | Finnhub API (demo/free), SEC EDGAR 8-K | 1-5분 | 30초 |
| **B** | ApeWisdom (WSB 트렌딩) | 3-5분 | 90초 |
| **B** | StockTwits 종목별 센티먼트 | 실시간 | 90초 |
| **C** | MarketWatch, CNBC, Google News RSS | 5-15분 | 30초 |

속보 감지: Tier A+ 소스에서 5분 이내 뉴스 → `is_breaking=True` 태그

### 3.3 경제 캘린더

- 소스: Forex Factory (nfs.faireconomy.media/ff_calendar_thisweek.json)
- 캐시: 30분
- 포함 정보: 이름, 시각, 영향도(HIGH/MEDIUM/LOW), 예상치(forecast), 실제값(actual), 전기값(previous)
- **서프라이즈 계산**: actual이 들어오면 `surprise = actual - forecast` 자동 계산
- 발표 ±5분(전)/3분(후) → 이벤트 블랙아웃 (매매 금지)
- 발표 직후 → AI에게 `JUST_RELEASED:CPI(act:3.4% vs fcst:3.3% =SURPRISE:+0.1)` 전달

### 3.4 센티먼트

| 지표 | 소스 | 용도 |
|------|------|------|
| Fear & Greed Index | CNN production.dataviz.cnn.io | 극단값(20↓/80↑)에서 역행 가중치 |
| VIX | Yahoo Finance (^VIX) | 레짐 분류 + SL/TP 스케일링 |
| VIX 건전성 | VIX vs 실현변동성(ATR) 교차 검증 | VIX가 거짓말하면 trust 감소 |

---

## 4. 지표 계산 (engine/analysis/indicators.py)

### 4.1 기술적 지표

| 지표 | 파라미터 | 타임프레임 | 용도 |
|------|----------|------------|------|
| EMA | 5, 8, 13, 21, 55 | 5m | 추세 구조 (EMA 스택) |
| ADX | period=14 | 5m | 추세 강도 |
| +DI / -DI | period=14 | 5m | 추세 방향 |
| Bollinger Bands | length=20, std=2.0 | 5m | 과매수/과매도 밴드 |
| MFI | period=14 | 5m | 자금 흐름 |
| RSI | period=14 | 5m | 모멘텀 |
| ATR | period=14 | 5m, 1m, daily | 변동성 |
| VWAP | session-anchored | 5m | 가치 기준선 |
| 상대거래량 | lookback=20 | 5m, 1m | 거래 활성도 |

### 4.2 가격 구조 분석

- **윅(Wick) 분석**: 캔들의 윗꼬리/밑꼬리 비율 (>50% + >0.5 ATR → rejection)
- **EMA 스택**: EMA5>EMA13>EMA21 = bullish, 역순 = bearish
- **VWAP 이격**: 현재가와 VWAP 사이 거리를 ATR 단위로 측정
- **Crash/Soar 감지**: ETF 15분 drift ±0.35%, 또는 선물 15분 고저 대비 2ATR 이상 이동

### 4.3 변동성 배수 (vol_multiplier)

```
일봉 ATR(14) / 현재가 = daily_vol_pct
vol_multiplier = daily_vol_pct / base_vol_pct  (범위: 0.6 ~ 2.0)
base_vol_pct: MNQ=0.015, CL=0.020
```

→ SL/TP, MFI 임계값, ADX 임계값에 적용되어 고변동성 장세에서 자동 확대.

---

## 5. 상관관계 추적 (engine/memory/store.py)

### 5.1 실시간 상관계수

매 5분마다 6개 자산의 최근 2시간(24개 5분봉) 수익률 상관계수 계산:

```
자산: NQ, CL, DXY, TNX(10년 국채금리), Gold, VIX
쌍: NQ_DXY, NQ_TNX, NQ_Gold, NQ_VIX, CL_DXY, Gold_DXY 등 15쌍
```

### 5.2 교과서 기대값 vs 실제

| 쌍 | 기대값 | 의미 |
|----|--------|------|
| NQ_DXY | -0.4 | 달러 강세 → 나스닥 약세 |
| NQ_TNX | -0.5 | 금리 상승 → 나스닥 약세 |
| NQ_VIX | -0.8 | 공포 상승 → 나스닥 약세 |
| Gold_DXY | -0.5 | 달러 강세 → 금 약세 |
| CL_DXY | -0.3 | 달러 강세 → 유가 약세 |

### 5.3 이상 감지 태그

- **FLIP**: 기대 방향과 반대 방향 + 절대값 0.2 이상 (예: NQ_TNX +0.3 = 금리 올라도 나스닥 상승)
- **SHIFT**: 이전 측정 대비 0.3 이상 급변 (상관관계 구조가 바뀌고 있음)

AI에게 전달 형태: `NQ_TNX:+0.15(SHIFT|FLIP) NQ_VIX:+0.24(FLIP)`

---

## 6. 레짐 판별 (engine/analysis/regime.py)

### 6.1 7가지 레짐

| 레짐 | 조건 | 매매 |
|------|------|------|
| POS_GEX_RANGE | 옵션 GEX>0 + 제로감마 근처 + ADX≤20 | 역추세 |
| NEG_GEX_TREND | 옵션 GEX<0 + ADX≥18 | 추세추종 |
| TECH_TREND | GEX 없음 + ADX 높음 | 추세추종 |
| TECH_RANGE | GEX 없음 + ADX 낮음 | 역추세 |
| NEWS_DRIVEN | 고영향 이벤트 ±5분 | **매매 금지** |
| HIGH_VOL_CAUTION | VIX>35 | 추세추종 (높은 허들) |
| NO_EDGE | 위 어디에도 해당 안됨 | **매매 금지** |

### 6.2 Crash/Soar Override

ADX가 낮아도(후행) 가격이 급락/급등 중이면 → NO_EDGE를 TECH_TREND로 강제 전환.
ADX는 트렌드 '시작 후' 올라가므로, 급락 초기에는 ADX가 낮다.

### 6.3 VIX 레짐별 동적 모디파이어

| VIX 환경 | 신뢰도 배수 | SL 배수 | TP 배수 | 최소 신뢰도 |
|----------|-------------|---------|---------|-------------|
| CALM (<15) | ×1.1 | ×0.9 | ×1.2 | 60% |
| NORMAL (15-22) | ×1.0 | ×1.0 | ×1.0 | 65% |
| ELEVATED (22-35) | ×0.85 | ×1.3 | ×0.8 | 75% |
| EXTREME (>35) | ×0.70 | ×1.6 | ×0.6 | 85% |

VIX 당일 8%+ 급등 시: 추가로 confidence ×0.85, SL ×1.2, 최소신뢰도 80%

### 6.4 VIX 건전성 보정

VIX와 실현 변동성(ATR/가격)의 비율로 VIX 신뢰도(trust) 산출:
- 비율 0.5~2.0 → trust=1.0 (정상)
- 비율 0.3~3.0 → trust=0.6 (SUSPECT)
- 그 외 → trust=0.3 (BROKEN)

trust가 낮으면 VIX modifier가 기본값(1.0)에 가깝게 블렌딩:
`modifier = default + (modifier - default) × trust`

### 6.5 뉴스/소셜 오버라이드

- 강한 bearish 뉴스(3개+) + ELEVATED VIX + 소셜 bearish → SHORT bias 강제
- 강한 bullish 뉴스(3개+) + CALM VIX + 소셜 bullish → LONG 최소신뢰도 낮춤
- 뉴스/소셜 방향 불일치 (기관 vs 개인 괴리) → 최소신뢰도 80%로 올림

---

## 7. 뉴스 반응 비대칭 추적 (engine/analysis/news_reaction.py)

**핵심 원칙: 뉴스를 판단하지 말고, 시장의 반응을 판단하라.**

### 7.1 측정 방법

1. 뉴스 발생 시 현재 가격 기록
2. 5분 후 가격 변동 측정
3. 뉴스 sentiment(BULLISH/BEARISH)와 가격 방향 일치 여부 분석
4. 최근 10개 반응 누적하여 시장 모드 판별

### 7.2 시장 반응 모드 (5가지)

| 모드 | 조건 | AI에게 주는 의미 |
|------|------|------------------|
| **IGNORE_BAD** | bearish 뉴스 60%+ 무반응 | 악재 무시 중. 숏 자제, 롱 유리 |
| **IGNORE_GOOD** | bullish 뉴스 60%+ 무반응 | 호재 무시 중. 롱 자제, 숏 유리 |
| **AMPLIFY_BAD** | bearish 뉴스에 평균 0.3%+ 하락 | 시장 취약. 롱 주의 |
| **AMPLIFY_GOOD** | bullish 뉴스에 평균 0.3%+ 상승 | FOMO 장세. 모멘텀 롱 유리 |
| **BALANCED** | 정상 반응 | 뉴스대로 판단 가능 |

---

## 8. AI 판단 체계 (engine/ai/decision.py)

### 8.1 모델

- Primary: `gemini-3.1-flash-lite`
- Fallback: `gemini-3.5-flash` (503/429 에러 시 자동 전환)
- 토큰 사용량 통합 카운팅 (input/output/calls/fallback_calls)

### 8.2 AI SYSTEM ROLE (전문)

```
You are an elite futures day trader. No fixed rules — you read price action,
news flow, correlations, and market context to make decisions.
You protect capital above all. You only trade when you see a clear edge.

CRITICAL RULES:
1. NARRATIVE FILTER: [narrative]로 현재 지배 테마 확인.
   AI 뉴스는 narrative='AI_demand_worry'일 때만 중요.
2. BELLWETHER CHECK: NVDA,AAPL,MSFT,GOOGL,AMZN,META,TSLA만 NQ에 영향.
   소형주 뉴스는 NQ에 무관.
3. SURPRISE MATTERS: 경제지표는 actual-forecast 차이만 중요.
   단 narrative에 따라 할인 가능 (전쟁 중 CPI는 유가 탓).
4. CORRELATION CONTEXT: FLIP이면 기존 룰이 깨진 것. 조정 필요.
5. NEWS REACTION MODE: [news_reaction]이 뉴스 자체보다 중요.
   IGNORE_BAD = 악재 무시 모드, 숏 하지 마라.
   AMPLIFY_BAD = 취약한 시장, 롱 조심.
```

### 8.3 Tier 1: Standard Scan (~600 토큰)

매 사이클 호출 (프리필터 통과 시). AI가 받는 정보:
- 가격 + 지표 (ADX, MFI, RSI, EMA 스택, VWAP 이격, BB 위치, RVol)
- 상관자산 현재가 (DXY, TNX, Gold, VIX)
- 5분봉 8개 + 1분봉 6개 (압축 형태)
- 뉴스 3개 + 편향 + F&G + VIX + 다음 이벤트
- 내러티브 + 주의초점 + 세션 요약 + 상관관계 + 뉴스반응모드

AI 응답: `{action: WAIT/LONG/SHORT/EXIT, confidence: 0-100, reason, escalate: bool}`

### 8.4 Tier 2: Elevated Analysis (~2000 토큰)

T1에서 escalate=true이거나 confidence≥80일 때. 추가 정보:
- 5분봉 12개 + 1분봉 10개 (OHLC 숫자 포함)
- 뉴스 6개 + 소셜 센티먼트 상세
- 최근 3일 일일 요약 (L1 기억)
- 유사 과거 반응 (기억 DB 검색)
- 매크로 상태 (지정학 단계, 금리 전망, 테마)
- L3 검증된 패턴
- 자기 매매 통계 (시간대/셋업별 승률)
- 핵심 가격 레벨

AI 응답: `{action, confidence, reason, tp_r: 1.0-2.5, invalidation}`

### 8.5 Exit Check (~400 토큰)

포지션이 max_r ≥ 1.0일 때 1회 호출:
- 현재 R배수, 최고 R배수
- 1분봉 요약 + 뉴스 + 세션 요약

AI 응답: `{action: HOLD/EXIT, reason}`

### 8.6 시간별 내러티브 체크 (~1500 토큰)

매 1시간. AI가 "시장 테마가 바뀌었나?" 판단:

AI 응답: `{narrative, attention, changed: bool}`

### 8.7 일일 복기 (~5000 토큰)

장 마감 후 1회. AI가 하루를 복기:

AI 응답: `{narrative, attention, lessons, self_review, macro_update, patterns_discovered}`

---

## 9. 프리필터 (engine/analysis/prefilter.py)

AI를 부를 필요가 있는지 판단하는 순수 규칙 기반 필터:

| Tier | 조건 | AI 호출 |
|------|------|---------|
| 3 (Critical) | 이벤트 임박 / 포지션이 TP/SL 근처 / 포지션에 역행 급변 | 풀 분석 |
| 2 (Elevated) | 가격 0.7ATR+ 이동 / 속보 / PREP 상태 / 포지션 수익 1R+ | 상세 분석 |
| 1 (Standard) | 가격 0.15ATR+ 이동 / 60초 경과 / 포지션 루틴 체크 | 기본 스캔 |
| 0 (Skip) | 아무 움직임 없음 | 호출 안 함 |

---

## 10. 포지션 관리 (engine/strategy/position.py)

### 10.1 SL/TP 계산

```
vol_mult = indicators.vol_multiplier (0.6~2.0)
sl_scale = regime.sl_multiplier (0.9~1.6, VIX 기반)

final_sl = max(min_sl_ticks × vol_mult × sl_scale × tick_size,
               min(1.5 × ATR_1m × vol_mult × sl_scale,
                   max_sl_ticks × vol_mult × sl_scale × tick_size))

hard_sl = max(final_sl × 1.35, final_sl + tick_size × 10)
tp = entry ± (final_sl × target_r × regime.tp_multiplier)
```

자산별 SL 범위:
- MNQ: 40-100 ticks (10-25 포인트), tick=0.25, value=$0.50
- CL: 15-40 ticks ($0.15-$0.40), tick=0.01, value=$1.00

### 10.2 트레일링 스탑

| 조건 | 동작 |
|------|------|
| max_r ≥ 0.8R | SL을 진입가+2틱으로 올림 (본전) |
| max_r ≥ 1.2R | SL을 진입가+0.5R로 올림 (이익 보전) |
| max_r ≥ 1.0R + AI가 EXIT 판단 | 즉시 청산 |
| AI가 HOLD 판단 | TP를 0.3R 연장 |

### 10.3 청산 우선순위 (위에서부터 체크)

1. **Gap protection**: 가격이 하드SL 너머에서 시작 → 즉시 청산
2. **Data staleness**: 데이터 120초+ 지연 → 긴급 청산
3. **EOD**: 15:55 ET → 강제 청산
4. **TP touch**: 1분봉 고가/저가가 목표가 터치 → 목표가에 청산
5. **Hard SL**: 1분봉 꼬리가 하드스탑 터치 → 하드스탑가에 청산
6. **Soft SL**: 1분봉 종가가 소프트스탑 이탈 → 현재가에 청산
7. **Crash/Soar**: ETF 급락/급등 감지 → 현재가에 청산
8. **Time stop**: 18분 이상 보유 + 0.25R 미만 → 현재가에 청산

### 10.4 영속성

position_state.json에 저장. 프로그램 재시작 시 자동 복원.
포지션 열기/닫기 시 즉시 디스크에 저장 (crash-safe).

---

## 11. 안전장치 (engine/safeguards.py)

| # | 안전장치 | 임계값 | 동작 |
|---|---------|--------|------|
| 1 | **Circuit Breaker** | 일일 누적 P&L ≤ -$200 | 금일 매매 완전 중단 |
| 2 | **Portfolio Risk** | 두 자산 같은 방향 + 상관관계 > 0.3 | 진입 차단 |
| 3 | **Gap Protection** | 가격이 하드SL 너머 | 즉시 청산 |
| 4 | **Data Staleness** | 60초+ 지연 → 진입 금지, 120초+ → 긴급 청산 | |
| 5 | **AI Quality** | 최근 5거래 중 4패 → confidence +15% 올림 | |
| 6 | **Health Reporter** | 1시간마다 텔레그램 상태 보고 | |
| 7 | **Rollover** | 분기 만기 2일 전 경고 | |
| 8 | **Crash-safe** | 포지션 변경 시 저장 먼저 실행 나중 | |
| 9 | **VIX Health** | VIX/실현변동성 비율 > 3.0 → trust=0.3 | VIX 영향력 70% 감소 |

추가 리스크 한도:
- 일일 최대 5거래
- 일일 최대 3손절
- 손절 후 20분 쿨다운
- 익절 후 5분 쿨다운
- 15:45 ET 이후 신규 진입 금지
- AI 응답 실패 → 매매 금지

---

## 12. 기억 시스템 (engine/memory/)

### 12.1 4계층 구조

```
L0: Working Memory (당일, 인메모리)
    세션 매매 기록 + 현재 가격 레벨 + 뉴스 반응 측정 중
    → 장마감 시 AI가 L1으로 압축

L1: Short-term (최근 7일, 파일)
    AI 압축 일일 요약 (~200 토큰)
    포함: 핵심 이벤트, 시장 반응, 상관관계 변화, P&L, 교훈
    → 매주 일요일 AI가 L2로 압축

L2: Medium-term (최근 4주, 파일)
    AI 압축 주간 요약 (~150 토큰)
    포함: 주간 테마, 상관관계 추이, 최적/최악 패턴
    → 매월 말 AI가 L3으로 압축

L3: Long-term (영구 보존, 파일)
    월간 요약 (~100 토큰) + 검증된 패턴 라이브러리
    포함: 이벤트 반응 패턴, 자기 매매 통계, 구조적 교훈
```

### 12.2 내러티브 + 주의초점

- `narrative/current.txt`: "현재 시장의 지배 테마" (예: "전쟁+관세. 이란 뉴스에 CL 과민반응")
- `narrative/attention.txt`: "지금 뭘 주시해야 하나" (예: "이란 외무장관 발언, CPI 내일")
- `narrative/macro.json`: 매크로 상태 (지정학 단계, 금리 전망, 테마, sell-the-news 레짐, OPEX 주간)

매시간 AI가 체크하여 갱신. 모든 AI 판단 프롬프트에 포함.

### 12.3 이벤트 반응 DB

`reactions/{event_type}.json` — 이벤트별 전체 자산군 반응 기록:

```json
{
  "date": "2025-04-15",
  "event": "CPI", "actual": "3.4%", "forecast": "3.3%", "surprise": "+0.1%",
  "narrative": "war+tariff",
  "moves": {
    "NQ": {"5m": -0.3, "30m": +0.1},
    "CL": {"5m": +1.2, "30m": +0.8},
    "DXY": {"5m": +0.2}, "TNX": {"5m": "+3bp"}, "Gold": {"5m": -0.3}
  },
  "correlation_at_event": {"NQ_DXY": -0.45, "NQ_TNX": -0.72},
  "tags": ["cpi", "war", "corr_nq_tnx"],
  "lesson": "전쟁 중 CPI는 유가 탓으로 할인. 초기 5분 무시, 30분 후가 진짜."
}
```

유사 상황 검색: 현재 태그(auto_tags)와 과거 기록의 태그 매칭 → 겹치는 태그 수로 관련성 정렬.

### 12.4 자기 매매 통계

`self_stats/latest.json` — 매일 재계산:
- 전체 승률
- 시간대별 승률 (최적/최악 시간대)
- 셋업별 승률 + P&L
- AI에게 "self_stats: total:<n> WR:<pct> best_hour:<hh>(<pct>) worst_hour:<hh>(<pct>)" 형태로 전달

### 12.5 태그 기반 검색

현재 상황에서 자동 태그 생성:
- 매크로: war, tariff, inflation, rate_cut, recession, earnings
- 이벤트: cpi, fomc, nfp, gdp, ppi, pce
- 상관관계: corr_nq_tnx, corr_gold_dxy

태그로 과거 기억(반응 DB, 패턴 라이브러리) 검색 → AI에게 관련 기억만 선별 전달.

---

## 13. AI 프롬프트 컨텍스트 구조

### Tier 1 프롬프트에 포함 (~170 토큰)

```
[narrative] 전쟁+관세 테마. 이란 뉴스에 CL 과민반응.
[watch] 이란 외무장관, CPI 내일, NQ_TNX FLIP
[session] today:<n>t <W>W/<L>L <cum R> | last:TREND_LONG@<price> pnl:<R>
[correlation] NQ_DXY:-0.45 NQ_TNX:+0.15(SHIFT|FLIP) Gold_DXY:-0.35
[news_reaction] IGNORE_BAD(90%) — 시장이 악재를 무시 중
```

### Tier 2에서 추가 (~200 토큰)

```
[recent_days] D-1: CPI 서프라이즈→초반 하락 후 반등. D-2: 지정학 뉴스→CL 급등.
[similar_past] <past date>: CPI+war surprise:+0.2 NQ:-0.8/+0.1 lesson:초기무시
[macro] geo:war rates:hold theme:war sell_news:false opex:false
[patterns] [war,cpi] 전쟁 중 CPI는 초기 반응 무시, 30분 후 판단
[self_stats] total:<n> WR:<pct> best_hour:<hh>(<pct>) worst_hour:<hh>(<pct>)
[key_levels] day_high:19350.0 day_low:19180.0 vwap:19265.0
```

---

## 14. 시작 시퀀스

1. **파일 복원**: position_state.json, narrative, macro, correlation
2. **데이터 로드**: Yahoo 5일치 5m/1m/daily + 상관자산
3. **Startup Briefing**: AI에게 "꺼져있는 동안 뭐가 있었나?" 요청 → 내러티브 갱신
4. **상관관계 계산**: 최근 2시간 데이터로
5. **정상 루프 시작**: 첫 2-3 사이클은 뉴스 반응 데이터 없으므로 관망 우선

---

## 15. P&L 추적

### 가상 포지션 P&L

```
pts = (exit_price - entry_price) × direction
pnl_usd = (pts / tick_size) × tick_value
```

- 매 거래마다 `this_trade_pnl` 계산
- 일일 누적 `cum_pnl` 관리 (매일 0으로 리셋)
- `trade_history.json`에 영구 기록 (500건 보존)
- 세션 내 AI 프롬프트에 성적표 포함

### 텔레그램 알림

진입 시: 진입가, TP, SL, 틱 수 표시
청산 시: 이번 거래 P&L + 당일 누적 P&L 표시
매시간: 시스템 상태 보고 (포지션, P&L, 데이터 건강, AI 사용량)

---

## 16. 토큰 예산

```
일일 예산: ~1.25M input tokens

T1 (standard):   ~1200회 × 600 tok = 720K
T2 (elevated):   ~200회 × 2000 tok = 400K
T3 (critical):   ~30회 × 3500 tok  = 105K
Hourly narrative: ~13회 × 1500 tok = 20K
Daily review:     ~1회 × 5000 tok  = 5K
Total: ~1.25M tokens/day

모델: gemini-3.1-flash-lite (primary)
      gemini-3.5-flash (fallback)
예상 비용: ~$4/월
```

---

## 17. 파일 구조

```
Future_Quant_Day/
├── run.py                          ← 실행 진입점 (5-Mode 루프)
├── position_state.json             ← 포지션 영속 파일
├── trade_history.json              ← 매매 기록 영구 보존
├── trading_indicators_history.csv  ← 지표 CSV 로그
├── token.txt                       ← IG.com 토큰
├── market_schedule.py              ← 미국 시장 캘린더 (NYSE/CME)
│
├── engine/
│   ├── config.py                   ← 전체 설정 + 파라미터
│   ├── core.py                     ← 핵심 오케스트레이터
│   ├── safeguards.py               ← 안전장치 모음
│   │
│   ├── data/
│   │   ├── ig_feed.py              ← IG.com 실시간 가격
│   │   ├── yahoo_feed.py           ← Yahoo 히스토리 + WebSocket
│   │   ├── news_feed.py            ← 뉴스 (ForexLive/Finnhub/SEC/RSS)
│   │   └── social_feed.py          ← 소셜 (StockTwits/ApeWisdom/Finviz)
│   │
│   ├── analysis/
│   │   ├── indicators.py           ← 기술적 지표 계산
│   │   ├── regime.py               ← 레짐 판별 (VIX 건전성 포함)
│   │   ├── gex.py                  ← 옵션 GEX/제로감마
│   │   ├── prefilter.py            ← AI 호출 티어 결정
│   │   └── news_reaction.py        ← 뉴스 반응 비대칭 추적
│   │
│   ├── strategy/
│   │   ├── signal_engine.py        ← 청산 로직 (mechanical)
│   │   └── position.py             ← 포지션 관리 + 영속성
│   │
│   ├── ai/
│   │   └── decision.py             ← 티어별 AI 판단 + 모델 fallback
│   │
│   ├── alerts/
│   │   └── telegram.py             ← 텔레그램 알림
│   │
│   └── memory/
│       ├── store.py                ← 4계층 기억 저장소
│       ├── compressor.py           ← AI 기반 기억 압축
│       └── context.py              ← AI 프롬프트 컨텍스트 빌더
│
└── memory_store/                   ← 기억 파일 디렉토리
    ├── narrative/                  ← 내러티브 + 주의초점 + 매크로
    ├── correlation/                ← 상관관계 현재 + 히스토리
    ├── reactions/                  ← 이벤트 반응 DB
    ├── L1_daily/                   ← 일일 요약 (7일)
    ├── L2_weekly/                  ← 주간 요약 (4주)
    ├── L3_permanent/               ← 월간 요약 + 패턴 (영구)
    └── self_stats/                 ← 자기 매매 통계
```
