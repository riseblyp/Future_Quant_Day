# 변동성-인지 전략 개편 로드맵 (Volatility-Aware Overhaul)

> 목적: 당일/최근 변동성을 **AI와 모든 기술지표 알람(streak·dominance·squeeze)에 동일하게** 반영.
> 원칙: 변동성 상태를 한 곳(`VolState`)에서 계산해 전부가 참조. 4개 스트림 모두 [`ALARM_METHODOLOGY.md`](ALARM_METHODOLOGY.md) 8단계로 **데이터 검증 후 구현**.
> 시작 2026-06-10. 관련 [[project_friday_crash_miss_0605]] [[project_squeeze_fade_0602]] [[project_streak_adx_gate_0601]].

## 현황(개편 전) — 변동성이 지금 어떻게 반영되나
- ATR(5m/1m/일봉): SL/TP 사이징·prefilter 정규화 ✅ 적응
- VIX: 스캔주기(×0.7~1.3)·regime 경고(>50)
- vwap_dev·VolUsed%·DayPos: **AI 프롬프트에만** 전달
- **빈 구멍**: ① required_confidence 고정(0.70) ② regime이 ADX만(실현변동성 무시) ③ "최근 거래일 대비 고변동" 레짐 없음 ④ **알람은 변동성 거의 미반영** ⑤ 평균회귀에 과확장·추세속도 가드 없음

---

## Stream 0 — 공통 토대 `VolState` (한 번 계산, 전부 참조)
자산별 변동성 컨텍스트 단일 객체:
| 필드 | 정의 |
|---|---|
| `atr_pct` | 현재 ATR의 최근 N거래일 백분위 (변동성 레짐) |
| `realized_vol` | 최근 봉 수익률 stdev |
| `vwap_dev` | 평균(VWAP/EMA21)에서 ATR 이격 (과확장) |
| `mean_slope` | 평균 기울기 ATR/bar (추세속도) |
| `vol_used%`·`day_pos%` | 당일 범위 소진/위치 |
→ regime·AI프롬프트·streak/dominance/squeeze 알람 전부에 주입. (Volume 불신 → 가격기반 평균 EMA21/SMA20 사용)

## Stream 1 — 평균회귀 과확장 게이트 ★완료(2026-06-10)
- 문제: "평균회귀 SHORT인데 계속 오름" 손실.
- **백테스트 결과(scratch_meanrev_study, NQ/CL/GC ~5000 이벤트):**
  - **추세속도(mean-slope) 가설 = 기각** (rev와 상관 0.00). 평균이 끌려가나 여부는 무의미.
  - 베이스라인(모든 과확장 페이드) = 동전(50.5%, EV~0).
  - **진짜 신호 = 극단 과확장 |dev|≥2.5 ATR(EMA21): 3자산 모두 +EV** (NQ 57%/+0.12, CL 60%/+0.29, GC 54%/+0.10). 중간(1.5~2.5)은 동전/−. SMA20은 안 됨(EMA21 우월).
  - 즉 손실 원인은 "평균이 끌려가서"가 아니라 **"충분히 안 벌어졌는데 평균회귀 베팅"**.
- **구현**: `streak_alert.decide_bet`에 `_MR_MIN_DEV_ATR=2.5` 게이트 — EMA21에서 <2.5ATR이면 평균회귀 대신 NEUTRAL(보류). 3개 RANGE 평균회귀 분기 적용(ZG핀닝 제외). 알람 근거에 `과확장 X.XATR` 표기. 테스트 갱신.
- mean-slope는 미채택(기각). EV가 모듈해서(±0.1~0.3 ATR) 라이브 관찰 필요.

## Stream 2 — 평균 앵커 비교 ★완료(2026-06-10) — 가설 반전
- 사용자 통찰: EMA는 분봉 시간기반 지연 → 느린/고정 앵커가 나을 것?
- **백테스트(scratch_anchor_study, 고변동 |dev|≥2.5 페이드):** 정반대.
  - **지연 적을수록 우월(단조): EMA9 +1.07 > EMA13 +0.59 > EMA21 +0.39 > EMA34 +0.32.**
  - **세션앵커드평균·전일종가는 최악(+0.08/+0.05).** 고정앵커=추세프록시(회귀 안 함).
  - 5분봉 회귀 = 느린 daily 앵커 회귀가 아니라 **최근가로의 단기 스냅백**.
  - 견고 최적 = **EMA13**(n=106, 3자산 +0.51~0.64). EMA9는 최고지만 n=39·GC부족.
- **구현**: `decide_bet` 평균회귀 dev 기준 **EMA21 → EMA13**(ema13 없으면 ema21 폴백). 알람 표기 EMA13.

## Stream 3 — 변동성 적응형 분석 수준 ★완료(2026-06-10)
- **백테스트(scratch_volregime_study, NQ/CL/GC):** 변동성 레짐 × 방향 **강한 상호작용**(NQ·CL 견고):
  - CONT(추세추종): LOW 54%/+0.37 → HIGH 46%/−0.22 (저변동에서만 +)
  - FADE(역추세): LOW 49%/−0.42 → HIGH 63%/+0.41 (고변동에서만 +)
  - = 저변동=추세장, 고변동=평균회귀장. 가설 지지(채택).
- **구현**: `indicators.atr_pct`(현 ATR의 직전 200봉 백분위) 신설 = VolState 핵심필드(Stream0).
  `decide_bet`: 고변동(≥0.66)→추세추종 STRONG 강등; 평균회귀는 고변동(≥0.6)+|dev|≥2.5 AND.
  AI `format_indicators`에 `VolRegime:HIGH/MID/LOW` 노출. → 알람·AI 둘 다 변동성 반영.
- 동적 required_confidence 하드코딩은 보류(검증 부족) — 레짐을 AI에 노출해 자율 조정.

## Stream 4 — SL/TP + 진입 적합성 ("들어가자마자 종료") ★완료(2026-06-10)
- **백테스트(scratch_entry_mae_study, NQ/CL/GC 4549 진입):**
  - **MAE가 ATR 단위로 일정**(LOW 1.50/HIGH 1.37/급팽창 1.49) → **ATR기반 SL은 이미 변동성 적응적. 급팽창 SL 스케일링 불요(가설 기각).**
  - SL×2면 중앙 MAE 1.5의 1.3배 → **1h내 37% 노이즈 손절·즉시(3봉)손절 ~10%.** ×2.5면 절반.
  - **MFE/MAE ≈ 1.0 모든 레짐** → 추세추종 진입 자체가 동전(엣지 없음).
  - **SL/TP 그리드 EV 전부 ≈0(−0.03~+0.03)** → SL/TP 튜닝으론 동전 진입 못 살림.
- **결론: "즉시 종료"는 SL이 아니라 엣지 없는 자리 진입이 원인.** 진입 선택(extreme 과확장·고ADX·squeeze 등 검증된 신호)이 답. 단 엣지 진입조차 SL은 노이즈(≈2.5 ATR) 위로.
- **구현**: 기계적 폴백 SL을 `_FALLBACK_SL_ATR=2.5`(노이즈 75분위)로 — 엣지 진입이 노이즈에 즉사 안 하게. (AI 진입경로 SL 변경은 추가검증 필요로 보류.) 진입 적합성=이미 엣지게이팅(AI+고확신 폴백)으로 충족.

---

## 시퀀싱 & 진행상태
| 순서 | 스트림 | 상태 |
|---|---|---|
| 0 | VolState 토대 | ✅ `atr_pct`(레짐) 지표화 + mr_dev. mean_slope 기각 |
| 1 | 평균회귀 게이트 | ✅ |dev|≥2.5 + 고변동 AND (Stream3로 정제) |
| 4 | SL/TP·진입적합성 | ✅ SL/TP 무효(진입선택이 답), 폴백 SL 2.5ATR |
| 3 | 적응형 분석수준 | ✅ **완료** — 레짐별 추세/회귀 우대, AI에 VolRegime 노출 |
| 2 | 평균 앵커 | ✅ **완료** — EMA13이 우월(지연 적을수록↑), EMA21→EMA13 |

**5개 스트림 전부 완료(2026-06-10).** 관통 교훈: SL/TP·slope·고정앵커는 marginal/무효, **진입 신호 선택 × 변동성 레짐**이 거의 전부. 모든 임계는 상수분리·라이브 보정. 테스트 143.

각 스트림: 백테스트(`scratch_*.py`) → 임계확정 → 구현 → 테스트 → 메모리. 변동성 반영은 AI+알람 양쪽 동일 적용. 임계는 상수분리·라이브 보정.

## 데이터 노트
NQ·CL ~3주 / GC 단기(잠정). Volume 불신(가격기반). `atr_pct`는 일봉 ATR 히스토리. MAE는 봉 OHLC로(shadow_trades는 forward만).
