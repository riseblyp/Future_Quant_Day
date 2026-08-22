"""
engine.quant — 정량 엣지모델 패키지 (통계모델 주도 + AI 보조 개편).

원칙:
  - 라이브 영향 0 단계(Phase A shadow)부터 시작. open_position 직결 금지(Phase C 이전).
  - 모든 EV는 비용차감(costs.py)으로 계산.
  - 봉 데이터 전용. 진짜 미시구조(L2/tick) 불가 → features.py는 봉기반 프록시(약한 피처).
  - 작은 표본 → shrinkage·구간추정·다중검정 보정(research/harness.py)이 모델클래스보다 중요.

모듈:
  costs.py        자산별 비용/슬리피지
  labeler.py      트리플배리어 결과 라벨링
  volatility.py   Yang-Zhang/Garman-Klass RV + 일중 계절성 + EWMA/GARCH 예측
  ou_model.py     Ornstein-Uhlenbeck 평균회귀 적합
  features.py     봉기반 미시구조 프록시 + 피처조립
  prob_model.py   보정 P(SL 전 TP 도달)
  sizing.py       fractional-Kelly
  edge_engine.py  오케스트레이터 → EdgeDecision
"""
