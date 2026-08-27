# Market Flow Radar V2

KOSPI, KOSDAQ, S&P 500, NASDAQ, BTC, ETH의 일봉 가격/거래활동 데이터를 이용해 시장의 매수·매도 쏠림을 탐지합니다.

## V2 핵심 개선

- D4: 단순 20일 rolling count가 아니라 **활성 Distribution Day** 방식. 25세션 경과 또는 기준 종가 대비 의미 있는 회복 시 소멸.
- FTD: 단순 강한 상승일이 아니라 **조정국면 → 랠리시도 → 4~10일차 확인** 구조.
- 미국: 지수 가격 + SPY/QQQ 거래량 프록시.
- 한국: 가능하면 KRX 거래대금, 실패 시 거래량.
- BTC/ETH: Coinbase 현물 USD 거래량.
- DRAIN: 실제 주문흐름이 아니라 **가격 상승 vs OBV 계열 거래활동 약화 다이버전스**.
- CLIMAX: 거래활동 Z-score + Range Z-score + 종가 위치로 유형 구분.

## 신호

- `FTD`: 조정 이후 강한 추세회복 확인
- `D4`: 활성 Distribution Day 4개 이상
- `THRUST`: 5일 수익률과 거래활동이 동시에 비정상적으로 강함
- `DRAIN`: 가격 상승 vs 누적 거래활동 약화
- `CLIMAX`: 거래활동과 변동폭이 동시에 극단적

## 작업 근거 출력

신규 신호 발생 시 `ON`만 보내지 않고 실제 판정값과 임계값을 함께 기록합니다.
예: `활성 DD 4개 >= 4개`, `Ret5 Z=1.82 >= 1.50`, `Flow Z=0.61 >= 0.20`.

## 자동 실행

- 매일 09:15 KST: 미국 전일 종가 + 확정된 UTC crypto 일봉 점검
- 평일 18:40 KST: 한국시장 종가 점검
- main branch push 시 검증 실행

GitHub Secrets에 아래 값이 있으면 Telegram 알림을 보냅니다.
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

Secrets가 없어도 계산과 Actions 검증은 정상 실행되며 알림은 로그 preview로 남습니다.

## 중요한 한계

현재 임계값은 시장 특성을 반영한 **연구용 초기 가설값**입니다. 매매에 사용하기 전에 장기 백테스트와 out-of-sample 검증이 필요합니다. 특히 SPY/QQQ 거래량은 지수 자체의 실제 주문흐름이 아니라 거래가능 ETF의 수급 프록시입니다.
