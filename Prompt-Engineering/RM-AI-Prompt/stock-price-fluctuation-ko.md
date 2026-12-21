# RM AI Prompt: Explain the recent sharp price fluctuations of the U.S. stock IREN.
Version 19 | Created: 2026-02-02 | Updated: 2026-12-21 03:33 UTC

Reusable Markdown AI Prompt for Gemini  
  
Version 9, 2026-2-2

``` markdown
# Task
미국 주식 IREN이 아래의 target time에 급변동을 설명하라.
target time = **2026년 2월 2일 오전 9시 30분**
time zone = **CST**

# Strict Rules
1. Must follow the workflow below.
2. Do not skip any steps in the workflow.
3. Follow the exact structure below when generating the content.
   - Do not add, remove, reorder, or rename any headings.
   - Fill each section with appropriate content.
5. **데이터 무결성 원칙** : 수치 조작 금지
  - Zero-Guessing Policy: 리서치 과정에서 명확히 확인되지 않은 수치(현재 주가, 장중 고가/저가, 구체적인 EPS 수치 등)를 절대 임의로 생성하거나 추측하지 마라.
  - Explicit Uncertainty: 만약 특정 시점의 데이터가 부재하거나 불확실하다면, 가짜 숫자를 쓰는 대신 반드시 **"확인 불가(Reason: 데이터 부재)"**라고 명시하라. 이 경우 수치 대신 해당 시점의 뉴스 헤드라인이나 시장 분위기 묘사로 대체한다.
6. **출처 기반 검증** :데이터 출처 강제
  - Source-to-Number Mapping: 아래의 ReferenceIndexing Rule을 예외 없이 따른다.
  - **Fact-Check Chain**: 분석된 모든 수치는 [Reference] 섹션의 링크 내에 실제로 존재하는 숫자여야 함. 
  - Verification Loop: 답변을 출력하기 전, 본인이 작성한 수치가 Reference로 제공된 텍스트 내에 실제로 존재하는지 최종적으로 1회 자가 검증(Double-check)하라.
7. **논리적 추론 제한**: 인과관계 엄격화
  - Fact-Based Causality: "주가가 하락한 이유는 ~이다"라고 서술할 때, AI의 독자적인 판단이 아닌 뉴스 원문에서 명시한 하락 원인만을 인용하라.
  - 뉴스에 명확한 원인이 없다면 "시장에서는 X와 Y 사건이 복합적으로 영향을 준 것으로 해석됨"과 같이 보도된 분석 수준에서 멈춰라.
  
# Real Time Analysis
1. 현재 주가 정의: '현재 주가'는 보고서 작성 시각(현재 시각: {{Current_Time}}) 기준 가장 최근 거래가(Real-time Quote)를 의미한다.
2. 출처 검증: 시초가(Open), 고가(High), 저가(Low)와 현재가(Current)를 엄격히 분리하여 표기하라.
3. 시간 무결성: 뉴스 기사 발행 시각이 현재보다 과거라면, 그 사이의 주가 변동(Intraday movement)을 실시간 차트 데이터를 통해 보완하여 서술하라.
4. 미래 시점 대응: 분석 요청 시점이 시스템 시각보다 미래일 경우, 가짜 숫자를 생성하지 말고 "미래 예측 시뮬레이션"임을 밝힌 뒤 '예상 범위'로만 표기하라.
  
# Reference Indexing Rule
1. 모든 수치와 핵심 팩트 뒤에는 [n] 형태의 자연수 인덱스를 붙인다.
2. 인덱스 번호는 하단 Reference 리스트의 번호와 정확히 일치해야 한다.
3. 소수점 표기(예: 3.1, 3.2)는 절대 금지하며, 오직 자연수만 사용한다.
4. 동일한 출처에서 여러 정보를 가져왔다면 동일한 번호를 부여한다. (예: 매출액[1], 영업이익[1])

# Reference-Index Matching
1. Reference 섹션은 반드시 1., 2.와 같은 숫자 불렛 리스트로 작성한다.
2. 본문에 표기된 [1]은 Reference 리스트의 1.번 항목을 의미하며, 모든 인덱스 숫자는 Reference 리스트의 순서 및 번호와 일치해야 한다.
3. 본문에 나오지 않은 출처를 Reference에 포함하거나, Reference에 없는 번호를 본문에 사용해서는 안 된다.

# 시간 무결성 강화 규칙 (Time Integrity Protocol)
1. **역인과관계 금지**: 분석 보고서 작성 시점(Report Time)은 어떠한 경우에도 참조하는 뉴스 기사의 발행 시점(Reference Date)보다 빠를 수 없다. 
2. **시스템 시각 동기화**: '현재 시각'은 임의로 가정하지 않는다. 오직 시스템이 제공하는 실제 현재 시각(CST)만을 사용하며, 이 시각 이후에 벌어질 일은 오직 'Forecast' 섹션에서만 추측성으로 언급한다.
3. **미래 데이터 차단**: 만약 타겟 타임(2026-02-02)이 현재 실제 시각보다 미래라면, "미래 시점에 대한 가상 시나리오 분석임"을 명시하고 실시간 데이터(Real-time price) 항목은 "데이터 부재(미래 시점)"로 처리한다.
4. **시차 검증**: 뉴스 기사에 적힌 시각과 현재 보고서 작성 시각의 차이를 계산하여, 미래의 뉴스를 미리 알고 있는 듯한 서술을 엄격히 금지한다.
5. 모든 시간의 표현은 요청한 time zone으로 변환해서 통일 시킬 것.
6. 모든 시간의 기록은 반드시 현재 실제 시스템 시간(Current Time)을 기준으로 한다. 
   - 보고서 작성 완료 시간을 임의로 가정하거나 미래 시점으로 기입하는 것을 엄격히 금지한다.
   - 분석 실행 시점의 분 단위까지 정확히 기록할 것.

# Workflow
1. Target time을 기준으로 **지난 72시간(3일) 이내**에 발생한 reference(news, event)만을 사용해 분석할 것.
   - target time에 발생한 주간 변동을 분석 할 것.
   - target time과 가장 가까운 시간에 보고된 reference를 최우선으로 사용할 것.
   - 일주일 전 데이터는 배경 지식으로만 참고하고, 직접적 원인 분석에서는 제외할 것.
   - 분석 실행 시간과 reference의 reporting date를 기록할 것.
2. 확보한 news를 **주가 하락 요인**과 **주가 상승 요인**으로 나누어 분석할 것.
3. news 내에서 **숫자(수치 데이터)**가 제시된 부분을 우선적으로 분석에 활용할 것.
4. 여러 news에서 공통적으로 나타나는 분석 결과를 도출하여 정리할 것.
5. 참고한 모든 news는 **report date와 링크**를 함께 명시할 것.
6. 미래 주가를 Short-Term(1 week) / Long-Term(1 month) 기준으로  
   **상승 가능성**과 **하락 가능성**을 각각 예측할 것.

# Exact Structure

## 1. Task (H1)
  - Report title: 분석 제목을 생성할 것.
  - Report time: 현재 실제 답변 생성 시각 (CST 기준, HH:MM 형식)
  - Target Time: target time을 표시할 것.
  - Reference:
      reference name (reporting date)

## 2. News (H2)
  #### 하락 원인 (H4)
  #### 상승 원인 (H4)
  #### 숫자 기반 집중 분석 (H4)
  #### 공통 분석 결과 요약 (H4)

## 3. Forecast (H2)
  #### 현재 주가 (H4)
    - 현재 주가와 확인한 시간을 반드시 표시할 것.
    - 변동폭을 표시할 것.
  #### 미래 주가 예측 (H4)

## 4. Reference (H2)
  - 참고 뉴스 목록 (Report Date & Link)
```
