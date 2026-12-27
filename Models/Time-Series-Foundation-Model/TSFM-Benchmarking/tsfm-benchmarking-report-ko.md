# Time Series Foundation Model Benchmarking Report
Version 1 | Created: 2026-12-27 | Updated: 2026-12-27 06:30 MST<br>
총 626 줄 | 읽기 약 40 분 | 이해 약 1.5 시간 (이공계 학부 4학년 기준)

- [1. Executive Summary](#1-executive-summary)
- [2. Three Evaluation Axes](#2-three-evaluation-axes)
    - [2.1 Axis Definition](#21-axis-definition)
    - [2.2 Same-condition Comparison](#22-same-condition-comparison)
    - [2.3 Three-Axis Matrix](#23-three-axis-matrix)
    - [2.4 Pareto of Axis A and Axis C](#24-pareto-of-axis-a-and-axis-c)
    - [2.5 Ternary Bubble Chart](#25-ternary-bubble-chart)
- [3. Benchmark Setup](#3-benchmark-setup)
    - [3.1 Configuration](#31-configuration)
    - [3.2 Models](#32-models)
- [4. Axis A: Prediction Capability](#4-axis-a-prediction-capability)
    - [4.1 Forecasting Accuracy](#41-forecasting-accuracy)
    - [4.2 Tasks Other than Forecasting](#42-tasks-other-than-forecasting)
    - [4.3 Multivariate and Exogenous Inputs](#43-multivariate-and-exogenous-inputs)
- [5. Axis B: Small Data Capability](#5-axis-b-small-data-capability)
    - [5.1 Learning Curves](#51-learning-curves)
    - [5.2 DER and AULC](#52-der-and-aulc)
    - [5.3 Short Context](#53-short-context)
- [6. Axis C: Small System Capability](#6-axis-c-small-system-capability)
    - [6.1 Model Size and Latency](#61-model-size-and-latency)
    - [6.2 Energy](#62-energy)
    - [6.3 Hard Gate Decision](#63-hard-gate-decision)
- [7. Robustness](#7-robustness)
    - [7.1 Missing Data and Spike](#71-missing-data-and-spike)
    - [7.2 Equipment Shift](#72-equipment-shift)
    - [7.3 Distribution Shift](#73-distribution-shift)
- [8. Scorecard and Recommendation](#8-scorecard-and-recommendation)
    - [8.1 Scorecard](#81-scorecard)
    - [8.2 Recommendation](#82-recommendation)
    - [8.3 Next Action](#83-next-action)
- [Appendix A. Terminology](#appendix-a-terminology)
    - [A.1 Glossary](#a1-glossary)
    - [A.2 Abbreviations](#a2-abbreviations)

이 report 는 TSFM 을 prediction (A), small data (B), small system (C) 의 세 축으로 평가한다. 축의 정의와 판정 조건은 TSFM benchmarking specification [[1](#ref-1)] 을 따르고, 이하 SPEC 으로 적는다. 측정값은 모두 공개 벤치마크 원자료와 논문에서 가져왔으며, 자체 실측은 하지 않았다. 출처에서 확인하지 못한 항목은 N/A 로 적는다. 출처마다 data 와 장비가 다르므로, 비교는 같은 표의 같은 열 안에서만 한다.

## 1. Executive Summary

같은 data 와 같은 장비로 세 축을 모두 측정한 네 모델에서는, A 와 B 에서 앞선 모델일수록 C 에서 뒤진다.

- **세 축**: A 와 B 의 순위는 Chronos-Bolt, Chronos-2, Moirai 2.0, TTM-R2 로 같고, C 의 순위는 그 역순이다 ([2.2](#22-same-condition-comparison)).
- **A**: GIFT-Eval 의 MASE 는 Chronos-3 Large 가 0.637 로 가장 낮다 ([4.1](#41-forecasting-accuracy)).
- **B**: TTM, MOMENT, Chronos-Bolt 는 LSTM 이 data 100% 로 얻은 태양광 예측 오차에 data 60% 로 도달한다 ([5.2](#52-der-and-aulc)).
- **C**: SPEC 의 hard gate 를 모두 통과했다고 확인된 모델은 없다 ([6.3](#63-hard-gate-decision)).

Table 1. Leading models by axis

| Axis               | Measure            | Leading Model             | Value | Condition                     | Source                        |
| :---:              | :---:              | :---:                     | :---: | :---:                         | :---:                         |
| A, accuracy        | GIFT-Eval MASE ↓   | Chronos-3 Large           | 0.637 | 97개 설정, seasonal naive = 1 | [[2](#ref-2)]                 |
| B, data efficiency | DER vs LSTM ↑      | TTM, MOMENT, Chronos-Bolt | 1.67× | 태양광 발전량 예측            | [[3](#ref-3)]                 |
| B, short context   | MASE ↓             | Chronos-Bolt              | 0.549 | ERCOT 부하, context 24 h      | [[4](#ref-4)]                 |
| C, latency         | Mean CPU latency ↓ | TTM-R2                    | 3 ms  | Ryzen 7 CPU, P95 미공개       | [[4](#ref-4)]                 |
| C, hard gate       | Confirmed PASS     | None                      | 0개   | 18개 모델                     | [6.3](#63-hard-gate-decision) |

## 2. Three Evaluation Axes

### 2.1 Axis Definition

Table 2. Three evaluation axes

| Axis  | Capability              | Scope                                      | Measures in This Report                                    | Details                                     |
| :---: | :---:                   | :---:                                      | :---:                                                      | :---:                                       |
| A     | Prediction Capability   | 예측 정확도, 적용 Task, 다변량 성능        | MASE, CRPS, Task별 지표                                    | [꼭지 4](#4-axis-a-prediction-capability)   |
| B     | Small Data Capability   | Zero-shot, label efficiency, short context | DER, AULC, context 24 h 의 MASE                            | [꼭지 5](#5-axis-b-small-data-capability)   |
| C     | Small System Capability | CPU-only, RAM, latency, energy             | Params, file 크기, peak memory, latency, energy, hard gate | [꼭지 6](#6-axis-c-small-system-capability) |

### 2.2 Same-condition Comparison

네 모델의 세 축을 ERCOT 부하 data 와 Ryzen 7 CPU 에서 함께 측정한 값은 아래 표이다 [[4](#ref-4)].

Table 3. Three axes measured on the same data and hardware

| Model        | A: MASE, Context 512 h ↓ | B: MASE, Context 24 h ↓ | C: Mean Latency (ms) ↓ | Rank A | Rank B | Rank C |
| :---:        | :---:                    | :---:                   | :---:                  | :---:  | :---:  | :---:  |
| Chronos-Bolt | 0.334                    | 0.549                   | 100                    | 1      | 1      | 4      |
| Chronos-2    | 0.367                    | 0.659                   | 90                     | 2      | 2      | 3      |
| Moirai 2.0   | 0.423                    | 1.304                   | 25                     | 3      | 3      | 2      |
| TTM-R2       | 0.65                     | 5.73                    | 3                      | 4      | 4      | 1      |

세 축의 값을 그리면 아래 그림이다.

<img src="tsfm-benchmarking-report-ko_fig/fig1.svg" width="606" style="max-width: 100%;" alt="Fig 1">

Fig 1. Three axes of four models on the same data and hardware

- (a) A 축이며, context 512 h 와 horizon 24 h 의 MASE 이다.
- (b) B 축이며, context 를 24 h 로 줄였을 때의 MASE 이다.
- (c) C 축이며, 여러 context 길이에서 측정한 CPU latency 의 평균이다.
- 세 panel 모두 막대가 짧을수록 좋다. TTM-R2 는 (c) 에서 가장 짧고 (a) 와 (b) 에서 가장 길다.
- 이 출처의 Chronos-Bolt 는 48M 이다.

### 2.3 Three-Axis Matrix

출처가 다른 값까지 모아 모델마다 세 축을 정리하면 아래 표이다.

Table 4. Three-axis matrix

| Model               | A: GIFT-Eval MASE ↓ | A: fev-bench MASE Skill (%) ↑ | B: DER vs LSTM, Solar ↑ | B: MASE, Context 24 h ↓ | C: Params (M) ↓ | C: Peak Memory (MB) ↓ | C: Latency, C6015 (ms) ↓ | C: Mean Latency, Ryzen 7 (ms) ↓ | C: Hard Gate |
| :---:               | :---:               | :---:                         | :---:                   | :---:                   | :---:           | :---:                 | :---:                    | :---:                           | :---:        |
| Chronos-3 Tiny      | 0.677               | 38.8                          | N/A                     | N/A                     | 24.7            | N/A                   | N/A                      | N/A                             | Undetermined |
| Chronos-3 Mini      | 0.665               | 40.3                          | N/A                     | N/A                     | 46.4            | N/A                   | N/A                      | N/A                             | Undetermined |
| Chronos-3 Small     | 0.651               | 41.9                          | N/A                     | N/A                     | 155.6           | N/A                   | N/A                      | N/A                             | FAIL         |
| Chronos-3 Base      | 0.644               | 42.6                          | N/A                     | N/A                     | 473.4           | N/A                   | N/A                      | N/A                             | FAIL         |
| Chronos-3 Large     | 0.637               | 43.0                          | N/A                     | N/A                     | 1,507.5         | N/A                   | N/A                      | N/A                             | FAIL         |
| Chronos-2           | 0.698               | 35.5                          | N/A                     | 0.659                   | 119.5           | 1,207                 | 1,613                    | 90                              | FAIL         |
| TimesFM 3.0         | 0.667               | 37.8                          | N/A                     | N/A                     | 330.7           | N/A                   | N/A                      | N/A                             | FAIL         |
| TimesFM 2.5         | 0.705               | 30.2                          | N/A                     | N/A                     | 231.3           | 1,699                 | 2,830                    | N/A                             | FAIL         |
| Moirai 2.0          | 0.728               | 27.2                          | N/A                     | 1.304                   | 11.4            | N/A                   | N/A                      | 25                              | Undetermined |
| TTM-R3              | 0.724               | N/A                           | N/A                     | N/A                     | 1.4             | N/A                   | N/A                      | N/A                             | Undetermined |
| TTM-R2              | 1.020               | N/A                           | N/A                     | 5.73                    | 0.8             | N/A                   | N/A                      | 3                               | Undetermined |
| TiRex               | 0.716               | 30.0                          | N/A                     | N/A                     | 35              | 900                   | 972                      | N/A                             | FAIL         |
| TiRex-2             | 0.697               | 33.7                          | N/A                     | N/A                     | 82.5            | 1,108                 | 695                      | N/A                             | FAIL         |
| MOMENT-small        | N/A                 | N/A                           | N/A                     | N/A                     | 37.9            | N/A                   | N/A                      | N/A                             | Undetermined |
| Toto-2.0-4m         | 0.757               | 28.0                          | N/A                     | N/A                     | 4.1             | N/A                   | N/A                      | N/A                             | Undetermined |
| Toto-2.0-22m        | 0.719               | 30.6                          | N/A                     | N/A                     | 21.9            | 865                   | 313                      | N/A                             | FAIL         |
| Toto-1.0            | 0.750               | 28.2                          | N/A                     | N/A                     | 151.3           | 1,580                 | 104,977                  | N/A                             | FAIL         |
| Sundial             | 0.750               | 24.7                          | N/A                     | N/A                     | 128.3           | N/A                   | N/A                      | N/A                             | FAIL         |
| TimesFM (200M)      | N/A                 | N/A                           | 1.25×                   | N/A                     | 200             | N/A                   | N/A                      | N/A                             | FAIL         |
| Chronos-Bolt (710M) | N/A                 | N/A                           | 1.67×                   | N/A                     | 710             | N/A                   | N/A                      | N/A                             | FAIL         |
| Moirai-L (311M)     | N/A                 | N/A                           | 1.25×                   | N/A                     | 311             | N/A                   | N/A                      | N/A                             | FAIL         |
| MOMENT-Base (125M)  | N/A                 | N/A                           | 1.67×                   | N/A                     | 125             | N/A                   | N/A                      | N/A                             | FAIL         |
| TTM (1M)            | N/A                 | N/A                           | 1.67×                   | N/A                     | 1               | N/A                   | N/A                      | N/A                             | Undetermined |

- 출처: A 는 GIFT-Eval [[2](#ref-2)] 과 fev-bench [[5](#ref-5)], B 는 DER [[3](#ref-3)] 과 context 24 h 의 MASE [[4](#ref-4)], C 는 model card, edge 실측 [[6](#ref-6)], Ryzen 7 실측 [[4](#ref-4)] 이다.
- 마지막 다섯 행은 DER 출처의 모델이며, 괄호 안은 그 출처에 적힌 parameter 수이다. 이름이 비슷한 위쪽 행과 checkpoint 가 다르거나 같은지 확인되지 않아 행을 나누었다.
- 세 축에 값이 하나 이상씩 있는 모델은 Chronos-2, Moirai 2.0, TTM-R2 이다.

### 2.4 Pareto of Axis A and Axis C

A 축의 정확도 [[5](#ref-5)] 와 C 축의 latency [[6](#ref-6)] 가 모두 있는 6개 모델은 아래 그림이다.

<img src="tsfm-benchmarking-report-ko_fig/fig2.svg" width="606" style="max-width: 100%;" alt="Fig 2">

Fig 2. Pareto comparison of axis A and axis C

Pareto frontier 는 정확도, latency, peak memory 의 세 지표로 구했으며, 그림에는 두 지표만 있다. 세 지표의 값은 아래 표이다.

Table 5. Pareto comparison of six models

| Model        | A: MASE Skill (%) ↑ | C: Latency (ms) ↓ | C: Peak Memory (GB) ↓ | Pareto    | Dominated by                            |
| :---:        | :---:               | :---:             | :---:                 | :---:     | :---:                                   |
| TiRex-2      | 33.7                | 695               | 1.11                  | Frontier  | -                                       |
| TiRex        | 30.0                | 972               | 0.90                  | Dominated | Toto-2.0-22m                            |
| Toto-2.0-22m | 30.6                | 313               | 0.87                  | Frontier  | -                                       |
| Chronos-2    | 35.5                | 1,613             | 1.21                  | Frontier  | -                                       |
| TimesFM 2.5  | 30.2                | 2,830             | 1.70                  | Dominated | TiRex-2, Toto-2.0-22m, Chronos-2        |
| Toto-1.0     | 28.2                | 104,977           | 1.58                  | Dominated | TiRex-2, TiRex, Toto-2.0-22m, Chronos-2 |

### 2.5 Ternary Bubble Chart

SPEC 의 점수 계산에 쓰는 DER, AULC (B) 와 RAM, latency, energy (C) 를 같은 data 와 같은 장비에서 함께 공개한 모델이 없고, 점수를 0–100 으로 바꾸는 anchor 도 정해지지 않아 그릴 수 없다.

## 3. Benchmark Setup

### 3.1 Configuration

Table 6. Benchmark configuration

| Field             | Configuration                                                                                                                                                                                                          |
| :---:             | :---:                                                                                                                                                                                                                  |
| Task              | Forecasting 중심; VM, RUL, anomaly detection, classification, imputation 은 공개값이 있는 모델만                                                                                                                       |
| Dataset           | GIFT-Eval 97개 설정 [[2](#ref-2)]; fev-bench 100 task [[5](#ref-5)]; ERCOT 태양광·부하 [[3](#ref-3)]; ERCOT 시간별 부하 [[4](#ref-4)]; SKAB 산업 센서 [[7](#ref-7)]; PHM 2016 CMP [[8](#ref-8)]; C-MAPSS [[9](#ref-9)] |
| Input / output    | 출처별로 다름; SPEC 의 context 512, horizon 32, channel 16 조건 측정값은 N/A                                                                                                                                           |
| Split             | 각 벤치마크의 고정 test                                                                                                                                                                                                |
| Sample schedule   | 0, 20, 40, 60, 80, 100% [[3](#ref-3)]; SPEC 의 1, 5, 10, 25, 50% 는 N/A                                                                                                                                                |
| Seeds             | seed별 결과와 95% CI: N/A                                                                                                                                                                                              |
| Profile           | B 해당: Beckhoff C6015 (x86 4 cores / 8 GB / GPU 없음); A 유사: Raspberry Pi 5 (ARM 4 cores / 8 GB) [[6](#ref-6)]; Ryzen 7 8845HS (16 GB / GPU 없음) [[4](#ref-4)]                                                     |
| Precision / batch | FP32 / batch=1 (edge 측정)                                                                                                                                                                                             |
| Adaptation        | Zero-shot, fine-tuning; baseline 은 from scratch                                                                                                                                                                       |
| Aggregation       | GIFT-Eval: seasonal naive 대비 비율의 기하평균. fev-bench: 100 × (1 − 기하평균 비율), 학습 중복 task 는 공식 규칙대로 Chronos-Bolt 값으로 대체                                                                         |
| Primary result    | MASE, CRPS; forecasting R² 는 N/A                                                                                                                                                                                      |

### 3.2 Models

Table 7. Models and checkpoints

| Model             | Role            | Checkpoint / Architecture                                                                                |
| :---:             | :---:           | :---:                                                                                                    |
| Chronos-3         | 크기별 비교     | amazon/chronos-3-tiny, mini, small, base, large, 25M–1.5B [[10](#ref-10)]                                |
| Chronos-2         | 다변량·공변량   | amazon/chronos-2, encoder [[11](#ref-11)]                                                                |
| TimesFM 3.0 / 2.5 | 범용 전망       | google/timesfm-3.0-pytorch, timesfm-2.5-200m-pytorch [[12](#ref-12)][[13](#ref-13)]                      |
| Moirai 2.0        | 경량            | Salesforce/moirai-2.0-R-small, decoder-only [[14](#ref-14)]                                              |
| TTM-R3 / R2       | 초경량          | ibm-research/ttm-r3, granite-timeseries-ttm-r2, MLP-Mixer [[15](#ref-15)][[16](#ref-16)]                 |
| TiRex / TiRex-2   | 경량, streaming | NX-AI/TiRex, TiRex-2, xLSTM [[17](#ref-17)][[18](#ref-18)]                                               |
| MOMENT            | 다중 Task       | AutonLab/MOMENT-1-small [[19](#ref-19)]                                                                  |
| Toto-1.0 / 2.0    | 모니터링        | Datadog/Toto-Open-Base-1.0, Toto-2.0-4m, 22m, decoder-only [[20](#ref-20)][[21](#ref-21)][[22](#ref-22)] |
| Sundial           | 확률적 예측     | thuml/sundial-base-128m [[23](#ref-23)]                                                                  |
| Baseline          | 비교 기준       | Naive, seasonal naive, ARIMA, LightGBM, DLinear, LSTM, PatchTST, iTransformer                            |

- SPEC 이 확인을 요구한 Chronos-3 는 공식 checkpoint 5종을 확인하여 포함했다 [[10](#ref-10)].
- TimesFM 3.0, TTM-R3, TiRex-2, Toto-2.0 은 SPEC 후보의 공식 후속 버전이다.
- GIFT-Eval 의 TiRex 계열 값은 GIFT-Eval 전용 checkpoint 의 결과이다.

## 4. Axis A: Prediction Capability

### 4.1 Forecasting Accuracy

GIFT-Eval [[2](#ref-2)] 과 fev-bench [[5](#ref-5)] 의 모델별 결과 파일을 집계한 값은 아래 표이다.

Table 8. Forecasting accuracy

| Model               | GIFT-Eval MASE ↓ | GIFT-Eval CRPS ↓ | fev-bench MASE Skill (%) ↑ | fev-bench Leaked Tasks |
| :---:               | :---:            | :---:            | :---:                      | :---:                  |
| Chronos-3 Large     | 0.637            | 0.430            | 43.0                       | 0                      |
| Chronos-3 Base      | 0.644            | 0.435            | 42.6                       | 0                      |
| Chronos-3 Small     | 0.651            | 0.441            | 41.9                       | 0                      |
| Chronos-3 Mini      | 0.665            | 0.450            | 40.3                       | 0                      |
| TimesFM 3.0         | 0.667            | 0.456            | 37.8                       | 0                      |
| Chronos-3 Tiny      | 0.677            | 0.461            | 38.8                       | 0                      |
| TiRex-2 (zero-shot) | 0.697            | 0.478            | 33.7                       | 0                      |
| Chronos-2           | 0.698            | 0.485            | 35.5                       | 0                      |
| TimesFM 2.5         | 0.705            | 0.490            | 30.2                       | 10                     |
| TTM-R3 (fine-tuned) | 0.713            | 0.511            | N/A                        | N/A                    |
| TiRex               | 0.716            | 0.488            | 30.0                       | 1                      |
| Toto-2.0-22m        | 0.719            | 0.496            | 30.6                       | 0                      |
| TTM-R3 (pretrained) | 0.724            | 0.520            | N/A                        | N/A                    |
| Moirai 2.0          | 0.728            | 0.516            | 27.2                       | 28                     |
| Toto-1.0            | 0.750            | 0.517            | 28.2                       | 8                      |
| Sundial             | 0.750            | 0.559            | 24.7                       | 1                      |
| Toto-2.0-4m         | 0.757            | 0.524            | 28.0                       | 0                      |
| TTM-R2 (pretrained) | 1.020            | 0.873            | N/A                        | N/A                    |
| MOMENT              | N/A              | N/A              | N/A                        | N/A                    |
| PatchTST            | 0.849            | 0.587            | 18.4                       | 0                      |
| iTransformer        | 0.893            | 0.620            | N/A                        | N/A                    |
| DLinear             | 1.061            | 0.846            | N/A                        | N/A                    |
| LightGBM            | N/A              | N/A              | 21.7                       | 0                      |
| AutoARIMA           | 1.074            | 0.912            | 11.6                       | 0                      |
| Seasonal naive      | 1.000            | 1.000            | 0.0                        | 0                      |
| Naive               | 1.270            | 1.591            | -16.7                      | 0                      |

- Leaked Tasks 는 모델의 학습 data 와 겹치는 fev-bench task 수이다.
- GIFT-Eval 공식 leaderboard 는 TTM-R2 에 test data leakage 가 있다고 표시한다.
- MOMENT 는 두 벤치마크에서 수집한 결과가 없다.

### 4.2 Tasks Other than Forecasting

MOMENT 의 공개값은 아래 표이며, 다른 TSFM 의 값은 확인하지 못했다.

Table 9. Results of MOMENT on tasks other than forecasting

| Task                         | Dataset       | Metric          | MOMENT | Baseline A          | Score A | Baseline B           | Score B | Source          |
| :---:                        | :---:         | :---:           | :---:  | :---:               | :---:   | :---:                | :---:   | :---:           |
| Regression (VM)              | PHM 2016 CMP  | RMSE ↓          | 6.17   | RF                  | 2.72    | GBDT                 | 4.64    | [[8](#ref-8)]   |
| RUL, linear probing          | C-MAPSS FD001 | RMSE ↓          | 17.61  | Bi-LSTM Attention   | 12.90   | N/A                  | N/A     | [[9](#ref-9)]   |
| Anomaly detection, zero-shot | C-MAPSS FD001 | Adjusted F1 ↑   | 0.872  | Anomaly Transformer | 0.882   | N/A                  | N/A     | [[9](#ref-9)]   |
| Anomaly detection, zero-shot | C-MAPSS FD001 | AUC ↑           | 0.983  | Anomaly Transformer | 0.987   | N/A                  | N/A     | [[9](#ref-9)]   |
| Classification               | UCR 91개      | Mean accuracy ↑ | 0.794  | TS2Vec              | 0.851   | DTW                  | 0.764   | [[24](#ref-24)] |
| Imputation, zero-shot        | ETTh1         | MSE ↓           | 0.402  | TimesNet            | 0.175   | Linear interpolation | 0.775   | [[24](#ref-24)] |
| Imputation, linear probing   | ETTh1         | MSE ↓           | 0.139  | TimesNet            | 0.175   | Linear interpolation | 0.775   | [[24](#ref-24)] |

RF 의 2.72 는 출처가 인용한 값이며, 출처의 저자가 재현한 값은 2.98 이다.

### 4.3 Multivariate and Exogenous Inputs

GIFT-Eval 의 다변량 설정 43개 [[2](#ref-2)] 와 fev-bench 의 다중 target task 35개, 미래 공변량 task 30개 [[5](#ref-5)] 의 값은 아래 표이다.

Table 10. Multivariate and covariate results

| Model               | GIFT-Eval Multivariate MASE ↓ | fev-bench Multi-target MASE Skill (%) ↑ | fev-bench Future Covariate MASE Skill (%) ↑ |
| :---:               | :---:                         | :---:                                   | :---:                                       |
| Chronos-3 Large     | 0.635                         | 47.5                                    | 48.8                                        |
| Chronos-3 Mini      | 0.676                         | 44.7                                    | 44.6                                        |
| TimesFM 3.0         | 0.679                         | 43.1                                    | 40.7                                        |
| Chronos-3 Tiny      | 0.689                         | 43.4                                    | 42.7                                        |
| TiRex-2 (zero-shot) | 0.738                         | 40.8                                    | 34.1                                        |
| Chronos-2           | 0.709                         | 40.5                                    | 38.4                                        |
| TimesFM 2.5         | 0.720                         | 38.5                                    | 25.4                                        |
| TiRex               | 0.741                         | 38.7                                    | 24.8                                        |
| Toto-2.0-22m        | 0.729                         | 41.2                                    | 24.3                                        |
| TTM-R3 (pretrained) | 0.728                         | N/A                                     | N/A                                         |
| Moirai 2.0          | 0.752                         | 36.6                                    | 23.7                                        |
| Sundial             | 0.778                         | 32.6                                    | 23.6                                        |
| PatchTST            | 0.906                         | 26.6                                    | 16.0                                        |
| LightGBM            | N/A                           | 27.7                                    | 22.7                                        |

- 다변량 data 의 점수만으로는 변수 사이의 상호작용을 학습했는지 판정할 수 없다.
- Channel shuffle 과 channel ablation 은 N/A 이다.

## 5. Axis B: Small Data Capability

### 5.1 Learning Curves

학습 data 비율별 태양광 day-ahead 예측의 nMAE 는 아래 표이다 [[3](#ref-3)].

Table 11. Solar nMAE (%) by training data ratio

| Model        | 0% (Zero-shot) | 20%   | 40%   | 60%   | 80%   | 100%  |
| :---:        | :---:          | :---: | :---: | :---: | :---: | :---: |
| TimesFM      | 9.25           | 8.36  | 8.23  | 7.73  | 5.30  | 3.71  |
| Chronos-Bolt | 11.21          | 7.79  | 7.11  | 6.12  | 4.99  | 3.78  |
| Moirai-L     | 10.91          | 8.14  | 7.08  | 6.76  | 5.12  | 4.03  |
| MOMENT       | 11.26          | 7.98  | 6.95  | 6.22  | 5.31  | 4.18  |
| TTM          | 14.03          | 7.82  | 6.74  | 6.45  | 6.06  | 4.71  |
| PatchTST     | N/A            | 16.25 | 12.82 | 8.12  | 4.90  | 4.18  |
| TFT          | N/A            | 16.34 | 13.62 | 8.53  | 4.88  | 3.91  |
| LSTM         | N/A            | 27.13 | 22.33 | 15.23 | 9.15  | 6.71  |
| 1-D CNN      | N/A            | 22.45 | 18.14 | 12.42 | 8.87  | 6.34  |

이 가운데 5개 모델의 학습 곡선은 아래 그림이다.

<img src="tsfm-benchmarking-report-ko_fig/fig3.svg" width="606" style="max-width: 100%;" alt="Fig 3">

Fig 3. Learning curves of solar day-ahead forecasting

점선은 100% data 로 학습한 LSTM 의 nMAE 6.71% 이다.

### 5.2 DER and AULC

DER 은 baseline 과 평가 모델이 같은 목표 성능에 도달하는 데 쓴 학습 data 의 비이며, 아래 식으로 구한다.

```math
\mathrm{DER}(\tau) = \frac{N_{\mathrm{baseline}}(\tau)}{N_{\mathrm{model}}(\tau)} \hspace{19em} (1)
```

$\tau$ 는 목표 성능이며, baseline 을 100% data 로 학습했을 때의 nMAE 이다. $N_{\mathrm{baseline}}(\tau)$ 와 $N_{\mathrm{model}}(\tau)$ 는 baseline 과 평가 모델의 nMAE 가 $\tau$ 이하로 처음 낮아진 학습 data 비율이다. TTM 은 60% 에서 6.71% 이하가 되므로 LSTM 대비 DER 은 100 / 60 = 1.67 이다.

Table 12. DER and AULC

| Model        | N at τ, Solar vs LSTM | DER vs LSTM, Solar | DER vs LSTM, Load | DER vs PatchTST, Solar | DER vs PatchTST, Load | AULC (20–100%), Solar |
| :---:        | :---:                 | :---:              | :---:             | :---:                  | :---:                 | :---:                 |
| TimesFM      | 80%                   | 1.25×              | 1.67×             | 1.00×                  | 1.25×                 | 93.18                 |
| Chronos-Bolt | 60%                   | 1.67×              | 1.67×             | 1.00×                  | 1.25×                 | 94.00                 |
| Moirai-L     | 80%                   | 1.25×              | 1.25×             | 1.00×                  | 1.00×                 | 93.74                 |
| MOMENT       | 60%                   | 1.67×              | 1.25×             | 1.00×                  | 1.00×                 | 93.86                 |
| TTM          | 60%                   | 1.67×              | 1.25×             | Not reached            | 1.00×                 | 93.62                 |
| PatchTST     | 80%                   | 1.25×              | 1.25×             | 1.00×                  | 1.00×                 | 90.99                 |
| TFT          | 80%                   | 1.25×              | 1.25×             | 1.00×                  | 1.00×                 | 90.71                 |
| LSTM         | 100%                  | 1.00×              | 1.00×             | Not reached            | Not reached           | 84.09                 |
| 1-D CNN      | 100%                  | 1.00×              | 1.00×             | Not reached            | Not reached           | 86.54                 |

- 학습 비율은 출처가 측정한 20, 40, 60, 80, 100% 에서만 판정했다.
- AULC 는 100 − nMAE 를 학습 비율 20–100% 에서 사다리꼴로 적분하여 80 으로 나눈 값이다. SPEC 의 권장 구간 1–25% 는 공개값이 없어 N/A 이다.
- TimesFM, Chronos-Bolt, Moirai-L, MOMENT, TTM 은 Table 4 의 마지막 다섯 행과 같은 모델이다.

### 5.3 Short Context

Context 길이별 ERCOT 부하 예측의 MASE 는 horizon 24 h 에서 아래 표이다 [[4](#ref-4)].

Table 13. MASE by context length

| Context | Chronos-Bolt | Chronos-2 | Moirai 2.0 | TTM-R2 | SARIMA | Seasonal Naive |
| :---:   | :---:        | :---:     | :---:      | :---:  | :---:  | :---:          |
| 24 h    | 0.549        | 0.659     | 1.304      | 5.73   | 15.1   | 0.591          |
| 48 h    | 0.468        | 0.543     | 0.892      | 3.42   | 8.23   | 0.623          |
| 96 h    | 0.412        | 0.478     | 0.654      | 1.88   | 4.57   | 0.645          |
| 168 h   | 0.378        | 0.423     | 0.534      | 1.23   | 2.35   | 0.667          |
| 336 h   | 0.352        | 0.389     | 0.467      | 0.88   | 1.23   | 0.689          |
| 512 h   | 0.334        | 0.367     | 0.423      | 0.65   | 0.68   | 0.712          |
| 1,024 h | 0.321        | 0.348     | 0.378      | 0.52   | 0.45   | 0.734          |
| 2,048 h | 0.315        | 0.334     | 0.307      | 0.45   | 0.37   | 0.749          |

Context 24 h 에서 seasonal naive 보다 MASE 가 낮은 모델은 Chronos-Bolt 뿐이다.

## 6. Axis C: Small System Capability

### 6.1 Model Size and Latency

Table 14. Model size, memory, latency and license

| Model                           | Params (M) | File (MB) | Precision | Peak Memory, Pi 5 (MB) | Latency, C6015 (ms) | Latency, Pi 5 (ms) | Mean Latency, Ryzen 7 (ms) | License         |
| :---:                           | :---:      | :---:     | :---:     | :---:                  | :---:               | :---:              | :---:                      | :---:           |
| Chronos-3 Tiny [[10](#ref-10)]  | 24.7       | 49.5      | FP16      | N/A                    | N/A                 | N/A                | N/A                        | Apache-2.0      |
| Chronos-3 Mini [[10](#ref-10)]  | 46.4       | 92.9      | FP16      | N/A                    | N/A                 | N/A                | N/A                        | Apache-2.0      |
| Chronos-3 Small [[10](#ref-10)] | 155.6      | 311.3     | FP16      | N/A                    | N/A                 | N/A                | N/A                        | Apache-2.0      |
| Chronos-3 Base [[10](#ref-10)]  | 473.4      | 946.8     | FP16      | N/A                    | N/A                 | N/A                | N/A                        | Apache-2.0      |
| Chronos-3 Large [[10](#ref-10)] | 1,507.5    | 3,015.1   | FP16      | N/A                    | N/A                 | N/A                | N/A                        | Apache-2.0      |
| Chronos-2 [[11](#ref-11)]       | 119.5      | 477.9     | FP32      | 1,207                  | 1,613               | 4,706              | 90                         | Apache-2.0      |
| TimesFM 3.0 [[12](#ref-12)]     | 330.7      | 1,322.9   | FP32      | N/A                    | N/A                 | N/A                | N/A                        | Non-commercial  |
| TimesFM 2.5 [[13](#ref-13)]     | 231.3      | 925.2     | FP32      | 1,699                  | 2,830               | 1,440              | N/A                        | Apache-2.0      |
| Moirai 2.0 [[14](#ref-14)]      | 11.4       | 45.6      | FP32      | N/A                    | N/A                 | N/A                | 25                         | CC-BY-NC-4.0    |
| TTM-R3 [[15](#ref-15)]          | 1.4        | 5.7       | FP32      | N/A                    | N/A                 | N/A                | N/A                        | CC-BY-NC-SA-4.0 |
| TTM-R2 [[16](#ref-16)]          | 0.8        | 3.2       | FP32      | N/A                    | N/A                 | N/A                | 3                          | Apache-2.0      |
| TiRex [[17](#ref-17)]           | 35         | 141.2     | FP32      | 900                    | 972                 | 718                | N/A                        | NXAI Community  |
| TiRex-2 [[18](#ref-18)]         | 82.5       | 330.0     | FP32      | 1,108                  | 695                 | 282                | N/A                        | Apache-2.0      |
| MOMENT-small [[19](#ref-19)]    | 37.9       | 151.6     | FP32      | N/A                    | N/A                 | N/A                | N/A                        | MIT             |
| Toto-2.0-4m [[20](#ref-20)]     | 4.1        | 16.6      | FP32      | N/A                    | N/A                 | N/A                | N/A                        | Apache-2.0      |
| Toto-2.0-22m [[21](#ref-21)]    | 21.9       | 87.7      | FP32      | 865                    | 313                 | 141                | N/A                        | Apache-2.0      |
| Toto-1.0 [[22](#ref-22)]        | 151.3      | 605.2     | FP32      | 1,580                  | 104,977             | 41,713             | N/A                        | Apache-2.0      |
| Sundial [[23](#ref-23)]         | 128.3      | 513.3     | FP32      | N/A                    | N/A                 | N/A                | N/A                        | Apache-2.0      |

- Pi 5 와 C6015: 최근 2,048 step 전체를 다시 계산하는 조건, batch = 1 [[6](#ref-6)]. Toto-1.0 의 latency 는 기본 sample 수를 모두 뽑는 시간이다.
- Ryzen 7: 여러 context 길이의 평균 [[4](#ref-4)].
- File: 공식 저장소의 `model.safetensors` 크기이며, TiRex 는 `model.ckpt` 크기이다.
- TTM-R3: 기본 revision 의 값이며, model card 에 적힌 계열 전체의 크기는 1–35M 이다.

공개값이 있는 6개 모델의 peak memory 와 latency 는 아래 그림이다.

<img src="tsfm-benchmarking-report-ko_fig/fig4.svg" width="606" style="max-width: 100%;" alt="Fig 4">

Fig 4. Peak memory and latency of six models

- (a) Raspberry Pi 5 의 peak memory 이다. C6015 의 peak memory 는 공개되지 않았다.
- (b) Beckhoff C6015 의 latency 이며, 가로축은 log scale 이다.
- 세로 점선은 SPEC 의 기준 2 GB 와 100 ms 이다.

### 6.2 Energy

Raspberry Pi 5 에서 patch 1개를 넣어 patch 1개를 예측하는 최소 호출의 값은 아래 표이다 [[6](#ref-6)].

Table 15. Energy per inference on Raspberry Pi 5

| Model        | Energy / Inference (J) | Latency (ms) | Average Power (W) | Fine-tuning (min) | Cold Start (sec) | GPU   |
| :---:        | :---:                  | :---:        | :---:             | :---:             | :---:            | :---: |
| TiRex-2      | 0.582                  | 119.7        | 4.86              | N/A               | N/A              | None  |
| TiRex        | 0.510                  | 100.3        | 5.08              | N/A               | N/A              | None  |
| Toto-2.0-22m | 0.491                  | 110.3        | 4.45              | N/A               | N/A              | None  |
| Chronos-2    | 1.314                  | 262.1        | 5.01              | N/A               | N/A              | None  |
| TimesFM 2.5  | 5.124                  | 1,001.8      | 5.11              | N/A               | N/A              | None  |
| Toto-1.0     | 1.565                  | 325.7        | 4.81              | N/A               | N/A              | None  |

- Average power 는 energy 를 latency 로 나눈 값이다.
- Toto-1.0 은 sample 1개를 뽑는 조건이다.
- FLOPs, throughput, P50 과 P95 latency, peak VRAM 은 N/A 이다.

### 6.3 Hard Gate Decision

Table 16. Hard gate decision

| Model           | Params ≤ 50M | File ≤ 200 MB | RAM ≤ 2 GB | Latency ≤ 100 ms | CPU Execution | Decision     |
| :---:           | :---:        | :---:         | :---:      | :---:            | :---:         | :---:        |
| Chronos-3 Tiny  | PASS         | PASS          | N/A        | N/A              | PASS          | Undetermined |
| Chronos-3 Mini  | PASS         | PASS          | N/A        | N/A              | PASS          | Undetermined |
| Chronos-3 Small | FAIL         | FAIL          | N/A        | N/A              | PASS          | FAIL         |
| Chronos-3 Base  | FAIL         | FAIL          | N/A        | N/A              | FAIL          | FAIL         |
| Chronos-3 Large | FAIL         | FAIL          | N/A        | N/A              | FAIL          | FAIL         |
| Chronos-2       | FAIL         | FAIL          | PASS       | FAIL             | PASS          | FAIL         |
| TimesFM 3.0     | FAIL         | FAIL          | N/A        | N/A              | N/A           | FAIL         |
| TimesFM 2.5     | FAIL         | FAIL          | PASS       | FAIL             | PASS          | FAIL         |
| Moirai 2.0      | PASS         | PASS          | N/A        | N/A              | PASS          | Undetermined |
| TTM-R3          | PASS         | PASS          | N/A        | N/A              | PASS          | Undetermined |
| TTM-R2          | PASS         | PASS          | N/A        | N/A              | PASS          | Undetermined |
| TiRex           | PASS         | PASS          | PASS       | FAIL             | PASS          | FAIL         |
| TiRex-2         | FAIL         | FAIL          | PASS       | FAIL             | PASS          | FAIL         |
| MOMENT-small    | PASS         | PASS          | N/A        | N/A              | N/A           | Undetermined |
| Toto-2.0-4m     | PASS         | PASS          | N/A        | N/A              | N/A           | Undetermined |
| Toto-2.0-22m    | PASS         | PASS          | PASS       | FAIL             | PASS          | FAIL         |
| Toto-1.0        | FAIL         | FAIL          | PASS       | FAIL             | PASS          | FAIL         |
| Sundial         | FAIL         | FAIL          | N/A        | N/A              | N/A           | FAIL         |

- RAM 은 Pi 5, latency 는 C6015 의 2,048 step 공개값으로 판정했다. SPEC 의 latency 조건은 context 512 의 P95 이므로, 이 판정은 SPEC 조건의 판정을 대신하지 않는다.
- CPU Execution 은 출처에 CPU 실측이나 CPU 권장이 있을 때만 PASS 이다.
- Undetermined 는 확인된 미달은 없으나 공개값이 부족한 모델이다.

## 7. Robustness

### 7.1 Missing Data and Spike

SKAB 산업 센서 data 의 RMSE 증가율은 context 600, horizon 60 에서 아래 표이다 [[7](#ref-7)].

Table 17. RMSE increase under missing data and spike

| Test Condition                      | Chronos-2 | TimesFM 2.5 | TiRex |
| :---:                               | :---:     | :---:       | :---: |
| Missing 5% (random)                 | +0.9%     | +0.2%       | +0.8% |
| Missing 10% (random)                | +1.3%     | +0.4%       | +1.9% |
| Missing 20% (random)                | +1.8%     | +1.0%       | +3.0% |
| Contiguous missing 100 / 600 points | +1.1%     | +2.7%       | +1.2% |
| Contiguous missing 200 / 600 points | +2.7%     | +5.3%       | +3.1% |
| Contiguous missing 400 / 600 points | +8.0%     | +11.1%      | +7.8% |
| Spike +5σ                           | +0.8%     | +2.2%       | +1.1% |

Sensor noise 와 irregular sampling 은 N/A 이다.

### 7.2 Equipment Shift

장비 A 에서 장비 B 로 옮기는 실험의 공개값은 없으므로, 학습에 없던 발전소와 부하 구역의 nMAE 로 대신했다 [[3](#ref-3)]. 오차 증가율은 아래 식으로 구한다.

```math
D = 100 \times \frac{E_{\mathrm{shift}} - E_{\mathrm{clean}}}{E_{\mathrm{clean}}} \hspace{19em} (2)
```

$D$ 는 상대 오차 증가율 (%) 이고, $E_{\mathrm{clean}}$ 과 $E_{\mathrm{shift}}$ 는 조건이 바뀌기 전과 후의 오차이다. TTM 의 태양광 예측에서는 100 × (6.21 − 4.71) / 4.71 = 31.8% 이다.

Table 18. nMAE (%) at seen and unseen sites

| Model        | Solar, Seen | Solar, Unseen | Solar, D | Load, Seen | Load, Unseen | Load, D |
| :---:        | :---:       | :---:         | :---:    | :---:      | :---:        | :---:   |
| TimesFM      | 3.71        | 4.73          | +27.5%   | 2.82       | 3.11         | +10.3%  |
| Chronos-Bolt | 3.78        | 4.91          | +29.9%   | 2.86       | 3.03         | +5.9%   |
| Moirai-L     | 4.03        | 5.28          | +31.0%   | 2.95       | 3.99         | +35.3%  |
| MOMENT       | 4.18        | 4.86          | +16.3%   | 3.01       | 3.28         | +9.0%   |
| TTM          | 4.71        | 6.21          | +31.8%   | 3.10       | 5.13         | +65.5%  |
| PatchTST     | 4.18        | 6.76          | +61.7%   | 3.21       | 5.22         | +62.6%  |
| LSTM         | 6.71        | 12.35         | +84.1%   | 3.76       | 6.24         | +66.0%  |

### 7.3 Distribution Shift

ERCOT 부하 예측의 MASE 와, 여름을 clean 조건으로 두고 식 (2) 로 구한 $D$ 는 아래 표이다 [[4](#ref-4)].

Table 19. MASE under distribution shift

| Model      | Summer | Year 2023 | D, Year 2023 | Winter Storm Uri | D, Uri  | Holiday | D, Holiday |
| :---:      | :---:  | :---:     | :---:        | :---:            | :---:   | :---:   | :---:      |
| Chronos-2  | 0.329  | 0.444     | +35.0%       | 0.879            | +167.2% | 0.864   | +162.6%    |
| Moirai 2.0 | 0.378  | 0.395     | +4.5%        | 0.861            | +127.8% | 0.894   | +136.5%    |
| TTM-R2     | 0.456  | 0.700     | +53.5%       | 1.216            | +166.7% | 1.487   | +226.1%    |

## 8. Scorecard and Recommendation

### 8.1 Scorecard

Table 20. Evaluation status by axis and category

| Category                    | Axis  | Weight | Status / Measurement                                                 |
| :---:                       | :---: | :---:  | :---:                                                                |
| Task Capability             | A     | 5%     | Forecasting 전 모델; 그 외 Task 는 MOMENT 만 공개값 확인             |
| Prediction Performance      | A     | 20%    | MASE, CRPS 확인; forecasting R² N/A                                  |
| Multivariate Capability     | A     | 10%    | 다변량·공변량 task 점수 확인; channel ablation N/A                   |
| Small Data Capability       | B     | 25%    | DER, AULC (20–100%) 5개 TSFM, short context 4개 TSFM; 1–25% 구간 N/A |
| Small System Capability     | C     | 25%    | RAM, latency, energy 6개 모델; P95 N/A                               |
| Robustness & Generalization | -     | 5%     | Missing, spike, 미학습 site, distribution shift 확인; noise N/A      |
| Adaptation Capability       | -     | 5%     | Adaptation time N/A; Chronos-3 는 fine-tuning 미지원 [[10](#ref-10)] |
| Deployment Capability       | -     | 5%     | License, CPU 실행 확인                                               |

종합 점수는 N/A 인 지표가 있고 정규화에 쓰는 anchor 가 정해지지 않아 계산하지 않았다.

### 8.2 Recommendation

모델의 용도는 세 축의 공개값으로 정했으며, 아래 표이다.

Table 21. Suggested role by three axes

| Model           | A: Prediction                                                              | B: Small Data                     | C: Small System                                                            | Suggested Role                                 |
| :---:           | :---:                                                                      | :---:                             | :---:                                                                      | :---:                                          |
| Chronos-3 Mini  | GIFT-Eval MASE 0.665                                                       | N/A                               | 46.4M, 크기 조건 통과, latency 와 RAM 은 N/A                               | Zero-shot edge candidate                       |
| Chronos-3 Tiny  | GIFT-Eval MASE 0.677                                                       | N/A                               | 24.7M, 크기 조건 통과, latency 와 RAM 은 N/A                               | Zero-shot edge candidate                       |
| TTM-R2          | GIFT-Eval MASE 1.020                                                       | Context 24 h 의 MASE 5.73         | 0.8M, 평균 latency 3 ms                                                    | Low-latency edge candidate, context 512 h 이상 |
| Toto-2.0-22m    | fev-bench MASE skill 30.6%                                                 | N/A                               | C6015 latency 313 ms, peak memory 0.87 GB, 측정한 6개 모델 중 최소         | Edge candidate, 짧은 context 에서 재측정       |
| Moirai 2.0      | GIFT-Eval MASE 0.728                                                       | Context 24 h 의 MASE 1.304        | 11.4M, 평균 latency 25 ms, 비상업 license                                  | 연구용 비교                                    |
| TTM-R3          | GIFT-Eval MASE 0.724, fine-tuning 후 0.713                                 | N/A                               | 1.4M, 비상업 license                                                       | 연구용 비교                                    |
| Chronos-2       | GIFT-Eval MASE 0.698                                                       | Context 24 h 의 MASE 0.659        | 119.5M, 크기 조건 미달                                                     | Short-context reference                        |
| TiRex-2         | GIFT-Eval MASE 0.697                                                       | N/A                               | 82.5M, 크기 조건 미달, 긴 stream 에서 latency 와 memory 일정 [[6](#ref-6)] | Streaming reference                            |
| TiRex           | GIFT-Eval MASE 0.716, context 2,048 step 초과 시 정확도 급락 [[6](#ref-6)] | N/A                               | 35M, 크기 조건 통과, C6015 latency 972 ms, 별도 license                    | Streaming reference, context 2,048 step 이하   |
| MOMENT          | CMP RMSE 6.17, RF 는 2.72                                                  | LSTM 대비 DER 1.67× (MOMENT-Base) | 37.9M (MOMENT-small), 크기 조건 통과                                       | 다중 Task reference                            |
| Chronos-3 Large | GIFT-Eval MASE 0.637                                                       | N/A                               | 1,507.5M, GPU 필요                                                         | Accuracy reference                             |
| PatchTST        | GIFT-Eval MASE 0.849                                                       | LSTM 대비 DER 1.25×               | N/A                                                                        | Baseline                                       |
| LightGBM        | fev-bench MASE skill 21.7%                                                 | N/A                               | N/A                                                                        | Baseline                                       |
| RF              | CMP RMSE 2.72                                                              | N/A                               | N/A                                                                        | VM baseline                                    |

### 8.3 Next Action

N/A 와 Undetermined 를 채우는 절차는 아래 그림이다.

<img src="tsfm-benchmarking-report-ko_fig/fig5.svg" width="606" style="max-width: 100%;" alt="Fig 5">

Fig 5. Next action

대상은 Chronos-3 Tiny, Chronos-3 Mini, TTM, Toto-2.0-4m, Toto-2.0-22m, Moirai 2.0, TiRex, MOMENT-small 이다. 측정 조건은 Profile B (x86 4 cores, 8 GB, GPU 없음), context 512, horizon 32, channel 16 이다.

## References

<a id="ref-1"></a>[1] yRocket. [Time Series Foundation Model Benchmarking Specification](https://github.com/ykim2718/AIML/blob/main/Models/Time-Series-Foundation-Model/TSFM-Benchmarking/tsfm-benchmarking-spec-ko.md). GitHub.<br>
<a id="ref-2"></a>[2] Salesforce. (2026). [GIFT-Eval Leaderboard, revision 845a1a7](https://huggingface.co/spaces/Salesforce/GIFT-Eval/tree/845a1a762945567349a70bb347be6da9347e90b5/results). Hugging Face.<br>
<a id="ref-3"></a>[3] Za'ter, M. E., & Hodge, B.-M. (2026). [Empirical Assessment of Time-Series Foundation Models For Power System Forecasting Applications](https://arxiv.org/abs/2604.22077). *arXiv*, 2604.22077. Table 3, 4, 6, 8.<br>
<a id="ref-4"></a>[4] Simeone, L. (2026). [Time Series Foundation Models for Energy Load Forecasting on Consumer Hardware: A Multi-Dimensional Zero-Shot Benchmark](https://arxiv.org/abs/2602.10848). *arXiv*, 2602.10848. Table 1, 3, 4.<br>
<a id="ref-5"></a>[5] AutoGluon. [fev-bench results, commit 1fbc450](https://github.com/autogluon/fev/tree/1fbc4502f366f602cb5e315ff70555dbfc9abdb3/benchmarks/fev_bench/results). GitHub.<br>
<a id="ref-6"></a>[6] Pichler, M., Podest, P., Klambauer, G., & Hochreiter, S. (2026). [Time Series Foundation Models on the Edge](https://arxiv.org/abs/2611.30404). *arXiv*, 2611.30404. Table 3, 7.<br>
<a id="ref-7"></a>[7] Varverakis, E., Michael, P., & Trihinas, D. (2026). [Evaluating the Robustness of Zero-Shot Time Series Models Against Data Degradation in Industrial Sensor Streams](https://doi.org/10.3390/fi18100550). *Future Internet*, 18(10), 550. Table 2.<br>
<a id="ref-8"></a>[8] Rico, J. A., Raghavan, N., & Jayavelu, S. (2025). [TS-HINT: Enhancing Semiconductor Time Series Regression Using Attention Hints From Large Language Model Reasoning](https://arxiv.org/abs/2512.05419). *arXiv*, 2512.05419. Table 3.<br>
<a id="ref-9"></a>[9] Ma, S., Flanigan, K. A., & Bergés, M. (2026). [Benchmarking time-series foundation models for multitask predictive maintenance in digital twins](https://doi.org/10.3389/fpace.2026.1937868). *Frontiers in Aerospace Engineering*, 5, 1937868.<br>
<a id="ref-10"></a>[10] amazon. [amazon/chronos-3-tiny](https://huggingface.co/amazon/chronos-3-tiny). Hugging Face, model card.<br>
<a id="ref-11"></a>[11] amazon. [amazon/chronos-2](https://huggingface.co/amazon/chronos-2). Hugging Face, model card.<br>
<a id="ref-12"></a>[12] google. [google/timesfm-3.0-pytorch](https://huggingface.co/google/timesfm-3.0-pytorch). Hugging Face, model card.<br>
<a id="ref-13"></a>[13] google. [google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch). Hugging Face, model card.<br>
<a id="ref-14"></a>[14] Salesforce. [Salesforce/moirai-2.0-R-small](https://huggingface.co/Salesforce/moirai-2.0-R-small). Hugging Face, model card.<br>
<a id="ref-15"></a>[15] ibm-research. [ibm-research/ttm-r3](https://huggingface.co/ibm-research/ttm-r3). Hugging Face, model card.<br>
<a id="ref-16"></a>[16] ibm-granite. [ibm-granite/granite-timeseries-ttm-r2](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2). Hugging Face, model card.<br>
<a id="ref-17"></a>[17] NX-AI. [NX-AI/TiRex](https://huggingface.co/NX-AI/TiRex). Hugging Face, model card.<br>
<a id="ref-18"></a>[18] NX-AI. [NX-AI/TiRex-2](https://huggingface.co/NX-AI/TiRex-2). Hugging Face, model card.<br>
<a id="ref-19"></a>[19] AutonLab. [AutonLab/MOMENT-1-small](https://huggingface.co/AutonLab/MOMENT-1-small). Hugging Face, model card.<br>
<a id="ref-20"></a>[20] Datadog. [Datadog/Toto-2.0-4m](https://huggingface.co/Datadog/Toto-2.0-4m). Hugging Face, model card.<br>
<a id="ref-21"></a>[21] Datadog. [Datadog/Toto-2.0-22m](https://huggingface.co/Datadog/Toto-2.0-22m). Hugging Face, model card.<br>
<a id="ref-22"></a>[22] Datadog. [Datadog/Toto-Open-Base-1.0](https://huggingface.co/Datadog/Toto-Open-Base-1.0). Hugging Face, model card.<br>
<a id="ref-23"></a>[23] thuml. [thuml/sundial-base-128m](https://huggingface.co/thuml/sundial-base-128m). Hugging Face, model card.<br>
<a id="ref-24"></a>[24] Goswami, M., Szafer, K., Choudhry, A., Cai, Y., Li, S., & Dubrawski, A. (2024). [MOMENT: A Family of Open Time-series Foundation Models](https://arxiv.org/abs/2402.03885). *arXiv*, 2402.03885. Table 4, 6.

---

## Appendix A. Terminology

### A.1 Glossary

- **anchor**: 지표값을 0 과 100 점으로 옮길 때 0 점과 100 점에 대응하는 두 지표값.
- **context**: 예측할 때 모델에 넣는 과거 구간의 시점 수.
- **hard gate**: 하나라도 미달하면 배포 후보에서 제외하는 필수 조건.
- **horizon**: 예측하는 미래 구간의 시점 수.
- **linear probing**: 사전 학습한 parameter 를 고정하고 마지막 선형 layer 만 학습하는 방법.
- **MASE skill**: Seasonal naive 대비 MASE 비율의 기하평균을 1 에서 빼고 100 을 곱한 값.
- **Pareto frontier**: 다른 모델보다 모든 지표에서 같거나 나쁘면서 하나 이상에서 더 나쁜 모델을 뺀 나머지 모델의 집합.
- **patch**: 연속한 시점 여러 개를 묶어 모델이 한 단위로 처리하는 구간.
- **seasonal naive**: 한 계절 길이 전의 관측값을 그대로 예측값으로 쓰는 방법.
- **short context**: 모델에 넣는 과거 구간이 짧은 조건.
- **zero-shot**: 대상 data 로 모델 parameter 를 바꾸지 않고 예측하는 조건.

### A.2 Abbreviations

- **ARIMA**: Autoregressive Integrated Moving Average
- **AUC**: Area Under the Curve
- **AULC**: Area Under Learning Curve
- **CI**: Confidence Interval
- **CMP**: Chemical Mechanical Planarization
- **CNN**: Convolutional Neural Network
- **CRPS**: Continuous Ranked Probability Score
- **DER**: Data Efficiency Ratio
- **DTW**: Dynamic Time Warping
- **ERCOT**: Electric Reliability Council of Texas
- **FLOPs**: Floating Point Operations
- **GBDT**: Gradient Boosting Decision Tree
- **LSTM**: Long Short-Term Memory
- **MASE**: Mean Absolute Scaled Error
- **MSE**: Mean Squared Error
- **nMAE**: Normalized Mean Absolute Error
- **RF**: Random Forest
- **RMSE**: Root Mean Squared Error
- **RUL**: Remaining Useful Life
- **SARIMA**: Seasonal Autoregressive Integrated Moving Average
- **SKAB**: Skoltech Anomaly Benchmark
- **TFT**: Temporal Fusion Transformer
- **TSFM**: Time Series Foundation Model
- **TTM**: Tiny Time Mixers
- **VM**: Virtual Metrology
