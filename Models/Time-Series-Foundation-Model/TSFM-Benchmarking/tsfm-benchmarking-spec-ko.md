# Time Series Foundation Model Benchmarking Specification
Version 0 | Created: 2026-12-27 | Updated: 2026-12-27 05:55 MST<br>
총 454 줄 | 읽기 약 30 분 | 이해 약 1.5 시간 (이공계 학부 4학년 기준)

- [1. Scope and Context](#1-scope-and-context)
- [2. Candidate Models and Baselines](#2-candidate-models-and-baselines)
    - [2.1 Candidate Models](#21-candidate-models)
    - [2.2 Baseline Models](#22-baseline-models)
- [3. Evaluation Categories](#3-evaluation-categories)
    - [3.1 Category Weights](#31-category-weights)
    - [3.2 Task Capability](#32-task-capability)
- [4. Data Schema and Experimental Design](#4-data-schema-and-experimental-design)
    - [4.1 Data Schema](#41-data-schema)
    - [4.2 Dataset Candidates](#42-dataset-candidates)
    - [4.3 Common Experiment Matrix](#43-common-experiment-matrix)
- [5. Small Data Capability](#5-small-data-capability)
    - [5.1 Tests](#51-tests)
    - [5.2 DER](#52-der)
    - [5.3 AULC](#53-aulc)
- [6. Small System Capability](#6-small-system-capability)
    - [6.1 Metrics](#61-metrics)
    - [6.2 Hardware Profiles](#62-hardware-profiles)
    - [6.3 Small System Acceptance Criteria](#63-small-system-acceptance-criteria)
    - [6.4 Measurement Conditions](#64-measurement-conditions)
- [7. Multivariate, Robustness and Adaptation](#7-multivariate-robustness-and-adaptation)
- [8. Execution, Acceptance and Reporting](#8-execution-acceptance-and-reporting)
    - [8.1 Execution Procedure](#81-execution-procedure)
    - [8.2 Acceptance and Selection](#82-acceptance-and-selection)
    - [8.3 Ternary Bubble Chart](#83-ternary-bubble-chart)
    - [8.4 Output Record](#84-output-record)
- [Appendix A. Terminology](#appendix-a-terminology)
    - [A.1 Glossary](#a1-glossary)
    - [A.2 Abbreviations](#a2-abbreviations)

## 1. Scope and Context

목적은 TSFM 의 산업 적용 가능성을 기존 경량 AI/ML 모델과 동일한 조건에서 평가하는 것이다. 모델의 우월성을 전제하지 않으며, 반도체 공정·장비 데이터의 소량 학습과 자원 제약을 우선한다.

Table 1. Evaluation axes

| Axis  | Capability              | Scope                                                  |
| :---: | :---:                   | :---:                                                  |
| *A*   | Prediction Capability   | 예측 정확도, 적용 Task 및 다변량 성능                  |
| *B*   | Small Data Capability   | Zero-shot, few-shot, label efficiency 및 short context |
| *C*   | Small System Capability | CPU-only, RAM/VRAM, latency 및 에너지                  |

<img src="tsfm-benchmarking-spec-ko_fig/fig1.svg" width="606" style="max-width: 100%;" alt="Fig 1">

Fig 1. Benchmarking flow

성능은 실험을 통해서만 확정하며, 임계값과 hardware profile 은 초기 제안값이다.

## 2. Candidate Models and Baselines

### 2.1 Candidate Models

Table 2. Candidate models

| Model                                                                  | Developer  | Parameters (Reference) | Strength / Purpose        | Weakness / To Verify     |
| :---:                                                                  | :---:      | :---:                  | :---:                     | :---:                    |
| [Chronos-3](https://chronos-ts.ai/)                                    | Amazon     | 25M–1.5B               | 크기별 성능/비용 비교     | 버전·배포 상태 확인 필요 |
| [Chronos-2](https://github.com/amazon-science/chronos-forecasting)     | Amazon     | 120M                   | 다변량·외생변수·zero-shot | 리소스 부담 검증         |
| [TimesFM 2.5](https://github.com/google-research/timesfm)              | Google     | 200M                   | 범용 전망·긴 context      | 변수 상호작용 검증       |
| [Moirai 2.0](https://github.com/SalesforceAIResearch/uni2ts)           | Salesforce | 11M급                  | 경량·확률적 예측          | 다변량 상호작용 검증     |
| [TTM](https://github.com/ibm-granite/granite-tsfm)                     | IBM        | 1M–5M급                | 초경량·CPU·few-shot       | 복잡 패턴 표현력 검증    |
| [TiRex](https://github.com/NX-AI/tirex)                                | NX-AI      | 35M                    | xLSTM 기반 경량 예측      | 단변량 중심              |
| [MOMENT](https://github.com/moment-timeseries-foundation-model/moment) | 연구팀     | 40M–385M급             | 예측·분류·이상탐지·복원   | Task별 성능 검증         |
| [Toto](https://github.com/DataDog/toto)                                | Datadog    | 151M                   | 다변량·모니터링 예측      | 경량 운영 가능성 검증    |
| [Sundial](https://github.com/thuml/Sundial)                            | Tsinghua   | 128M                   | 확률적 예측               | 단변량 중심              |

<img src="tsfm-benchmarking-spec-ko_fig/fig2.svg" width="606" style="max-width: 100%;" alt="Fig 2">

Fig 2. Model size comparison of representative checkpoints

\* 는 공식 checkpoint 로 확인하지 않은 명칭과 수치이다.

- 후보와 규모는 참고 정보이며, 최신 사양과 존재 여부를 검증하지 않았다. 실행 전에 공식 checkpoint 로 검증한다.
- Chronos-3 는 공식 공개 버전을 확인한 뒤 포함하고, 불확실하면 제외한다.
- 모델 크기는 RAM/latency 실측을 대체하지 않는다.

### 2.2 Baseline Models

Table 3. Baseline models

| Category       | Candidates                         |
| :---:          | :---:                              |
| Statistical    | Naive, seasonal naive, ARIMA, VAR  |
| Traditional ML | Ridge, PLS, XGBoost, LightGBM      |
| Lightweight DL | DLinear, NLinear                   |
| Sequence       | LSTM, GRU, TCN                     |
| Transformer    | PatchTST, iTransformer             |
| Existing       | 현업 사용 모델 및 공정별 기존 모델 |

첫 실험 우선순위는 TTM → Moirai 2.0 → TiRex → Chronos-2 → 확인된 Chronos 경량/대형 계열 → MOMENT → 경량 baseline 이다. 지원하지 않는 Task 는 N/A 로 처리한다.

## 3. Evaluation Categories

### 3.1 Category Weights

Table 4. Evaluation categories and weights

| Category                    | Weight (Proposed) | Primary Metric                  |
| :---:                       | :---:             | :---:                           |
| Task Capability             | 5%                | Supported Task Coverage         |
| Prediction Performance      | 20%               | R², MASE, F1                    |
| Small Data Capability       | 25%               | DER, AULC                       |
| Small System Capability     | 25%               | RAM, Latency, Energy            |
| Multivariate Capability     | 10%               | Cross-variable Prediction Skill |
| Robustness & Generalization | 5%                | Performance Degradation         |
| Adaptation Capability       | 5%                | Adaptation Time                 |
| Deployment Capability       | 5%                | Deployment Requirements         |
| Total                       | 100%              | Small Data + Small System = 50% |

### 3.2 Task Capability

Table 5. Tasks and metrics

| Task                     | Metric                 | Industrial Application |
| :---:                    | :---:                  | :---:                  |
| Forecasting              | RMSE, MASE, R²         | 공정 상태 예측         |
| Regression               | R², NRMSE              | VM                     |
| Anomaly Detection        | F1, Recall, FPR, AUPRC | FDC                    |
| Classification           | Macro-F1               | Fault Classification   |
| RUL                      | MAE, RMSE              | Predictive Maintenance |
| Imputation               | RMSE, MAE              | 센서 결측 복원         |
| Representation Learning  | Linear Probe 성능      | Feature Extraction     |
| Probabilistic Prediction | CRPS, Pinball Loss     | 불확실성 정량화        |

Forecasting 과 VM Regression 은 별개의 Task 로 평가한다. 미래 시계열 예측 성능이 높아도 wafer 물성 예측 성능이 높은 것은 아니다.

## 4. Data Schema and Experimental Design

### 4.1 Data Schema

Table 6. Data schema

| Field              | SPEC                                                                                        |
| :---:              | :---:                                                                                       |
| Input              | series_id, timestamp, channel_id (또는 채널별 열), value; optional known_future_covariates  |
| Target             | forecast target / VM scalar / anomaly label / class / RUL 등 Task별 정의                    |
| Grouping           | wafer_id, run_id, lot_id, equipment_id, recipe_id (가용 시)                                 |
| Split              | 시간순 train/validation/test, 필요 시 equipment holdout; Test 고정                          |
| Independent sample | Wafer / Run / Lot 등 독립 단위. 중첩 window 수와 혼동 금지                                  |
| Data leakage       | Train split 에서만 scaling, imputation 및 preprocessing fit; 사전학습 데이터 포함 여부 기록 |
| Reproducibility    | dataset checksum, split manifest, seed, checkpoint ID, commit, package version 기록         |

### 4.2 Dataset Candidates

Table 7. Dataset candidates

| Dataset                                                        | Main Use                                            |
| :---:                                                          | :---:                                               |
| [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval) | 범용 시계열 forecasting                             |
| [fev-bench](https://github.com/autogluon/fev)                  | Zero-shot 및 covariates                             |
| ETT                                                            | 다변량 장기 예측                                    |
| NASA C-MAPSS                                                   | RUL                                                 |
| Tennessee Eastman Process                                      | 공정 이상 탐지                                      |
| SWaT / WADI                                                    | 다변량 이상 탐지                                    |
| SECOM                                                          | 공정 feature 기반 분류 (연속 센서 forecasting 아님) |
| Synthetic                                                      | Noise, drift, cross-variable dependency 제어        |
| Proprietary Industrial                                         | 반도체 공정·장비의 실제 일반화 검증                 |

### 4.3 Common Experiment Matrix

Table 8. Common experiment matrix

| Variable                        | Levels                                                        |
| :---:                           | :---:                                                         |
| Training data ratio             | 0, 1, 5, 10, 25, 50, 100%                                     |
| Independent samples (별도 실험) | 10, 30, 50, 100, 500, 1,000                                   |
| Context length *L*              | 32, 64, 128, 256, 512, 1,024                                  |
| Forecast horizon *H*            | 1, 8, 32, 64, 128                                             |
| Channels *Ch*                   | 1, 8, 32, 128, 512                                            |
| Adaptation method               | Zero-shot, Linear Probe, PEFT, Full Fine-tuning, From Scratch |
| Random seed                     | 최소 5개, 동일 split / seed 로 비교                           |

- 전수 조합 대신 기준 조건에서 1개 축씩 변경하고, 핵심 조합 (Small Data × Small System) 을 추가로 평가한다.
- 미지원 context/horizon/채널은 N/A 이며, 임의 패딩·절단을 사용하면 방법을 기록한다.

## 5. Small Data Capability

### 5.1 Tests

Table 9. Small data tests

| Test             | Definition                                                      |
| :---:            | :---:                                                           |
| Zero-shot        | 대상 데이터로 모델 파라미터 업데이트 없음; 입력 context 는 허용 |
| Few-shot         | 제한된 대상 학습 데이터로 adaptation                            |
| Short-context    | 입력 데이터 길이만 감소, 학습 데이터 수와 분리                  |
| Label efficiency | 라벨 수에 따른 regression/classification 등 성능                |

### 5.2 DER

```math
\mathrm{DER}(\tau) = \frac{N_{\mathrm{baseline}}(\tau)}{N_{\mathrm{model}}(\tau)} \hspace{19em} (1)
```

- $N_{\mathrm{baseline}}(\tau)$ 와 $N_{\mathrm{model}}(\tau)$ 는 baseline 과 평가 모델이 목표 성능 $\tau$ 에 처음 도달한 학습 샘플 수이다.
- DER 는 목표 성능 $\tau$ 를 처음 달성한 관측 학습 샘플 수의 비율이다. 예: baseline 1,000개, TSFM 100개 → DER = 10.
- 목표 미달은 Not reached, 0개에서 목표 달성 시 Zero-shot met 으로 표시하여 0 으로 나누지 않는다.
- 학습량 대신 모델 선정 비용이나 inference context 길이를 혼합하지 않는다.

### 5.3 AULC

```math
\mathrm{AULC} = \frac{1}{p_{\max} - p_{\min}} \int_{p_{\min}}^{p_{\max}} S(p) \, dp \hspace{19em} (2)
```

- 높을수록 좋은 성능 $S(p)$ 를 데이터 비율 $p$ 에 대해 사다리꼴 적분한다. $p_{\min}$ 과 $p_{\max}$ 는 적분 범위의 양 끝이다.
- 공통 범위는 0–25% 를 권장한다. 0% 에서 학습형 baseline 이 정의되지 않으면 1–25% 로 통일하고 zero-shot 은 별도로 표기한다.
- 목표, 적분 범위, 정규화 및 seed 집계 규칙을 사전에 고정한다.

<img src="tsfm-benchmarking-spec-ko_fig/fig3.svg" width="606" style="max-width: 100%;" alt="Fig 3">

Fig 3. Small data evaluation flow

집계는 seed 평균 ± 표준편차와, 가능한 경우 95% CI 로 한다. 데이터 비율별로 동일한 subset ID 를 사용하고, validation 으로만 hyperparameter 를 선택한다.

## 6. Small System Capability

### 6.1 Metrics

Table 10. Small system metrics

| Metric                      | Unit      | Direction |
| :---:                       | :---:     | :---:     |
| Parameters                  | M         | ↓         |
| Model artifact size         | MB        | ↓         |
| FLOPs / inference           | GFLOPs    | ↓         |
| Peak RAM / VRAM             | MB        | ↓         |
| Inference latency P50 / P95 | ms        | ↓         |
| Throughput                  | samples/s | ↑         |
| Cold start time             | s         | ↓         |
| Fine-tuning time            | min       | ↓         |
| Trainable parameters        | M         | ↓         |
| Energy / inference          | J         | ↓         |
| Average power               | W         | ↓         |

### 6.2 Hardware Profiles

Table 11. Hardware profiles

| Profile                | CPU         | RAM   | GPU        | Use Case     |
| :---:                  | :---:       | :---: | :---:      | :---:        |
| A — Ultra-light Edge   | ARM 4 cores | 4 GB  | None       | 장비 탑재    |
| B — Industrial Edge PC | x86 4 cores | 8 GB  | None       | 산업용 PC    |
| C — Small AI System    | 8 cores     | 16 GB | 8 GB VRAM  | 현장 AI 서버 |
| D — Reference System   | 16 cores    | 64 GB | 24 GB VRAM | 비교 기준    |

### 6.3 Small System Acceptance Criteria

Table 12. Small system acceptance criteria (initial proposal)

| Metric               | Threshold / Requirement         |
| :---:                | :---:                           |
| Parameters           | ≤ 50M                           |
| Model artifact size  | ≤ 200 MB                        |
| Peak RAM             | ≤ 2 GB                          |
| GPU requirement      | None                            |
| P95 latency          | ≤ 100 ms                        |
| Internet requirement | None (offline inference)        |
| Fine-tuning          | 가능 여부 및 비용 별도 기록     |
| Precision            | FP32, FP16, INT8 (지원 시) 비교 |

### 6.4 Measurement Conditions

- 공통 측정: Profile B, batch = 1, *L* = 512, *H* = 32, *Ch* = 16 (별도 자원 기준점), precision = FP32, 동일 CPU thread 수, 20회 warm-up 후 200회 이상 inference.
- Cold start 는 별도로 반복 측정한다.
- 모델 로딩·전처리를 포함한 end-to-end latency 와 모델 forward latency 를 구별한다.
- FLOPs 및 전력 계측이 불가하면 N/A 로 남기며, 임의 추정값을 실측처럼 쓰지 않는다.

## 7. Multivariate, Robustness and Adaptation

Table 13. Test conditions

| Item                      | Test Condition                                          |
| :---:                     | :---:                                                   |
| Cross-variable dependency | 선형·비선형 상호관계, 채널 shuffle / ablation           |
| Time-lag dependency       | 지연 시간별 예측                                        |
| Exogenous variables       | Recipe, Setpoint, Control Input                         |
| Missing data              | 0, 5, 10, 30%                                           |
| Sensor noise              | SNR 10, 20, 30 dB                                       |
| Irregular sampling        | 불규칙 sampling 및 resampling 비용                      |
| Distribution shift        | 공정 조건 변화                                          |
| Equipment shift           | 장비 A → B                                              |
| Concept drift             | 장기 공정 특성 변화                                     |
| Sensor failure            | 채널 전체 누락                                          |
| Unseen pattern            | 학습되지 않은 패턴                                      |
| Adaptation                | 새 장비의 sample 수, 시간, 메모리, trainable parameters |

```math
D = 100 \times \frac{E_{\mathrm{shift}} - E_{\mathrm{clean}}}{E_{\mathrm{clean}}} \hspace{19em} (3)
```

- $D$ 는 상대 오차 증가율 (%) 이다. $E_{\mathrm{clean}}$ 과 $E_{\mathrm{shift}}$ 는 변화 전과 후의 오류 $E$ 이다.
- $E$ 는 낮을수록 좋은 오류 지표이며 $E_{\mathrm{clean}} > 0$ 일 때 사용한다. R²·F1 은 절대 점수 차이도 병기한다.
- 다변량 입력 가능 여부와 실제 변수 상호작용 학습 능력은 구분한다.

## 8. Execution, Acceptance and Reporting

### 8.1 Execution Procedure

<img src="tsfm-benchmarking-spec-ko_fig/fig4.svg" width="606" style="max-width: 100%;" alt="Fig 4">

Fig 4. Execution procedure

Table 14. Required outputs

| Step            | Required output                                                                         |
| :---:           | :---:                                                                                   |
| 01 — Config     | model/checkpoint, Task, dataset, split, metrics, budgets, seed, *L*/*H*/*Ch*, precision |
| 02 — Prediction | prediction, ground truth, error metrics, per-group performance                          |
| 03 — Efficiency | data curve, DER, AULC, timing, peak memory, artifact size, energy                       |
| 04 — Robustness | noise/missing/shift condition별 결과 및 degradation                                     |
| 05 — Decision   | hard gate pass/fail, Pareto frontier, ternary bubble chart, 장단점, 권장 사용 환경      |

### 8.2 Acceptance and Selection

- 동일 Task 와 동일 test set 에서만 점수를 직접 비교한다.
- 필수 조건 미달 모델은 Small System 배포 후보에서 제외하되 reference 로 유지한다.
- Hard gate 와 별개로 정확도–latency–RAM 의 Pareto frontier 를 산출한다.
- 종합 점수는 사전 정의한 지표별 anchor 로 0–100 정규화하고 가중합한다. 미측정·N/A 를 0 으로 치환하거나 가중치를 임의로 재배분하지 않는다. 비교 가능한 평가 범위에서만 산출한다.

### 8.3 Ternary Bubble Chart

세 축의 균형과 총점을 한 그림에서 비교한다. 위치는 총점 *s* 에서 각 축이 차지하는 비율로, bubble 면적은 *s* 로 정한다.

```math
s = A + B + C \hspace{19em} (4)
```

```math
(a, b, c) = \left( \frac{A}{s}, \frac{B}{s}, \frac{C}{s} \right) \hspace{19em} (5)
```

```math
x = c + \frac{a}{2} \hspace{19em} (6)
```

```math
y = \frac{\sqrt{3}}{2} a \hspace{19em} (7)
```

```math
r = r_{\max} \sqrt{\frac{s}{300}} \hspace{19em} (8)
```

$a$, $b$, $c$ 는 *s* 에서 각 축이 차지하는 비율이며 합은 1 이다. $(x, y)$ 는 한 변이 1 인 정삼각형 안의 bubble 중심이고, $r$ 은 bubble 반지름, $r_{\max}$ 는 *s* = 300 일 때의 반지름이다.

Table 15. Chart encoding

| Element     | Value                                               | Range       |
| :---:       | :---:                                               | :---:       |
| *A*         | Prediction Performance 점수 (R², MASE, F1)          | 0–100       |
| *B*         | Small Data Capability 점수 (DER, AULC)              | 0–100       |
| *C*         | Small System Capability 점수 (RAM, Latency, Energy) | 0–100       |
| Position    | (*A*/*s*, *B*/*s*, *C*/*s*)                         | 합 100%     |
| Bubble area | *s*                                                 | 0–300       |
| Color       | Table 12 의 hard gate                               | Pass / Fail |

- *A*, *B*, *C* 는 8.2 의 지표별 anchor 로 정규화한 값이며, 축 안에서 지표를 합치는 규칙은 실행 전에 고정한다.
- *s* 는 세 축을 같은 비중으로 더한 값이며, Table 4 의 가중치를 쓰는 종합 점수와 다르다.
- 중심에 가까울수록 세 축이 균형을 이룬다. 위치만으로는 우열을 정하지 않고 bubble 면적과 함께 읽는다.
- 한 축이라도 N/A 이거나 *s* = 0 이면 그리지 않고, 제외한 모델을 기록한다.
- 한 그림에는 동일 Task, 동일 test set, 동일 hardware profile 의 결과만 넣는다.

<img src="tsfm-benchmarking-spec-ko_fig/fig5.svg" width="606" style="max-width: 100%;" alt="Fig 5">

Fig 5. Ternary bubble chart of *s* = *A* + *B* + *C* (example values)

M1 부터 M6 은 그림 형식을 보이기 위한 가상의 모델이며, 실측값이 아니다.

Table 16. Example values used in Fig 5 (not measured)

| Model | *A*   | *B*   | *C*   | *s*   | *A*/*s* (%) | *B*/*s* (%) | *C*/*s* (%) | Hard gate |
| :---: | :---: | :---: | :---: | :---: | :---:       | :---:       | :---:       | :---:     |
| M1    | 72    | 60    | 84    | 216   | 33.3        | 27.8        | 38.9        | Pass      |
| M2    | 36    | 30    | 42    | 108   | 33.3        | 27.8        | 38.9        | Pass      |
| M3    | 90    | 75    | 15    | 180   | 50.0        | 41.7        | 8.3         | Fail      |
| M4    | 85    | 40    | 55    | 180   | 47.2        | 22.2        | 30.6        | Fail      |
| M5    | 30    | 80    | 70    | 180   | 16.7        | 44.4        | 38.9        | Pass      |
| M6    | 30    | 15    | 95    | 140   | 21.4        | 10.7        | 67.9        | Pass      |

M1 과 M2 는 비율이 같아 위치가 겹치고, 총점의 차이는 bubble 면적으로만 구별된다.

실측 결과는 [fig5_example.csv](tsfm-benchmarking-spec-ko_fig/fig5_example.csv) 와 같은 열로 저장하고 [ternary_bubble.py](src/ternary_bubble.py) 로 그린다.

```bash
python src/ternary_bubble.py --input <INPUT_CSV> --output <OUTPUT_SVG>
```

### 8.4 Output Record

아래는 machine-readable output record 의 예시 스키마이다.

```json
{
  "run_id": "...", "model_id": "...", "checkpoint": "...",
  "task": "forecasting", "dataset_id": "...", "split_id": "...",
  "seed": 42, "training_ratio": 0.10, "n_independent": 100,
  "context": 512, "horizon": 32, "channels": 16,
  "hardware_profile": "B", "precision": "fp32",
  "metrics": {"mase": null, "r2": null, "peak_ram_mb": null,
              "latency_p95_ms": null, "energy_j": null},
  "ternary": {"A": null, "B": null, "C": null, "s": null},
  "status": "not_run", "notes": []
}
```

완료 조건은 설정·분할·버전·원시 측정값·집계 결과가 추적 가능하고, 실패 원인/OOM/미지원 항목도 남아 있는 것이다.

---

## Appendix A. Terminology

### A.1 Glossary

- **anchor**: 지표값을 0 과 100 점으로 옮길 때 기준으로 삼는 두 지표값.
- **context**: 예측할 때 모델에 입력하는 과거 구간.
- **few-shot**: 적은 수의 대상 학습 데이터로 모델을 adaptation 하는 조건.
- **hard gate**: 하나라도 미달하면 배포 후보에서 제외하는 필수 조건.
- **horizon**: 예측하는 미래 구간의 시점 수.
- **Pareto frontier**: 다른 모델보다 모든 지표에서 같거나 나쁘면서 하나 이상에서 더 나쁜 모델을 뺀 나머지 모델의 집합.
- **zero-shot**: 대상 데이터로 모델 파라미터를 업데이트하지 않고 예측하는 조건.

### A.2 Abbreviations

- **ARIMA**: Autoregressive Integrated Moving Average
- **AULC**: Area Under Learning Curve
- **AUPRC**: Area Under the Precision-Recall Curve
- **CI**: Confidence Interval
- **CRPS**: Continuous Ranked Probability Score
- **DER**: Data Efficiency Ratio
- **ETT**: Electricity Transformer Temperature
- **FDC**: Fault Detection and Classification
- **FLOPs**: Floating Point Operations
- **FPR**: False Positive Rate
- **GRU**: Gated Recurrent Unit
- **LSTM**: Long Short-Term Memory
- **MAE**: Mean Absolute Error
- **MASE**: Mean Absolute Scaled Error
- **NRMSE**: Normalized Root Mean Squared Error
- **OOM**: Out of Memory
- **PEFT**: Parameter-Efficient Fine-Tuning
- **PLS**: Partial Least Squares
- **RMSE**: Root Mean Squared Error
- **RUL**: Remaining Useful Life
- **SNR**: Signal-to-Noise Ratio
- **TCN**: Temporal Convolutional Network
- **TSFM**: Time Series Foundation Model
- **TTM**: Tiny Time Mixers
- **VAR**: Vector Autoregression
- **VM**: Virtual Metrology
