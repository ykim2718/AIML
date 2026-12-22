# Semiconductor Equipment AX Development Stages
Version 1 | Created: 2026-12-06 | Updated: 2026-12-22 11:22 CST<br>
총 345 줄 | 읽기 약 20 분 | 이해 약 1 시간 (이공계 학부 4학년 기준)

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Notation](#3-notation)
- [4. Taxonomy and its Hierarchy](#4-taxonomy-and-its-hierarchy)
    - [4.1 Comparison](#41-comparison)
- [5. KPI Definitions](#5-kpi-definitions)
    - [5.1 Stage 1. Data Engineering](#51-stage-1-data-engineering)
    - [5.2 Stage 2. Single-Equipment Modeling](#52-stage-2-single-equipment-modeling)
    - [5.3 Stage 3. Multi-Equipment Modeling](#53-stage-3-multi-equipment-modeling)
    - [5.4 Stage 4. Model Reliability Engineering](#54-stage-4-model-reliability-engineering)
    - [5.5 Stage 5. Integrated Process Intelligence](#55-stage-5-integrated-process-intelligence)
    - [5.6 Stage 6. Equipment AI Agent](#56-stage-6-equipment-ai-agent)
    - [5.7 Stage 7. Multi-Equipment AI Orchestration](#57-stage-7-multi-equipment-ai-orchestration)
    - [5.8 Stage 8. Production Engineering and Deployment](#58-stage-8-production-engineering-and-deployment)
    - [5.9 Stage 9. Autonomous Operation](#59-stage-9-autonomous-operation)
- [Appendix A. Terminology](#appendix-a-terminology)

## 1. Purpose

**Problem Statement**:<br>
반도체 장비의 AX 를 진행할 때 단계마다 무엇을 개발하고 언제 다음 단계로 넘어갈지를 판정할 기준이 정해져 있지 않다.

**Goal**:

1. 장비 AX 를 9 단계로 나누고, 단계마다 VM, APC, FDC 세 영역에서 개발할 기술을 정한다.
2. 단계마다 exit criteria 와 KPI 의 정의, 식, 목표값을 정해, 다음 단계로 넘어갈지를 KPI 값으로 판정할 수 있게 한다.

**Non-Goal**:

- 각 기술의 원리와 구현 방법은 다루지 않는다.
- KPI 목표값은 제안값이며, 장비와 공정에 맞춘 목표값은 다루지 않는다.

## 2. Summary

- 반도체 장비의 AX 는 Data Engineering 부터 Autonomous Operation 까지 9 단계로 나뉘며, 단계마다 VM, APC, FDC 세 영역에서 개발할 기술이 정해져 있다.
- 단계는 단일 장비 model, 다장비 model, model 신뢰성, 공정 통합, 장비 AI agent, 다장비 AI orchestration, 양산 배포를 거쳐 자율 운영으로 이어진다.
- 다음 단계로 넘어갈지는 단계마다 정한 exit criteria 와 영역마다 정한 KPI 의 목표값으로 판정한다.
- KPI 목표값은 제안값이며, 목표를 ↑ 나 ↓ 로 적은 KPI 는 목표값 대신 높이거나 낮출 방향만 정한다.

## 3. Notation

KPI 식에 쓰는 기호는 Table 1 이다.

Table 1. Symbols in KPI formulas

| Symbol | Meaning                   | Symbol | Meaning                           |
| :---:  | :---:                     | :---:  | :---:                             |
| y      | 실측값 (metrology)        | TP     | 실제 fault 를 fault 로 판정한 수  |
| ŷ      | 예측값                    | FN     | 실제 fault 를 놓친 수             |
| N      | 대상 wafer 또는 run 의 수 | FP     | normal run 을 fault 로 판정한 수  |
| USL    | spec 의 상한              | TN     | normal run 을 normal 로 판정한 수 |
| LSL    | spec 의 하한              | P      | precision                         |
| UL     | CV 운전 범위의 상한       | R      | recall                            |
| LL     | CV 운전 범위의 하한       | L      | 예측 구간의 하한                  |
| Tol    | 허용 공차                 | U      | 예측 구간의 상한                  |
| μ      | 출력의 평균               | t_x    | 사건 x 가 일어난 시각             |
| σ      | 출력의 표준편차           | UDT    | 계획 밖 down time                 |
| SSres  | 잔차 제곱합               | RÛL    | RUL 의 예측값                     |
| SStot  | 전체 제곱합               |        |                                   |

아래첨자 after 와 before 는 각각 개선 뒤와 앞의 값, i 는 i 번째 장비 또는 chamber, ref 는 기준 장비를 뜻한다.

## 4. Taxonomy and its Hierarchy

장비 AX 는 VM, APC, FDC 세 영역으로 나뉘고, 각 영역의 기술은 9 단계를 차례로 올라가며 넓어진다.

AX 의 세 영역은 [Fig 1](#fig-1) 이다.

```text
Semiconductor equipment AX
 |
 +-- VM  (Measure)  : predict metrology from equipment data
 +-- APC (Control)  : adjust the recipe to keep the output on target
 +-- FDC (Monitor)  : detect, classify and predict equipment faults
```

<a id="fig-1"></a>
Fig 1. Three domains of semiconductor equipment AX

괄호 안은 영역마다 맡는 일이며, 9 단계 모두 이 세 영역으로 나누어 기술과 KPI 를 정한다.

9 단계의 차례와 단계마다의 exit criteria 는 [Fig 2](#fig-2) 이다.

```text
[1] Data Engineering                        exit: stratified sampling, data completeness
 |
[2] Single-Equipment Modeling               exit: R², RMSE, in-spec rate
 |
[3] Multi-Equipment Modeling                exit: new-tool data reduction rate, T2T·C2C variation
 |
[4] Model Reliability Engineering           exit: PI coverage, drift recovery time
 |
[5] Integrated Process Intelligence         exit: variability reduction, Cpk
 |
[6] Equipment AI Agent                      exit: auto-correction rate, HITL acceptance rate
 |
[7] Multi-Equipment AI Orchestration        exit: fleet OEE, HITL load per tool
 |
[8] Production Engineering and Deployment   exit: TRL 8, uptime·SLA
 |
[9] Autonomous Operation                    exit: minimized HITL rate, lights-out operation
```

<a id="fig-2"></a>
Fig 2. Nine stages of semiconductor equipment AX and their exit criteria

위에서 아래로 한 단계씩 올라가며, exit criteria 를 만족해야 다음 단계로 넘어간다.

### 4.1 Comparison

단계와 영역마다 개발할 기술은 Table 2 이다.

Table 2. Technologies by stage and domain

| Stage                                    | VM                                                                                                                | APC                                                                                          | FDC                                                                                              | Exit Criteria                                   |
| :---:                                    | :---:                                                                                                             | :---:                                                                                        | :---:                                                                                            | :---:                                           |
| 1. Data Engineering                      | Trace·Metrology context alignment, HITL operation log (recipe change·manual override), SEMI E133·EDA schema, RBAC | CV definition, DOE (CCD·RSM), sensitivity analysis, chamber fingerprint, HITL tuning history | Sensor acquisition, step segmentation, outlier screening, alarm disposition·PM log, SME labeling | Stratified sampling, data completeness          |
| 2. Single-Equipment Modeling             | Hybrid VM, spatial VM (wafer map)                                                                                 | Inverse model, probabilistic SOA, recipe recommendation                                      | MVA-AD (PCA·T²·Q), FC, PdM: HI                                                                   | R²·RMSE·in-spec rate                            |
| 3. Multi-Equipment Modeling              | TL (Global + Local adapter), DA, FL·PPML                                                                          | T2T·C2C matching, matching optimization                                                      | Cross-tool FC, few-shot learning, PdM: degradation TL                                            | New-tool data reduction rate, T2T·C2C variation |
| 4. Model Reliability Engineering         | Drift adaptation, CL, UQ                                                                                          | UQ-aware control, guardrail, matching drift monitoring                                       | XAI (SHAP), RCA, PdM: RUL with UQ                                                                | PI coverage, drift recovery time                |
| 5. Integrated Process Intelligence       | VM–FDC fusion, full-wafer quality inference                                                                       | VM-based R2R, MOO, variability reduction (WIW·W2W·T2T·P2P)                                   | Fault–quality correlation, PdM–yield linkage                                                     | Variability reduction, Cpk                      |
| 6. Equipment AI Agent                    | LLM tool-calling, RAG, explanation generation                                                                     | Prediction–inverse–correction loop, auto-matching, HITL approval                             | Automated diagnosis, PdM: maintenance decision automation                                        | Auto-correction rate, HITL acceptance rate      |
| 7. Multi-Equipment AI Orchestration      | Collaborative learning, cross-org secure analytics                                                                | Fleet TTTM, wafer dispatching optimization                                                   | Cross-tool early warning, PdM: PM scheduling optimization                                        | Fleet OEE, HITL load per tool                   |
| 8. Production Engineering and Deployment | Production VM, MLOps (CI/CD·model registry)                                                                       | Production R2R·matching (MES·EAP integration)                                                | Production FDC·PdM                                                                               | TRL 8, uptime·SLA                               |
| 9. Autonomous Operation                  | Self-calibrating VM, dynamic sampling, zero-trust data exchange                                                   | Closed-loop autonomous control, self-optimizing recipe, autonomous matching                  | Self-healing, PdM: autonomous maintenance                                                        | Minimized HITL rate, lights-out operation       |

같은 행의 세 영역은 같은 단계에서 함께 개발하며, Exit Criteria 열은 그 단계를 마쳤다고 판정하는 기준이다.

## 5. KPI Definitions

KPI 는 단계마다 VM, APC, FDC 영역으로 나누어 정하며, 모든 목표값은 제안값이다. 목표가 ↑ 이면 값을 높이고 ↓ 이면 값을 낮추는 것이 목표이며, 목표값은 정하지 않는다.

### 5.1 Stage 1. Data Engineering

Stage 1 의 KPI 는 model 학습에 쓸 data 가 갖추어졌는지를 본다.

Table 3. KPIs of stage 1

| KPI                    | Domain | Definition                                                                     | Formula                            | Target                           |
| :---:                  | :---:  | :---:                                                                          | :---:                              | :---:                            |
| Context Alignment Rate | VM     | context key 로 Trace·Summary·Metrology 가 오류 없이 결합되는 wafer 의 비율     | `Aligned Wafers / Total Wafers`    | ≥99%                             |
| Metrology Pair Count   | VM     | supervised VM 에 쓸 수 있는 완전한 (X, y) 쌍을 가진 wafer 의 수                | `Σ wafers with complete X–y pair`  | lifetime bin 마다 최소 개수 이상 |
| Missing Rate           | VM     | 필수 sensor·feature 필드에서 빠진 값의 비율                                    | `Missing Cells / Required Cells`   | ≤1%                              |
| DOE Space Coverage     | APC    | 다차원 CV 공간 가운데 실험점이 덮는 비율                                       | `Covered Cells / Total Grid Cells` | ≥90%                             |
| CV Range Coverage      | APC    | CV 마다 운전 범위 가운데 data 가 덮는 비율                                     | `(max − min) / (UL − LL)`          | ≥90%                             |
| HITL Log Capture Rate  | APC    | 사람의 개입 (recipe 변경, override, tuning) 가운데 context 와 함께 기록된 비율 | `Logged / Total Interventions`     | ≥95%                             |
| Sensor Coverage        | FDC    | 핵심 장비 parameter 가운데 계측·수집되는 비율                                  | `Collected / Critical Sensors`     | 100%                             |
| Sampling Rate          | FDC    | sensor 마다의 trace 수집 주파수                                                | `Samples / Second (Hz)`            | 공정 dynamics 이상 (예: 10 Hz)   |
| Labeled Fault Count    | FDC    | SME 가 class 를 확인한 fault event 의 수                                       | `Σ labeled fault events`           | fault class 마다 최소 개수 이상  |

### 5.2 Stage 2. Single-Equipment Modeling

Stage 2 의 KPI 는 장비 1대에서 만든 VM, APC, FDC model 의 정확도를 본다.

Table 4. KPIs of stage 2

| KPI                 | Domain | Definition                                    | Formula                       | Target          |
| :---:               | :---:  | :---:                                         | :---:                         | :---:           |
| R²                  | VM     | metrology 분산 가운데 VM 이 설명하는 비율     | `1 − SSres / SStot`           | ≥0.9            |
| RMSE / Spec Tol.    | VM     | spec 의 반 공차로 정규화한 예측 오차          | `RMSE / ((USL − LSL) / 2)`    | ≤30%            |
| In-Spec Rate        | VM     | 예측값이 실측값의 ± 공차 안에 드는 비율       | `#(\|ŷ − y\| ≤ Tol) / N`      | ≥95%            |
| Target Deviation    | APC    | 제어한 출력이 target 주위로 퍼진 정도         | `σ(y − Target)`               | baseline 보다 ↓ |
| Cpk                 | APC    | spec limit 에 대한 공정 능력                  | `min(USL − μ, μ − LSL) / 3σ`  | ≥1.33           |
| SOA Hit Probability | APC    | 추천 recipe 의 결과가 spec 안에 들 확률       | `P(LSL ≤ ŷ ≤ USL \| x)`       | ≥95%            |
| Recall              | FDC    | 실제 fault 가운데 검출한 비율                 | `TP / (TP + FN)`              | ≥95%            |
| FAR                 | FDC    | normal run 가운데 잘못 경보한 비율            | `FP / (FP + TN)`              | ≤1%             |
| F1                  | FDC    | precision 과 recall 의 조화평균               | `2PR / (P + R)`               | ≥0.9            |
| FC Accuracy         | FDC    | 분류한 fault 가운데 class 를 맞게 분류한 비율 | `Correct / Classified Faults` | ≥90%            |

### 5.3 Stage 3. Multi-Equipment Modeling

Stage 3 의 KPI 는 model 을 다른 장비와 chamber 로 옮겼을 때의 정확도와 절감을 본다.

Table 5. KPIs of stage 3

| KPI                      | Domain | Definition                                                   | Formula                          | Target           |
| :---:                    | :---:  | :---:                                                        | :---:                            | :---:            |
| New-Tool Wafer Reduction | VM     | TL 로 새 장비의 VM 을 qualify 할 때 줄어드는 wafer 수의 비율 | `1 − N_TL / N_scratch`           | ≥50%             |
| Transfer R² Gap          | VM     | source 장비에 대한 target 장비의 R² 손실                     | `R²_source − R²_target`          | ≤0.05            |
| T2T·C2C Offset·σ         | APC    | 장비·chamber 사이 출력의 평균 offset 과 산포                 | `\|μ_i − μ_ref\|, σ(μ_i)`        | matching spec 안 |
| Matching Time Reduction  | APC    | 장비를 match 시키는 데 드는 시간의 감소율                    | `1 − T_AI / T_manual`            | ≥50%             |
| Cross-Tool Recall        | FDC    | 학습에 쓰지 않은 장비에서의 검출 recall                      | `TP / (TP + FN) on unseen tools` | ≥90%             |
| k-shot FC Accuracy       | FDC    | label 이 k 개인 새 fault 의 분류 정확도                      | `Accuracy @ k (e.g., k = 5)`     | ≥80%             |

### 5.4 Stage 4. Model Reliability Engineering

Stage 4 의 KPI 는 예측의 불확실성, drift 대응, 원인 분석의 신뢰도를 본다.

Table 6. KPIs of stage 4

| KPI                       | Domain | Definition                                                       | Formula                      | Target                  |
| :---:                     | :---:  | :---:                                                            | :---:                        | :---:                   |
| PI Coverage               | VM     | 실측값이 예측 구간 안에 드는 비율                                | `#(y ∈ [L, U]) / N`          | 95% PI 에서 ≥95%        |
| PI Width                  | VM     | 공차에 대한 평균 예측 구간 폭                                    | `mean(U − L) / Tol`          | 목표 coverage 에서 최소 |
| Drift Detection Delay     | VM     | drift 시작부터 검출까지의 wafer 수 또는 시간                     | `t_detect − t_onset`         | ↓                       |
| Recovery Wafer Count      | VM     | drift 뒤 정확도를 되찾는 데 필요한 보정 wafer 의 수              | `N wafers to R² ≥ threshold` | ↓                       |
| Guardrail Block Precision | APC    | guardrail 이 막은 action 가운데 실제로 unsafe 했던 비율          | `True Blocks / Total Blocks` | ≥90%                    |
| UQ Fallback Rate          | APC    | uncertainty 가 커서 metrology 나 HITL 로 넘긴 run 의 비율        | `Fallback Runs / Total Runs` | ≤5%                     |
| RCA Top-k Accuracy        | FDC    | 실제 원인이 상위 k 개 후보 안에 든 fault 의 비율                 | `hits@k / N`                 | k = 3 에서 ≥90%         |
| RUL MAPE                  | FDC    | RUL 예측의 상대 오차 평균                                        | `mean(\|RÛL − RUL\| / RUL)`  | ≤15%                    |
| Prognostic Horizon        | FDC    | RUL 예측이 오차 범위 안에 머물기 시작한 시각부터 EOL 까지의 시간 | `t_EOL − t_first in-bound`   | ↑                       |

### 5.5 Stage 5. Integrated Process Intelligence

Stage 5 의 KPI 는 VM, APC, FDC 를 묶어 운영했을 때 계측, 변동, down time 이 얼마나 줄었는지를 본다.

Table 7. KPIs of stage 5

| KPI                          | Domain | Definition                                    | Formula                         | Target          |
| :---:                        | :---:  | :---:                                         | :---:                           | :---:           |
| Metrology Sampling Reduction | VM     | VM 으로 줄인 실계측의 비율                    | `1 − Sampled / Total Wafers`    | ≥50%            |
| WIW·W2W σ Reduction          | APC    | wafer 안과 wafer 사이 변동의 감소율           | `1 − σ_after / σ_before`        | ≥30%            |
| Cpk Gain                     | APC    | 통합 제어 뒤 Cpk 의 증가량                    | `Cpk_after − Cpk_before`        | 0 초과          |
| Fault–Yield Correlation      | FDC    | FDC event 와 yield·품질 손실 사이 상관의 세기 | `corr(Fault Score, Yield Loss)` | 통계적으로 유의 |
| Unplanned Downtime Reduction | FDC    | 계획 밖 장비 down time 의 감소율              | `1 − UDT_after / UDT_before`    | ≥20%            |

### 5.6 Stage 6. Equipment AI Agent

Stage 6 의 KPI 는 장비 AI agent 가 사람 없이 내린 결정의 비율과 그 결정이 받아들여진 비율을 본다.

Table 8. KPIs of stage 6

| KPI                         | Domain | Definition                                            | Formula                      | Target |
| :---:                       | :---:  | :---:                                                 | :---:                        | :---:  |
| Auto-decision Rate          | VM     | HITL 없이 내린 VM 결정 (accept, sample, hold) 의 비율 | `Auto Decisions / Total`     | ↑      |
| Explanation Acceptance Rate | VM     | 엔지니어가 받아들인 agent 설명의 비율                 | `Accepted / Reviewed`        | ≥90%   |
| Auto-correction Rate        | APC    | agent 가 실행한 R2R 보정의 비율                       | `Auto / Total Corrections`   | ↑      |
| HITL Acceptance Rate        | APC    | 수정 없이 승인된 agent 제안의 비율                    | `Approved / Proposed`        | ≥90%   |
| Rework Rate                 | APC    | agent 제어 뒤 rework 한 wafer 의 비율                 | `Reworked / Processed`       | ↓      |
| MTTD                        | FDC    | fault 시작부터 검출까지의 평균 시간                   | `mean(t_detect − t_onset)`   | ↓      |
| MTTR                        | FDC    | 검출부터 복구까지의 평균 시간                         | `mean(t_recover − t_detect)` | ↓      |
| Diagnosis Accuracy          | FDC    | agent 진단 가운데 SME 가 확인한 비율                  | `Confirmed / Diagnosed`      | ≥90%   |

### 5.7 Stage 7. Multi-Equipment AI Orchestration

Stage 7 의 KPI 는 같은 공정을 맡는 장비 전체에서 model 공유, 장비 사이 산포, 정비와 dispatching 의 효과를 본다.

Table 9. KPIs of stage 7

| KPI                      | Domain | Definition                                                | Formula                                | Target |
| :---:                    | :---:  | :---:                                                     | :---:                                  | :---:  |
| Fleet VM Coverage        | VM     | 장비 전체 가운데 qualify 된 VM 을 운영하는 비율           | `Tools with VM / Total Tools`          | ≥90%   |
| Shared-Model Reuse Rate  | VM     | 배포한 장비 model 가운데 global model 에서 파생한 비율    | `Reused / Deployed Models`             | ↑      |
| Fleet TTTM σ             | APC    | 장비 전체에서 장비별 출력 평균의 산포                     | `σ(μ_tool)`                            | ↓      |
| Dispatch Cycle Time      | APC    | orchestration 아래 lot dispatch 부터 처리 시작까지의 시간 | `mean(t_start − t_dispatch)`           | ↓      |
| Early-Warning Lead Time  | FDC    | cross-tool 경고부터 fault 발생까지의 시간                 | `t_fault − t_warning`                  | ↑      |
| PM Interval Optimization | FDC    | 고장을 늘리지 않고 늘린 PM 간격의 비율                    | `Interval_after / Interval_before − 1` | ↑      |
| Fleet OEE                | FDC    | 장비 전체의 OEE                                           | `Availability × Performance × Quality` | ↑      |

### 5.8 Stage 8. Production Engineering and Deployment

Stage 8 의 KPI 는 양산 환경에서 model 과 제어 loop 가 지연 없이 계속 돌아가는지를 본다.

Table 10. KPIs of stage 8

| KPI                  | Domain | Definition                                             | Formula                       | Target            |
| :---:                | :---:  | :---:                                                  | :---:                         | :---:             |
| Inference Latency    | VM     | data 입력부터 VM 출력까지 걸린 시간의 95 번째 백분위수 | `p95(t_output − t_input)`     | cycle budget 미만 |
| Model Uptime         | VM     | serving model 의 가용률                                | `Up Time / Total Time`        | ≥99.9%            |
| Rollback Rate        | VM     | 되돌린 model 배포의 비율                               | `Rollbacks / Deployments`     | ≤5%               |
| Control Loop Latency | APC    | 계측 또는 VM 부터 recipe update 까지의 시간            | `t_update − t_measure`        | 다음 run 전       |
| SLA Compliance       | APC    | service level 을 지킨 기간의 비율                      | `Met Periods / Total Periods` | ≥99%              |
| False Stop Rate      | FDC    | FDC 가 장비를 멈춘 경우 가운데 실제 fault 가 없던 비율 | `False Stops / Total Stops`   | ≤5%               |
| Uptime               | FDC    | 계획한 시간 가운데 장비가 생산한 시간의 비율           | `Productive / Scheduled Time` | ↑                 |

### 5.9 Stage 9. Autonomous Operation

Stage 9 의 KPI 는 사람의 개입 없이 VM 보정, 제어, 정비가 이루어지는 정도를 본다.

Table 11. KPIs of stage 9

| KPI                           | Domain | Definition                                         | Formula                           | Target |
| :---:                         | :---:  | :---:                                              | :---:                             | :---:  |
| HITL Rate                     | VM     | 사람의 개입이 필요한 run 의 비율                   | `HITL Runs / Total Runs`          | → 0    |
| Self-calibration Success Rate | VM     | HITL 없이 spec 을 만족한 VM 재보정의 비율          | `Successful / Attempted`          | ≥95%   |
| Closed-loop Autonomy Ratio    | APC    | 제어 결정 가운데 완전히 자율로 실행한 비율         | `Autonomous / Total Decisions`    | ↑      |
| Lights-out Hours              | APC    | 사람의 개입 없이 이어진 운전 시간                  | `Σ hours with HITL = 0`           | ↑      |
| Self-healing Success Rate     | FDC    | 검출한 fault 가운데 자율로 해결한 비율             | `Auto-resolved / Detected Faults` | ≥80%   |
| Autonomous PM Ratio           | FDC    | 전체 PM 가운데 AI 가 trigger 하고 일정을 잡은 비율 | `AI-scheduled / Total PMs`        | ↑      |

---

## Appendix A. Terminology

- **APC**: 계측값이나 예측값으로 recipe 를 조정해 출력을 target 에 맞추는 공정 제어 (advanced process control).
- **AX**: 업무와 운영에 AI 를 적용해 바꾸는 일 (AI transformation).
- **C2C**: 같은 장비의 chamber 사이 (chamber-to-chamber).
- **CCD**: Axial 점과 중심점으로 구성하는 실험 설계 (central composite design).
- **CI/CD**: Code 와 model 의 통합과 배포를 자동화하는 방식 (continuous integration / continuous deployment).
- **CL**: 새 data 가 들어올 때마다 model 을 이어서 학습하는 방법 (continual learning).
- **Cpk**: Spec limit 에 대한 공정 능력 지수 (process capability index).
- **CV**: Recipe 에서 조정하는 공정 변수 (control variable).
- **DA**: Source 장비에서 학습한 model 을 target 장비의 data 분포에 맞추는 방법 (domain adaptation).
- **DOE**: 실험 계획 (design of experiments).
- **EAP**: 장비와 host 시스템을 잇는 장비 자동화 프로그램 (equipment automation program).
- **EDA**: 장비 data 를 수집하는 SEMI 표준 interface (equipment data acquisition, Interface A).
- **EOL**: 부품이나 소모품의 수명 끝 (end of life).
- **FAR**: Normal run 을 fault 로 잘못 경보한 비율 (false alarm rate).
- **FC**: 검출한 fault 의 class 를 정하는 일 (fault classification).
- **FDC**: 장비 sensor data 로 fault 를 검출하고 분류하는 일 (fault detection and classification).
- **FL**: Data 를 한곳에 모으지 않고 여러 곳에서 나누어 학습하는 방법 (federated learning).
- **Fleet**: 같은 공정을 맡는 장비 전체.
- **HI**: 장비 상태를 하나의 값으로 나타낸 지표 (health indicator).
- **HITL**: 자동화된 흐름 안에서 사람이 승인이나 판단을 맡는 운영 방식 (human-in-the-loop).
- **LLM**: 대규모 언어 model (large language model).
- **MAPE**: 상대 오차 절댓값의 평균 (mean absolute percentage error).
- **MES**: 공장의 생산 실행 시스템 (manufacturing execution system).
- **MLOps**: Model 의 학습, 검증, 배포, 감시를 자동화하는 운영 체계 (machine learning operations).
- **MOO**: 여러 목표를 함께 최적화하는 방법 (multi-objective optimization).
- **MTTD**: Fault 시작부터 검출까지의 평균 시간 (mean time to detect).
- **MTTR**: Fault 검출부터 복구까지의 평균 시간 (mean time to repair).
- **MVA-AD**: 다변량 분석으로 이상을 검출하는 방법 (multivariate analysis anomaly detection).
- **OEE**: 가용률, 성능률, 양품률을 곱한 종합 설비 효율 (overall equipment effectiveness).
- **P2P**: 제품 사이 (product-to-product).
- **PCA**: 상관된 변수를 소수의 직교 성분으로 줄이는 주성분 분석 (principal component analysis).
- **PdM**: 장비 상태 data 로 고장 시점을 예측해 그 전에 정비하는 예지 정비 (predictive maintenance).
- **PI**: 새 실측값이 정해진 확률로 들어갈 범위로 예측한 구간 (prediction interval).
- **PM**: 예방 정비 (preventive maintenance).
- **PPML**: Data 의 privacy 를 지키면서 학습하는 방법 (privacy-preserving machine learning).
- **R2R**: 계측값이나 예측값으로 다음 run 의 recipe 를 조정하는 제어 (run-to-run).
- **RAG**: 문서를 검색해 LLM 의 입력에 덧붙여 답을 만드는 방법 (retrieval-augmented generation).
- **RBAC**: 역할에 따라 접근 권한을 주는 방식 (role-based access control).
- **RCA**: 이상이나 편차를 일으킨 원인을 찾는 분석 (root cause analysis).
- **RMSE**: 예측 오차 제곱 평균의 제곱근 (root mean squared error).
- **RSM**: 실험 결과로 반응 표면 model 을 세워 최적 조건을 찾는 방법 (response surface methodology).
- **RUL**: 부품이나 소모품이 교체 기준에 이를 때까지 남은 사용 기간 (remaining useful life).
- **SEMI E133**: 공정 제어 시스템에 대한 SEMI 규격 (specification for process control systems).
- **SHAP**: 예측값을 feature 별 기여도로 나누어 설명하는 방법 (SHapley additive exPlanations).
- **SLA**: 서비스 제공자와 사용자가 합의한 서비스 수준 (service level agreement).
- **SME**: 해당 공정과 장비의 전문가 (subject matter expert).
- **SOA**: 추천을 허용하는 공정 조건의 운전 영역 (safe operating area).
- **T2T**: 장비 사이 (tool-to-tool).
- **TL**: 다른 장비에서 학습한 model 을 새 장비에 옮겨 쓰는 방법 (transfer learning).
- **TRL**: 기술 성숙도 수준 (technology readiness level).
- **TTTM**: 같은 recipe 에서 장비 사이의 결과 차이를 줄이는 matching (tool-to-tool matching).
- **T²·Q**: 다변량 data 가 PCA model 의 중심에서 벗어난 정도 (Hotelling's T²) 와 model 밖으로 벗어난 정도 (Q 또는 SPE 통계량).
- **UQ**: 예측의 불확실성을 정량화하는 방법 (uncertainty quantification).
- **VM**: 계측 전에 장비 data 로 계측값을 예측하는 방법 (virtual metrology).
- **W2W**: Wafer 사이 (wafer-to-wafer).
- **WIW**: 한 wafer 안 (within-wafer).
- **XAI**: Model 의 예측 근거를 사람이 이해할 수 있게 설명하는 방법 (explainable AI).
