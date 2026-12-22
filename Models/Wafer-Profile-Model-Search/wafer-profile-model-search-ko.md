# Wafer Profile Model Search
Version 41 | Created: 2026-12-06 | Updated: 2026-12-22 11:22 CST<br>
총 514 줄 | 읽기 약 30 분 | 이해 약 1 시간 (이공계 학부 4학년 기준)

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Notation](#3-notation)
- [4. Problem Statement](#4-problem-statement)
- [5. Taxonomy and its Hierarchy](#5-taxonomy-and-its-hierarchy)
    - [5.1 Comparison](#51-comparison)
    - [5.2 Distribution Shift (P3)](#52-distribution-shift-p3)
    - [5.3 Output Representation and Dependency Boundary (P4, P5)](#53-output-representation-and-dependency-boundary-p4-p5)
    - [5.4 Output Constraint](#54-output-constraint)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
- [Appendix B. Zero-sum Projection](#appendix-b-zero-sum-projection)

## 1. Purpose

**Problem Statement**:<br>
시계열 데이터로 wafer profile 을 예측하는 model 의 R² score 가 목표에 못 미치는 원인마다 시험할 model 후보가 근거와 출처와 함께 정리되어 있지 않다.

**Goal**:

- 원인 가설을 Data와 Model 측면의 Problem Statement 로 나눈다.
- Problem 마다 해결 방법 (Solution), model 후보 (Model / Implementation Candidates) 를 고를 수 있게 한다. [[1](#ref-1)]

**Non-Goal**:

- 후보의 실험, 검증, 선정 (EVD) 은 다루지 않는다. [[1](#ref-1)]
- R² score 의 현재값과 목표값은 다루지 않는다.
- 새 센서나 공정 데이터를 더해야 풀리는 P1 (Input Information Insufficiency) 의 Solution 은 다루지 않는다.

## 2. Summary

- 이 문서는 wafer profile model 의 R² score 가 목표에 못 미치는 원인 가설을 Data와 Model 측면의 Problem Statement 로 나누고, Problem 마다 해결 방법과 model 후보를 근거 수준 (evidence level) 과 출처와 함께 정리한 PSM 표를 제공한다.
- P1, P2, P3 는 데이터 측면의 가설이고, P4 와 P5 는 model 측면의 가설이다.
- P1 (Input Information Insufficiency) 은 새 센서나 공정 데이터를 더해야 풀리므로 Solution 을 두지 않는다.
- P2 (Insufficient Input Information Utilization) 에는 입력에 남은 정보를 쓰는 Solution 5 개, P3 (Distribution Shift) 에는 covariate shift, concept drift, extrapolation 에 나누어 대응하는 Solution 7 개를 둔다.
- P4 (Inefficient Output Representation) 에는 M 개 위치를 적은 수의 공통 표현으로 묶는 Solution 6 개, P5 (Insufficient Output Dependency Modeling) 에는 y 사이 관계 (이웃 차이, profile 모양, 합 = 0) 를 학습하는 Solution 5 개를 둔다.
- 예측 M 개의 합을 0 으로 맞추는 zero-sum projection 은 모든 model 에 공통으로 적용하는 output constraint 로 따로 둔다.
- Solution 하나에는 model 후보를 하나 이상 둔다.

## 3. Notation

문서에서 쓰는 기호는 아래 Table 1 이다.

Table 1. Notation

| Symbol            | Meaning                                                                  |
| :---------------: | :----------------------------------------------------------------------: |
| x ∈ R^p           | wafer 하나의 입력 feature vector                                         |
| p                 | 입력 feature 의 수                                                       |
| y ∈ R^M           | wafer 하나의 위치별 편차 (위치 계측값 − wafer 평균) M 개                   |
| y<sub>j</sub>     | j 번째 위치의 편차                                                       |
| M                 | wafer 한 장에서 측정하는 위치의 수                                       |
| Mp                | M 개 위치를 독립 회귀로 풀 때 따로 추정하는 계수의 수                    |
| K                 | profile 을 압축한 score 의 수 (K &lt; M)                                 |
| Kp                | 기저를 고정했을 때 score K 개를 예측하는 회귀 계수의 수 (기저는 세지 않음) |
| B ∈ R^{p×M}       | x 로 y 를 예측하는 선형 회귀의 계수 행렬                                 |
| L<sub>diff</sub>  | 이웃 위치의 예측 차이와 실측 차이가 같도록 더하는 손실 항                |
| L<sub>shape</sub> | 예측 profile 과 실측 profile 의 상관을 넣은 손실 항                      |

## 4. Problem Statement

R² score 가 목표에 못 미치는 원인의 가설 (root cause hypothesis) 은 데이터 측면 셋 (P1, P2, P3) 과 model 측면 둘 (P4, P5) 이다. 다섯 가설은 EVD 에서 검증할 후보 원인이다. 다섯 Problem Statement 는 아래 Table 2 이다.

Table 2. Problem statement

| #   | Name                         | Problem Statement |
| :-: | :--------------------------: | :---------------: |
| P1  | Input Information Insufficiency | 입력 x 자체에 y 를 설명할 정보가 없어, 어떤 feature 와 model 로도 위치별 R² score &lt;현재값&gt; 이 목표 &lt;목표값&gt; 에 못 미친다 (데이터 측면) |
| P2  | Insufficient Input Information Utilization | 입력 x 에 정보가 있지만 상관 기준 feature 선택, 선형 model, 요약 통계 feature 로는 그 정보를 다 쓰지 못해, x 로 설명되는 신호가 작은 위치 (가장자리 위치 등) 의 위치별 R² score &lt;현재값&gt; 이 목표 &lt;목표값&gt; 에 못 미친다 (데이터 측면) |
| P3  | Distribution Shift | 학습 기간 이후 입력 분포 P(x) 가 바뀌거나 (covariate shift), x-y 관계 P(y \| x) 가 바뀌거나 (concept drift), 입력이 학습 데이터가 덮지 않은 범위로 나가 (extrapolation), 학습 기간 이후 wafer 의 R² score &lt;현재값&gt; 이 목표 &lt;목표값&gt; 에 못 미친다 (데이터 측면) |
| P4  | Inefficient Output Representation | M 개 위치를 정보를 나누지 않는 독립 회귀로 풀어 계수 Mp 개를 따로 추정해, 위치별 R² score &lt;현재값&gt; 이 목표 &lt;목표값&gt; 에 못 미친다 (model 측면) |
| P5  | Insufficient Output Dependency Modeling | 학습 손실을 y 마다 독립으로 계산해 y 사이 관계 (이웃 차이, profile 모양, 합 = 0) 를 보지 않아, profile 단위 R² score &lt;현재값&gt; 이 목표 &lt;목표값&gt; 에 못 미친다 (model 측면) |

&lt;현재값&gt; 과 &lt;목표값&gt; 은 과제에서 측정한 값으로 바꾸어 채운다.

- P1 은 입력 데이터 자체에 필요한 정보가 없는 문제 (information insufficiency) 이다. 새 센서나 공정 데이터를 더해야 풀리며, 이 문서에서 다루지 않는다.
- P2 는 기존 입력 데이터만 쓰는 조건에서, 입력에 있는 정보를 feature engineering 이나 model 이 다 쓰지 못하는 문제 (information underutilization) 이다.

## 5. Taxonomy and its Hierarchy

해결책 후보 23 개는 원인의 측면, 공간 집계 수준, 평가 기간의 세 축으로 나뉘고, Problem, Solution, Model 의 세 층으로 내려간다. 세 축은 아래 [Fig 1](#fig-1) 이다.

```text
AXIS                     VALUES

Cause side           >   Data (P1, P2, P3)          | Model (P4, P5)
Spatial aggregation  >   Per-location (P1, P2, P4)  | Profile-level (P5)
Evaluation period    >   In-period (P1, P2, P4, P5) | Post-training period (P3)
```

<a id="fig-1"></a>
Fig 1. Three axes of the problem statements

- Cause side 는 Table 2 의 각 Problem Statement 끝 괄호에 적은 측면이다.
- Spatial aggregation 은 R² score 를 계산하는 단위이다. Per-location 은 위치마다 구한 R² score, Profile-level 은 wafer 한 장의 profile 전체로 구한 R² score 이다.
- Per-location 의 R² score 는 위치마다 따로 구하므로, 이 값이 목표에 못 미치면 원인은 위치별 예측에 쓰는 입력 정보 (P1, P2) 나 출력 표현 (P4) 에 있다. Profile-level 의 R² score 는 wafer 한 장의 profile 전체로 구하므로 위치별 예측이 맞아도 이웃 차이나 profile 모양이 틀리면 떨어지며, 원인은 y 사이 관계를 보지 않는 학습 (P5) 에 있다.
- Evaluation period 는 R² score 를 계산하는 wafer 의 기간이다. In-period 는 학습 기간과 같은 기간의 test wafer, Post-training period 는 학습 기간 이후의 wafer 이다.
- In-period 의 test wafer 는 학습 기간과 같은 기간이어서 P(x) 와 P(y | x) 가 바뀌지 않았다. 이 test wafer 에서 R² score 가 목표에 못 미치면, 원인은 기간 변화가 아니라 입력 데이터 (P1, P2) 나 model 구조 (P4, P5) 에 있다.
- Post-training period 의 wafer 는 학습 기간 이후의 wafer 여서 P(x) 나 P(y | x) 가 바뀌었을 수 있다. In-period 에서는 R² score 가 목표에 이르지만 Post-training period 에서만 못 미치면, 원인은 학습 기간 이후의 분포 변화 (P3) 에 있다.
- 세 축은 서로 배타적이지 않아, 한 Problem 이 축마다 값 하나를 갖는다. P3 는 공간 집계 수준과 무관해 Spatial aggregation 축에 두지 않는다.

Problem 하나에 Solution 을 여럿 두고, Solution 하나에도 model 후보를 여럿 둔다 (one-to-many relationship). 세 층은 아래 [Fig 2](#fig-2) 이다.

```text
PROBLEM   SOLUTION                             MODEL / IMPLEMENTATION CANDIDATES

P2    >   1 Unsupervised representation    >   PCA + Ridge | Autoencoder + Ridge
          2 Supervised representation      >   Supervised PCA + Ridge | Supervised autoencoder
          3 Feature interaction            >   XGBoost | CatBoost | MLP
          4 Temporal feature extraction    >   Distributed-lag Ridge | TCN | LSTM
          5 Sensor graph learning          >   GCN | GAT

P3    >   (Covariate shift)
          1 Importance weighting           >   Density-ratio weighted Ridge
          (Concept drift)
          2 Recency weighting              >   Time-decay weighted Ridge
          3 State-dependent learning       >   Multi-state VM | Mixture of experts
          4 Dynamic modeling               >   State-space model | Dynamic regression
          5 Invariant learning             >   IRM-regularized regression
          (Extrapolation)
          6 Stationarity transformation    >   Detrended Ridge | Differenced Ridge
          7 Structural extrapolation       >   Physics-informed regression

P4    >   1 Statistical basis              >   PCA + Ridge
          2 Spatial basis                  >   Zernike + Ridge | RBF + Ridge
          3 Low-rank regression            >   RRR
          4 Latent variable regression     >   PLS2
          5 Nonlinear output compression   >   Output autoencoder + regressor
          6 Parameter sharing              >   Multi-task NN

P5    >   1 Spatial kernel                 >   Multi-output GP | Spatial GP
          2 Spatial graph learning         >   GCN | GAT
          3 Output dependency              >   Regressor chain
          4 Local shape learning           >   Difference loss
          5 Global shape learning          >   Correlation loss + MSE
```

<a id="fig-2"></a>
Fig 2. Problem, solution and model candidate hierarchy

- Problem 에서 Solution 으로 내려가면 원인 가설 하나에 해결 방법이 여럿으로 늘어난다.
- Solution 에서 Model / Implementation Candidates 로 내려가면 해결 방법 하나를 구현하는 model 이 하나 이상으로 늘어난다.
- P5-4 와 P5-5 의 후보는 손실 항이며, gradient 로 학습하는 multi-output model 에 더해 쓴다.

### 5.1 Comparison

Problem 마다 해결책 후보를 견주면 아래 Table 3 이다.

<a id="table-3"></a>
Table 3. Wafer profile model PSM table

<table>
<tr><th align="center">Problem</th><th align="center">#</th><th align="center">Solution</th><th align="center">Model / Implementation Candidates</th><th align="center">Mechanism</th><th align="center">Evidence</th><th align="center">Source</th></tr>
<tr><td align="center" rowspan="5">P2</td><td align="center">1</td><td align="center">Unsupervised Representation</td><td align="center">PCA + Ridge,<br>Autoencoder + Ridge</td><td align="center">상관 기준으로 고른 feature 만 쓰면, 하나씩은 상관이 약하지만 <b>함께</b> 편차를 설명하는 정보가 버려진다. 입력 feature <b>전체</b>를 압축한 score 나 <b>잠재 벡터</b>를 입력으로 쓰면 버려지던 정보가 신호로 설명된다. <b>y 없이</b> 학습 데이터의 x 만으로 압축하므로, 분산은 크지만 y 와 무관한 방향이 남을 수 있다.</td><td align="center">E4</td><td align="center">

[[2](#ref-2)]

</td></tr>
<tr><td align="center">2</td><td align="center">Supervised Representation</td><td align="center">Supervised PCA + Ridge,<br>Supervised Autoencoder</td><td align="center">압축할 때 <b>y 와의 관계</b>를 함께 써서, 분산은 크지만 y 와 무관한 방향 대신 y 를 설명하는 방향을 남긴다. Supervised PCA 는 y 와 상관이 큰 feature 로만 주성분을 뽑고, supervised autoencoder 는 복원 손실과 예측 손실을 함께 줄인다.</td><td align="center">E4</td><td align="center">

[[3](#ref-3)]

</td></tr>
<tr><td align="center">3</td><td align="center">Feature Interaction</td><td align="center">XGBoost,<br>CatBoost,<br>MLP</td><td align="center">편차가 feature 의 <b>곱</b>이나 <b>문턱</b>에 따라 비선형으로 달라지면, 선형 Ridge 에서는 그 성분이 잡음으로 남는다. Tree boosting 과 MLP 는 feature 사이 <b>상호작용</b>을 데이터에서 학습한다. Tree 는 학습 범위 밖으로 <b>외삽</b>하지 못해, P3 의 입력 이동이 있으면 함께 검토한다.</td><td align="center">E4</td><td align="center">

[[4](#ref-4)] [[5](#ref-5)]

</td></tr>
<tr><td align="center">4</td><td align="center">Temporal Feature Extraction</td><td align="center">Distributed-lag Ridge,<br>TCN,<br>LSTM</td><td align="center">편차가 현재 wafer 의 x 뿐 아니라 직전 여러 wafer 의 x <b>누적 이력</b>이나 센서 trace 의 <b>시간 모양</b>에도 달라지면, 요약 통계 feature 에서는 그 성분이 잡음으로 남는다. Distributed-lag Ridge 는 x 의 <b>lag</b> 를 선형으로 넣고, TCN 과 LSTM 은 시계열에서 feature 를 학습한다. 과거 <b>x</b> 만 쓰며 과거 실측 y 는 쓰지 않는다.</td><td align="center">E4</td><td align="center">

[[6](#ref-6)] [[7](#ref-7)] [[8](#ref-8)]

</td></tr>
<tr><td align="center">5</td><td align="center">Sensor Graph Learning</td><td align="center">GCN,<br>GAT</td><td align="center">센서 하나씩은 상관이 약해도 센서 사이 <b>의존관계</b>에 편차 정보가 있으면, 센서를 독립 feature 로 넣을 때 그 정보는 잡음으로 남는다. 센서나 step–parameter 쌍을 노드로 둔 <b>graph</b> 로 입력하면 이 성분이 신호로 설명된다. 반도체 공정의 계측값 예측 (VM) 으로 평가되었고, 위치별 profile 성능은 확인되지 않았다.</td><td align="center">E3</td><td align="center">

[[9](#ref-9)] [[10](#ref-10)] [[11](#ref-11)]

</td></tr>
<tr><td align="center" rowspan="7">P3</td><td align="center">1</td><td align="center">Importance Weighting</td><td align="center">Density-ratio Weighted Ridge</td><td align="center">Covariate shift 에 대응한다. 학습 기간 <b>마지막 구간</b>의 입력 분포와 닮은 학습 샘플에 큰 가중을 주어, 입력 분포 P(x) 차이로 생기는 오차를 줄인다. 가중치를 <b>밀도비</b>로 두면 가중 손실의 최소화가 기준 분포 기준 오차의 최소화와 같다. 기준 입력이 학습 입력 범위 안에 있어야 밀도비가 정해지며, test 입력은 쓰지 않는다.</td><td align="center">E4</td><td align="center">

[[12](#ref-12)]

</td></tr>
<tr><td align="center">2</td><td align="center">Recency Weighting</td><td align="center">Time-decay Weighted Ridge</td><td align="center">Concept drift 에 대응한다. <b>최근 wafer</b> 에 큰 가중을 주어 학습이 끝나는 시점의 x-y 관계 P(y | x) 에 맞춘다. 가중치를 시간에 따라 지수적으로 줄여, <b>감쇠율</b> 하나로 과거 반영 정도를 정한다.</td><td align="center">E4</td><td align="center">

[[13](#ref-13)]

</td></tr>
<tr><td align="center">3</td><td align="center">State-dependent Learning</td><td align="center">Multi-state VM,<br>Mixture of Experts</td><td align="center">Concept drift 에 대응한다. PM 이나 열화로 장비 상태가 바뀌면 하나의 분포로 학습한 x-y 관계가 맞지 않는다. Multi-state VM 은 학습 데이터를 여러 <b>operating state</b> 로 나누어 상태마다 관계를 학습하고, mixture of experts 는 gate 가 입력에 따라 상태별 <b>expert</b> model 을 섞는다. 장비 상태 변화를 <b>분포 이동</b>이 아닌 <b>상태 전환</b>으로 다룬다.</td><td align="center">E3</td><td align="center">

[[14](#ref-14)] [[15](#ref-15)]

</td></tr>
<tr><td align="center">4</td><td align="center">Dynamic Modeling</td><td align="center">State-space Model,<br>Dynamic Regression</td><td align="center">Concept drift 에 대응한다. x-y 관계의 계수를 시간에 따라 변하는 <b>상태</b>로 두고, 실측 y 가 들어올 때마다 Kalman filter 로 계수를 갱신한다. 계수가 천천히 이동하는 변화를 따라가며, 갱신에 실측 y 가 필요하다.</td><td align="center">E4</td><td align="center">

[[16](#ref-16)]

</td></tr>
<tr><td align="center">5</td><td align="center">Invariant Learning</td><td align="center">IRM-regularized Regression</td><td align="center">Concept drift 에 대응한다. 학습 데이터를 여러 <b>기간</b>으로 나누고 기간마다의 최적 계수가 같아지도록 <b>벌점</b>을 손실에 더해, 특정 기간에만 맞는 <b>우연 관계</b>를 덜 쓴다. 기간마다 바뀌는 관계는 덜 쓰고 유지되는 x-y 관계만 남겨, 관계가 바뀌어도 예측이 덜 흔들린다.</td><td align="center">E4</td><td align="center">

[[17](#ref-17)]

</td></tr>
<tr><td align="center">6</td><td align="center">Stationarity Transformation</td><td align="center">Detrended Ridge,<br>Differenced Ridge</td><td align="center">Extrapolation 에 대응한다. 입력의 시간 <b>추세</b>를 빼거나 <b>차분</b>하면, 추세를 따라 학습 범위 밖으로 나가던 입력이 학습 때와 같은 범위로 돌아온다. 추세는 <b>학습 데이터</b>로만 추정한다. 여러 feature 의 공통 추세를 빼므로 <b>공선성</b>도 줄어든다.</td><td align="center">E4</td><td align="center">

[[18](#ref-18)]

</td></tr>
<tr><td align="center">7</td><td align="center">Structural Extrapolation</td><td align="center">Physics-informed Regression</td><td align="center">Extrapolation 에 대응한다. 입력이 학습 범위 밖으로 나가면 데이터만으로 학습한 관계의 <b>외삽</b>은 보장되지 않는다. 공정의 <b>물리 관계</b> (보존 법칙, 단조성) 를 model 구조나 손실에 넣으면 학습 범위 밖에서도 그 관계를 따른다. 물리 관계를 식으로 적을 수 있어야 쓸 수 있다.</td><td align="center">E4</td><td align="center">

[[19](#ref-19)]

</td></tr>
<tr><td align="center" rowspan="6">P4</td><td align="center">1</td><td align="center">Statistical Basis</td><td align="center">PCA + Ridge</td><td align="center">profile M 개를 학습 데이터의 <b>주성분</b> score K 개로 압축하고, x 로 score 를 예측한 뒤 위치로 되돌린다. 기저를 고정하면 회귀 계수가 Mp 개에서 <b>Kp</b> 개로 줄고 위치 사이 상관이 score 에 담긴다. K 를 출력 <b>분산</b> 기준만으로 고르면 x 로 설명되는 작은 국소 성분이 빠질 수 있다.</td><td align="center">E2</td><td align="center">

[[20](#ref-20)]

</td></tr>
<tr><td align="center">2</td><td align="center">Spatial Basis</td><td align="center">Zernike + Ridge,<br>RBF + Ridge</td><td align="center">profile 을 원판 위 <b>Zernike 다항식</b>이나 위치마다 중심을 둔 <b>RBF</b> 의 계수 몇 개로 표현해 예측한다. 기저가 <b>데이터와 무관</b>하게 정해져 데이터가 적어도 흔들리지 않고, M 개 위치가 하나의 <b>매끄러운 면</b>으로 묶인다.</td><td align="center">E4</td><td align="center">

[[21](#ref-21)] [[22](#ref-22)]

</td></tr>
<tr><td align="center">3</td><td align="center">Low-rank Regression</td><td align="center">RRR</td><td align="center">계수 행렬 B 의 <b>rank</b> 를 K 로 제한해 B = UV<sup>T</sup> 로 둔다. U ∈ R<sup>p×K</sup> 는 x 에서 공통 요인 K 개를 만드는 행렬, V ∈ R<sup>M×K</sup> 는 공통 요인을 위치 M 개로 보내는 행렬이다. 출력 압축과 회귀를 <b>y 의 예측 오차</b> 기준으로 함께 정한다.</td><td align="center">E4</td><td align="center">

[[23](#ref-23)]

</td></tr>
<tr><td align="center">4</td><td align="center">Latent Variable Regression</td><td align="center">PLS2</td><td align="center">x 와 y 의 <b>공분산</b>이 최대인 잠재 변수 K 개를 뽑아 그것으로 y M 개를 함께 예측한다. 잠재 변수를 x 와 y 양쪽으로 정해, 출력 분산만으로 기저를 정할 때 빠지던 x 관련 성분을 남긴다. 입력의 <b>공선성</b>에도 계수가 흔들리지 않는다.</td><td align="center">E4</td><td align="center">

[[24](#ref-24)]

</td></tr>
<tr><td align="center">5</td><td align="center">Nonlinear Output Compression</td><td align="center">Output Autoencoder + Regressor</td><td align="center">profile 을 autoencoder 로 <b>비선형</b> 잠재 벡터 K 개로 압축하고, x 로 잠재 벡터를 예측한 뒤 decoder 로 profile 을 복원한다. 위치 사이 관계가 선형 기저로 표현되지 않을 때 PCA 보다 적은 K 로 profile 을 표현한다.</td><td align="center">E4</td><td align="center">

[[2](#ref-2)]

</td></tr>
<tr><td align="center">6</td><td align="center">Parameter Sharing</td><td align="center">Multi-task NN</td><td align="center">M 개 위치를 <b>task</b> 로 두고 은닉층을 함께 쓰며 출력층만 위치마다 둔다 (hard parameter sharing). 공유 은닉층이 위치들의 <b>공통 표현</b>을 학습해, 위치마다 따로 학습할 때보다 추정이 안정된다.</td><td align="center">E4</td><td align="center">

[[25](#ref-25)]

</td></tr>
<tr><td align="center" rowspan="5">P5</td><td align="center">1</td><td align="center">Spatial Kernel</td><td align="center">Multi-output GP,<br>Spatial GP</td><td align="center">위치 사이 <b>공간 상관</b>을 kernel 로 두어, 이웃 위치의 예측이 서로 정보를 나눈다. Multi-output GP 는 출력 사이 공분산을 학습하고, spatial GP 는 위치 좌표의 거리로 공분산을 정한다. 반도체 사례는 wafer profile 모니터링이며, x 로 예측한 VM 사례는 아니다.</td><td align="center">E3</td><td align="center">

[[26](#ref-26)] [[27](#ref-27)]

</td></tr>
<tr><td align="center">2</td><td align="center">Spatial Graph Learning</td><td align="center">GCN,<br>GAT</td><td align="center">M 개 위치를 이웃 <b>graph</b> 로 이어 예측하면, 이웃 정보가 <b>전달</b>되어 예측이 이웃과 어긋나지 않는다. 측정 위치의 <b>배치</b>를 graph 연결로 직접 넣는다. 여러 측정 위치의 VM 에서 graph model 의 오차가 가장 작았고, 이웃 정의는 측정 배치와 맞춰야 한다.</td><td align="center">E2</td><td align="center">

[[28](#ref-28)] [[20](#ref-20)] [[11](#ref-11)]

</td></tr>
<tr><td align="center">3</td><td align="center">Output Dependency</td><td align="center">Regressor Chain</td><td align="center">앞 위치의 <b>예측값</b>을 다음 위치의 <b>입력</b>으로 넣어 y 사이 관계를 학습한다. 위치별 Ridge 를 그대로 쓰고 입력만 늘린다. 위치의 순서에 따라 결과가 달라져, 순서를 여러 개 두고 그 예측을 평균한다.</td><td align="center">E4</td><td align="center">

[[29](#ref-29)]

</td></tr>
<tr><td align="center">4</td><td align="center">Local Shape Learning</td><td align="center">Difference Loss</td><td align="center">이웃 위치의 <b>예측 차이</b>가 <b>실측 차이</b>와 같도록 손실 항 L<sub>diff</sub> 를 더해 국소 <b>기울기</b>를 학습한다. M 개 출력을 한 model 이 <b>gradient</b> 로 학습하면 MLP 가 아닌 multi-output 선형 model 에도 쓸 수 있다.</td><td align="center">E4</td><td align="center">

[[30](#ref-30)]

</td></tr>
<tr><td align="center">5</td><td align="center">Global Shape Learning</td><td align="center">Correlation Loss + MSE</td><td align="center">예측 profile 과 실측 profile 의 <b>상관</b>을 손실 L<sub>shape</sub> 에 넣어 전체 <b>모양</b>의 일치를 학습한다. 상관은 예측의 <b>크기</b>와 <b>평행 이동</b>에 무관해 상관만 쓰면 크기가 틀린 예측도 손실이 작으므로, MSE 를 함께 쓴다. M 개 출력을 한 model 이 gradient 로 학습하면 쓸 수 있다.</td><td align="center">E4</td><td align="center">

[[31](#ref-31)]

</td></tr>
</table>

- Evidence 는 행의 출처 가운데 대상 문제에 가장 가까운 등급이다. 등급은 이 문서가 정한 분류이며 업계 표준이 아니다.
    - E1: 대상 공정의 wafer profile 예측에 적용한 사례
    - E2: 다른 반도체 공정의 wafer profile 예측에 적용한 사례
    - E3: 반도체 VM 이나 wafer 품질 분석에 적용한 사례
    - E4: 일반 ML 또는 통계 방법론과 이론
- Table 3 에 E1 인 행은 없다.
- P2-2 의 출처 [[3](#ref-3)] 는 supervised PCA 의 문헌이다.

### 5.2 Distribution Shift (P3)

P3 는 학습 기간 이후 wafer 에서 성능이 떨어지는 문제를 바뀌는 대상에 따라 세 유형으로 나눈다. P(x) 는 입력 분포, P(y | x) 는 x 가 주어졌을 때 y 의 조건부 분포이며, 세 유형은 아래 Table 4 이다.

Table 4. Distribution shift type

<table>
<tr><th align="center" colspan="2">Problem Type</th><th align="center">P(x)</th><th align="center">P(y | x)</th><th align="center">Input Range</th></tr>
<tr><td align="center" rowspan="2">Covariate Shift</td><td align="center">Interpolation</td><td align="center">변함</td><td align="center">유지</td><td align="center">학습 범위 안</td></tr>
<tr><td align="center">Extrapolation</td><td align="center">변함</td><td align="center">유지</td><td align="center">학습 범위 밖</td></tr>
<tr><td align="center" colspan="2">Concept Drift</td><td align="center">무관</td><td align="center">변함</td><td align="center">학습 범위 안</td></tr>
</table>

- Interpolation 은 x-y 관계가 그대로이고 입력 분포가 학습 범위 안에서 바뀐 covariate shift 여서, 학습 데이터 안에서 새 입력 분포와 닮은 샘플에 가중을 주어 보정한다 (P3-1).
- Extrapolation 은 입력 분포가 학습 데이터가 덮지 않은 범위로 바뀐 covariate shift 이다. 그 범위에는 가중을 줄 학습 샘플이 없어 interpolation 의 보정이 통하지 않으므로, 입력을 학습 범위로 되돌리거나 물리 관계로 외삽한다 (P3-6, P3-7).
- Concept drift 는 같은 x 에서 y 의 분포가 바뀐 것이어서, 최근 관계, 장비 상태별 관계, 시간에 따라 변하는 계수, 기간 사이에 유지되는 관계로 대응한다 (P3-2, P3-3, P3-4, P3-5).
- 유형은 학습 기간 이후 wafer 의 x 와 잔차로 가린다. x 가 학습 범위 밖이면 extrapolation 이다. x 가 학습 범위 안이면, 같은 x 범위에서 학습 기간과 잔차가 같을 때 interpolation, 달라질 때 concept drift 이다.

분포 변화의 유형과 시간에 따른 변화 양상은 아래 [Fig 3](#fig-3) 이다.

<img src="wafer-profile-model-search-ko_fig/fig3_distribution_shift.svg" width="800" style="max-width: 100%;" alt="Fig 3">

<a id="fig-3"></a>
Fig 3. Distribution shift type and temporal pattern

- 행은 Table 4 의 세 유형이다. Interpolation 은 입력이 학습 데이터가 덮는 범위 (support) 안에서 P(x) 가 바뀌는 covariate shift, Extrapolation 은 입력이 그 범위 밖으로 나가는 covariate shift 이다.
- 열은 시간에 따른 변화 양상이며, 서서히 바뀌는 gradual, 한 시점에 바뀌는 abrupt, 앞선 상태가 다시 나타나는 recurring 이다.
- 회색 띠는 학습 때 입력 x 의 범위, 점선은 학습 기간의 끝이다. 파랑 선은 입력 x, 주황 선은 x-y 관계의 계수이다.
- 칸 오른쪽 위의 번호는 그 칸에 대응하는 Table 3 의 P3 Solution 이다.
- P(x) 와 P(y | x) 가 함께 바뀌는 경우도 있다.

### 5.3 Output Representation and Dependency Boundary (P4, P5)

P4 와 P5 는 모두 y 사이 관계를 쓰지만, P4 는 출력의 공통 표현 (representation) 을, P5 는 출력 사이 관계 (relationship) 를 학습한다. 두 Problem 을 견주면 아래 Table 5 이다.

Table 5. Output representation and dependency boundary

| Aspect           | P4 Inefficient Output Representation             | P5 Insufficient Output Dependency Modeling                      |
| :--------------: | :-----------------------------------------: | :--------------------------------------------------: |
| Learned object   | 출력 M 개를 묶는 공통 표현 K 개             | 출력 사이 관계 (이웃 차이, profile 모양, 합 = 0)     |
| Mechanism        | 추정할 계수를 Mp 개에서 줄인다              | 손실, 제약, 출력 사이 연결로 관계를 지킨다           |
| Performance gap  | Per-location R² score                       | Profile-level R² score                               |
| Example          | P4-3 RRR                                    | P5-4 Difference Loss                                 |

- P2-5 와 P5-2 는 같은 GCN, GAT 를 쓰되 노드가 다르다. P2-5 는 센서를 노드로 두어 입력 정보를 쓰고, P5-2 는 측정 위치를 노드로 두어 출력 사이 관계를 쓴다.
- Spatial GP 는 위치 사이 공분산을 kernel 로 직접 정하므로 P5 (P5-1) 에 둔다.

P4 와 P5 가 학습하는 대상은 아래 [Fig 4](#fig-4) 이다.

<img src="wafer-profile-model-search-ko_fig/fig4_output_structure.svg" width="900" style="max-width: 100%;" alt="Fig 4">

<a id="fig-4"></a>
Fig 4. Shared output representation and output relationship modeling

- (a) P4 는 입력 x 에서 공통 표현 K 개 (shared latent factors) 를 구하고, 예측 ŷ ∈ R^M 의 M 개 위치를 그 K 개로 함께 예측한다.
- (a) 의 순서는 Input x → Model → Shared latent factors → ŷ 이다. Model 이 x 로 score K 개를 예측하고, 그 K 개를 기저로 M 개 위치에 되돌린다 (Table 1 의 Kp). Model 을 shared latent factors 뒤에 두면 입력 x 를 먼저 압축하는 P2-1 이 된다.
- (a) 에서 위치마다 score K 개에 그 위치의 기저 값을 곱해 더하면 그 위치의 예측 ŷ<sub>j</sub> 가 된다. 기저는 학습 때 정해 두고 예측 때는 바꾸지 않으므로, 새 wafer 에서는 model 이 x 로 score K 개만 예측하면 M 개 위치의 예측이 모두 나온다. 기저는 P4-1 PCA 에서 학습 데이터 y 의 주성분, P4-2 에서 Zernike 나 RBF 같은 원판 위 함수, P4-3 RRR 에서 B = UV<sup>T</sup> 의 V 이다.
- (b) P5 는 측정 위치를 노드로, 위치 사이 관계 (이웃 차이, profile 모양, 합 = 0) 를 연결로 두고 학습한다. 노드의 배치는 개념도이며 실제 측정 위치가 아니다.
- (b) 의 순서는 Input x → Model → 측정 위치 graph → ŷ 이다. Model 이 x 로 M 개 위치를 예측할 때, 위치 사이 관계 (이웃 차이, profile 모양, 합 = 0) 를 예측에 반영하거나 그 관계를 지키도록 학습한다. 위치 사이 관계를 model 앞 입력 쪽에 두면 센서를 노드로 두는 P2-5 가 된다.
- (b) 에서 위치 사이 관계가 들어가는 곳은 후보마다 다르다. P5-1 은 위치 사이 공분산 kernel 로, P5-2 는 이웃 graph 의 정보 전달로, P5-3 은 앞 위치의 예측값을 다음 위치의 입력으로 넣어, 예측 때 이웃 위치의 정보가 ŷ<sub>j</sub> 에 들어간다. P5-4 와 P5-5 는 학습 손실에 L<sub>diff</sub> 와 L<sub>shape</sub> 를 더해 학습 때만 관계를 쓰므로, 예측 때는 model 이 x 로 M 개 위치를 바로 예측한다.

### 5.4 Output Constraint

편차 y 는 정의상 wafer 마다 M 개의 합이 0 이므로, 예측도 합 = 0 을 지켜야 한다. Zero-sum projection 은 어느 model 의 예측 M 개에서든 그 평균을 빼어 합 = 0 을 정확히 지키는 후처리이며, Table 3 의 모든 후보에 공통으로 적용하는 output constraint 로 둔다 [[32](#ref-32)].

- Projection 은 wafer 마다 SSE 를 늘리지 않는다. 유도는 [Appendix B](#appendix-b-zero-sum-projection) 에 있다.
- 모든 위치에 같은 x, 같은 정규화 계수, 같은 전처리를 쓰는 MSE 기반 Ridge 의 예측은 projection 없이도 합이 0 이어서, projection 이 예측을 바꾸지 않는다.
- Huber loss, 위치별 feature 선택, 위치마다 다른 정규화 계수를 쓰면 합 = 0 이 보장되지 않으므로 projection 을 적용한다.
- 학습 중에 합 = 0 을 등식 제약으로 넣는 constrained regression 도 같은 목적으로 쓸 수 있다.
- 출처 [[32](#ref-32)] 는 같은 방법이 아니라 합 제약을 지키는 예측 (forecast reconciliation) 이라는 같은 개념의 문헌이다.

## References

<a id="ref-1"></a>
[1] yRocket. [AI/ML Model Development Engineering Workflow](https://github.com/ykim2718/AIML/blob/main/AIOps/AIML-Model-Development-Workflow/aiml-model-development-workflow-ko.md). GitHub.<br>
<a id="ref-2"></a>
[2] Hinton, G. E., & Salakhutdinov, R. R. (2006). [Reducing the Dimensionality of Data with Neural Networks](https://doi.org/10.1126/science.1127647). *Science*, 313(5786), 504–507.<br>
<a id="ref-3"></a>
[3] Bair, E., Hastie, T., Paul, D., & Tibshirani, R. (2006). [Prediction by Supervised Principal Components](https://doi.org/10.1198/016214505000000628). *Journal of the American Statistical Association*, 101(473), 119–137.<br>
<a id="ref-4"></a>
[4] Chen, T., & Guestrin, C. (2016). [XGBoost: A Scalable Tree Boosting System](https://doi.org/10.1145/2939672.2939785). *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.<br>
<a id="ref-5"></a>
[5] Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). [CatBoost: Unbiased Boosting with Categorical Features](https://arxiv.org/abs/1706.09516). NeurIPS 2018.<br>
<a id="ref-6"></a>
[6] Almon, S. (1965). The Distributed Lag Between Capital Appropriations and Expenditures. *Econometrica*, 33(1), 178–196.<br>
<a id="ref-7"></a>
[7] Bai, S., Kolter, J. Z., & Koltun, V. (2018). [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271). arXiv:1803.01271.<br>
<a id="ref-8"></a>
[8] Hochreiter, S., & Schmidhuber, J. (1997). [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735). *Neural Computation*, 9(8), 1735–1780.<br>
<a id="ref-9"></a>
[9] [IEEE Xplore document 10692635](https://ieeexplore.ieee.org/document/10692635/) (2024).<br>
<a id="ref-10"></a>
[10] Han, T., Lee, S. K., Ko, H., et al. (2026). [Graph Attention-Based Virtual Metrology for Film Deposition Processes in Semiconductor Manufacturing](https://arxiv.org/abs/2606.00923). arXiv:2606.00923.<br>
<a id="ref-11"></a>
[11] Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). [Graph Attention Networks](https://arxiv.org/abs/1710.10903). ICLR 2018.<br>
<a id="ref-12"></a>
[12] Shimodaira, H. (2000). [Improving Predictive Inference under Covariate Shift by Weighting the Log-Likelihood Function](https://doi.org/10.1016/S0378-3758(00)00115-4). *Journal of Statistical Planning and Inference*, 90(2), 227–244.<br>
<a id="ref-13"></a>
[13] Klinkenberg, R. (2004). [Learning Drifting Concepts: Example Selection vs. Example Weighting](https://doi.org/10.3233/IDA-2004-8305). *Intelligent Data Analysis*, 8(3), 281–300.<br>
<a id="ref-14"></a>
[14] [IEEE Xplore document 11409696](https://ieeexplore.ieee.org/abstract/document/11409696/) (2025).<br>
<a id="ref-15"></a>
[15] Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). [Adaptive Mixtures of Local Experts](https://doi.org/10.1162/neco.1991.3.1.79). *Neural Computation*, 3(1), 79–87.<br>
<a id="ref-16"></a>
[16] Kalman, R. E. (1960). [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552). *Journal of Basic Engineering*, 82(1), 35–45.<br>
<a id="ref-17"></a>
[17] Arjovsky, M., Bottou, L., Gulrajani, I., & Lopez-Paz, D. (2019). [Invariant Risk Minimization](https://arxiv.org/abs/1907.02893). arXiv:1907.02893.<br>
<a id="ref-18"></a>
[18] Box, G. E. P., & Jenkins, G. M. (1970). *Time Series Analysis: Forecasting and Control*. Holden-Day.<br>
<a id="ref-19"></a>
[19] Karniadakis, G. E., Kevrekidis, I. G., Lu, L., Perdikaris, P., Wang, S., & Yang, L. (2021). [Physics-informed Machine Learning](https://doi.org/10.1038/s42254-021-00314-5). *Nature Reviews Physics*, 3(6), 422–440.<br>
<a id="ref-20"></a>
[20] [SSRN abstract 7619899](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7619899). SSRN preprint.<br>
<a id="ref-21"></a>
[21] Noll, R. J. (1976). [Zernike Polynomials and Atmospheric Turbulence](https://doi.org/10.1364/JOSA.66.000207). *Journal of the Optical Society of America*, 66(3), 207–211.<br>
<a id="ref-22"></a>
[22] Park, J., & Sandberg, I. W. (1991). [Universal Approximation Using Radial-Basis-Function Networks](https://doi.org/10.1162/neco.1991.3.2.246). *Neural Computation*, 3(2), 246–257.<br>
<a id="ref-23"></a>
[23] Izenman, A. J. (1975). [Reduced-Rank Regression for the Multivariate Linear Model](https://doi.org/10.1016/0047-259X(75)90042-1). *Journal of Multivariate Analysis*, 5(2), 248–264.<br>
<a id="ref-24"></a>
[24] Wold, S., Sjöström, M., & Eriksson, L. (2001). [PLS-regression: a Basic Tool of Chemometrics](https://doi.org/10.1016/S0169-7439(01)00155-1). *Chemometrics and Intelligent Laboratory Systems*, 58(2), 109–130.<br>
<a id="ref-25"></a>
[25] Caruana, R. (1997). [Multitask Learning](https://doi.org/10.1023/A:1007379606734). *Machine Learning*, 28(1), 41–75.<br>
<a id="ref-26"></a>
[26] Zhang, L., Wang, K., & Chen, N. (2016). [Monitoring Wafers' Geometric Quality Using an Additive Gaussian Process Model](https://doi.org/10.1080/0740817X.2015.1027455). *IIE Transactions*, 48(1), 1–15.<br>
<a id="ref-27"></a>
[27] Álvarez, M. A., Rosasco, L., & Lawrence, N. D. (2012). [Kernels for Vector-Valued Functions: A Review](https://doi.org/10.1561/2200000036). *Foundations and Trends in Machine Learning*, 4(3), 195–266.<br>
<a id="ref-28"></a>
[28] Kipf, T. N., & Welling, M. (2017). [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907). ICLR 2017.<br>
<a id="ref-29"></a>
[29] Spyromitros-Xioufis, E., Tsoumakas, G., Groves, W., & Vlahavas, I. (2016). [Multi-Target Regression via Input Space Expansion: Treating Targets as Inputs](https://doi.org/10.1007/s10994-016-5546-z). *Machine Learning*, 104(1), 55–98.<br>
<a id="ref-30"></a>
[30] Mathieu, M., Couprie, C., & LeCun, Y. (2016). [Deep Multi-Scale Video Prediction beyond Mean Square Error](https://arxiv.org/abs/1511.05440). ICLR 2016.<br>
<a id="ref-31"></a>
[31] Chen, C., Yang, X., Huang, R., et al. (2022). [Fine-grained Correlation Loss for Regression](https://arxiv.org/abs/2207.00347). arXiv:2207.00347.<br>
<a id="ref-32"></a>
[32] Wickramasuriya, S. L., Athanasopoulos, G., & Hyndman, R. J. (2019). [Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization](https://doi.org/10.1080/01621459.2018.1448825). *Journal of the American Statistical Association*, 114(526), 804–819.

---

## Appendix A. Terminology

- **Autoencoder**: 입력을 작은 잠재 벡터로 압축한 뒤 다시 입력으로 복원하도록 학습하는 신경망이다.
- **CatBoost**: 범주형 feature 를 순서 기반으로 처리하는 gradient boosting decision tree library 이다.
- **concept drift**: 입력 분포와 무관하게 x 가 주어졌을 때 y 의 조건부 분포 P(y | x) 가 달라지는 현상이다.
- **constrained regression**: 계수나 예측이 등식 또는 부등식 제약을 지키도록 손실을 최소화하는 회귀이다.
- **covariate shift (공변량 이동)**: 입력과 출력의 관계는 그대로이고 입력 분포 P(x) 만 학습 때와 달라지는 현상이다.
- **density ratio (밀도비)**: 기준 분포의 확률밀도를 학습 분포의 확률밀도로 나눈 값이다.
- **distributed lag (분산 시차)**: 현재 출력을 현재와 과거 여러 시점의 입력의 가중합으로 설명하는 회귀 구조이다.
- **dynamic regression**: 회귀 계수가 시간에 따라 변하도록 둔 회귀이다.
- **extrapolation**: 학습 데이터가 덮지 않은 입력 범위에서 예측하는 것이다.
- **forecast reconciliation**: 따로 낸 예측값들이 합 제약 같은 구조 관계를 지키도록 조정하는 방법이다.
- **GAT (Graph Attention Network)**: 이웃 노드의 정보를 섞을 때 이웃마다 학습한 attention 가중을 주는 graph 신경망이다.
- **GCN (Graph Convolutional Network)**: 노드의 feature 를 graph 의 이웃 노드와 섞어 갱신하는 신경망이다.
- **GP (Gaussian Process)**: 임의의 입력 점 묶음에서 함숫값이 다변량 정규분포를 따르도록, 평균 함수와 kernel 로 정한 함수 위의 확률 model 이다.
- **hard parameter sharing**: 여러 task 가 은닉층을 함께 쓰고 출력층만 task 마다 두는 multi-task 학습 구조이다.
- **IRM (Invariant Risk Minimization)**: 여러 환경에서 같은 계수가 최적이 되도록 벌점을 더해 학습하는 방법이다.
- **Kalman filter**: 선형 state-space model 에서 새 관측이 들어올 때마다 상태의 추정값과 분산을 갱신하는 알고리즘이다.
- **LSTM (Long Short-Term Memory)**: gate 로 기억할 정보와 버릴 정보를 정하는 순환 신경망이다.
- **Mixture of Experts**: gate 신경망이 입력마다 여러 expert model 의 가중을 정해 예측을 섞는 model 이다.
- **MLP (Multi-Layer Perceptron)**: fully connected layer 를 여러 층 쌓은 신경망이다.
- **MSE (Mean Squared Error)**: 예측과 실측의 차이를 제곱해 평균한 손실이다.
- **multi-output GP**: 여러 출력 사이의 공분산을 함께 둔 kernel 로 여러 출력을 함께 예측하는 GP 이다.
- **Multi-task NN (Multi-task Neural Network)**: 여러 task 를 한 신경망에서 함께 학습해 task 사이에 표현을 나누는 model 이다.
- **operating state**: 장비가 놓인 상태 (PM 직후, 열화 진행 등) 를 구간으로 나눈 것이다.
- **PCA (Principal Component Analysis)**: 상관이 있는 여러 변수를 분산이 큰 순서의 서로 상관없는 score 몇 개로 줄이는 방법이다.
- **physics-informed regression**: 물리 관계를 model 구조나 손실 항에 넣어 데이터와 물리 관계를 함께 맞추는 회귀이다.
- **PLS2 (Partial Least Squares 2)**: 입력 변수와 여러 출력 변수의 공분산이 최대가 되는 잠재 변수를 뽑아 그것으로 출력을 함께 예측하는 회귀 방법이다.
- **PM (Preventive Maintenance)**: 장비를 정해진 간격으로 점검하고 부품을 교체하는 예방 정비이다.
- **preprint**: 동료 심사를 거쳐 게재되기 전에 공개한 논문이다.
- **RBF (Radial Basis Function)**: 중심에서의 거리만으로 값이 정해지는 기저 함수이다.
- **Regressor chain**: 앞 출력의 예측값을 다음 출력 model 의 입력에 더해 차례로 예측하는 multi-output 회귀 방법이다.
- **Ridge**: 계수의 제곱합에 벌점을 주는 선형 회귀이다.
- **RRR (Reduced-Rank Regression)**: 다출력 선형 회귀의 계수 행렬 rank 를 출력 수보다 작게 제한하는 회귀이다.
- **R² score**: 1 에서 잔차 제곱합을 전체 제곱합으로 나눈 값을 뺀 회귀 성능 지표이다.
- **SSE (Sum of Squared Errors)**: 예측과 실측의 차이를 제곱해 더한 값이다.
- **state-space model**: 관측되지 않는 상태의 시간 변화와 그 상태에서 관측이 나오는 관계를 두 식으로 적은 model 이다.
- **supervised autoencoder**: 복원 손실에 출력 예측 손실을 더해 학습하는 autoencoder 이다.
- **supervised PCA**: 출력과 상관이 큰 입력 feature 만 골라 주성분을 뽑는 PCA 이다.
- **TCN (Temporal Convolutional Network)**: 과거 시점만 보는 dilated convolution 을 쌓아 시계열을 처리하는 신경망이다.
- **VM (Virtual Metrology)**: 계측 대신 공정·장비 데이터로 계측값을 예측하는 방법이다.
- **XGBoost**: 정규화 항을 넣은 gradient boosting decision tree library 이다.
- **Zernike polynomial**: 원판 위에서 서로 직교하는 다항식 기저이다.
- **zero-sum projection**: 예측 M 개에서 그 평균을 빼어 합이 0 이 되게 하는 변환이다.

## Appendix B. Zero-sum Projection

Wafer 한 장의 예측 ŷ<sub>j</sub> (j = 1, ..., M) 에서 예측 평균 m 을 빼는 변환이 zero-sum projection 이다. 예측 평균은 아래 식 (1) 이다.

```math
m = \frac{1}{M}\sum_{k=1}^{M}\hat{y}_{k} \hspace{19em} (1)
```

Projection 뒤의 예측 ŷ<sup>∗</sup><sub>j</sub> 는 아래 식 (2) 이며, 합이 Σŷ<sub>j</sub> − Mm = 0 이 된다.

```math
\hat{y}^{\ast}_{j} = \hat{y}_{j} - m \hspace{19em} (2)
```

j 번째 위치의 오차를 e<sub>j</sub> = y<sub>j</sub> − ŷ<sub>j</sub>, wafer 한 장의 오차 제곱합을 SSE = Σe<sub>j</sub><sup>2</sup> 로 둔다. 편차는 정의상 Σy<sub>j</sub> = 0 이므로 오차의 합은 아래 식 (3) 이다.

```math
\sum_{j=1}^{M} e_{j} = \sum_{j=1}^{M} y_{j} - \sum_{j=1}^{M} \hat{y}_{j} = -Mm \hspace{19em} (3)
```

Projection 뒤의 오차는 y<sub>j</sub> − ŷ<sup>∗</sup><sub>j</sub> = e<sub>j</sub> + m 이다. 이 오차의 제곱합을 펼치고 식 (3) 을 넣으면 아래 식 (4) 이다.

```math
\mathrm{SSE}^{\ast} = \sum_{j=1}^{M} (e_{j} + m)^{2} = \mathrm{SSE} + 2m\sum_{j=1}^{M} e_{j} + Mm^{2} = \mathrm{SSE} - Mm^{2} \hspace{19em} (4)
```

- Wafer 마다 SSE<sup>∗</sup> 는 m ≠ 0 이면 SSE 보다 작고, m = 0 이면 SSE 와 같다.
- 위치 하나를 여러 wafer 에 걸쳐 모은 SSE 는 늘 수 있어, 위치별 R² score 는 EVD 에서 함께 확인한다.

#### Ridge Regression

학습 wafer n 장의 입력을 행렬 X ∈ R<sup>n×p</sup>, 편차를 행렬 Y ∈ R<sup>n×M</sup> 로 둔다. 1 ∈ R<sup>M</sup> 은 원소가 모두 1 인 vector, λ 는 정규화 계수, I 는 p×p 단위 행렬이다. 편차는 wafer 마다 합이 0 이므로 Y1 = 0 이다. 모든 위치에 같은 X 와 같은 λ 를 쓰는 MSE 기반 Ridge 의 계수 행렬 B ∈ R<sup>p×M</sup> 은 아래 식 (5) 이다.

```math
\mathbf{B} = \left(\mathbf{X}^{\top}\mathbf{X} + \lambda\mathbf{I}\right)^{-1}\mathbf{X}^{\top}\mathbf{Y} \hspace{19em} (5)
```

식 (5) 의 양변 오른쪽에 1 을 곱하고 Y1 = 0 을 넣으면 아래 식 (6) 이다.

```math
\mathbf{B}\mathbf{1} = \left(\mathbf{X}^{\top}\mathbf{X} + \lambda\mathbf{I}\right)^{-1}\mathbf{X}^{\top}\mathbf{Y}\mathbf{1} = \mathbf{0} \hspace{19em} (6)
```

새 wafer 의 예측 ŷ = B<sup>T</sup>x 의 합은 ŷ<sup>T</sup>1 = x<sup>T</sup>B1 = 0 이다. 따라서 식 (1) 의 m 이 0 이고, 식 (4) 에서 SSE<sup>∗</sup> = SSE 이므로 projection 은 예측을 바꾸지 않는다.

- x 를 학습 데이터 평균 x̄ 로 중심화하고 위치마다 절편을 두어도, j 번째 절편은 ȳ<sub>j</sub> − x̄<sup>T</sup>b<sub>j</sub> 이다. ȳ<sub>j</sub> 는 학습 데이터의 y<sub>j</sub> 평균, b<sub>j</sub> 는 B 의 j 번째 열이며, 절편의 합은 Σȳ<sub>j</sub> − x̄<sup>T</sup>B1 = 0 이므로 같은 결론이다.
- 위치마다 Huber 가중이 다르거나, 위치마다 다른 feature 를 고르거나, 위치마다 다른 λ 를 쓰면 식 (5) 의 X 나 λ 가 위치마다 달라진다. 그러면 B 를 Y 에 같은 행렬을 곱한 꼴로 쓸 수 없어 식 (6) 이 성립하지 않으므로, 합 = 0 이 보장되지 않는다.
