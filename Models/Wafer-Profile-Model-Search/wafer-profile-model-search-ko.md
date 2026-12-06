# Wafer Profile Model Search
Version 3 | Created: 2026-12-06 | Updated: 2026-12-06 04:14 CST

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Notation](#3-notation)
- [4. Problem Statement](#4-problem-statement)
- [5. Taxonomy and its Hierarchy](#5-taxonomy-and-its-hierarchy)
    - [5.1 Comparison](#51-comparison)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)

## 1. Purpose

**Problem Statement**:<br>
Wafer profile model 의 R² score 가 목표에 못 미치는 원인마다 시험할 model 후보가 근거와 출처와 함께 정리되어 있지 않다.

**Goal**:

- 원인을 Problem Statement 네 개 (P1, P2, P3, P4) 로 나눈다.
- Problem 마다 해결 방법과 model 후보 (Method), 쓰는 기법 (Technique), 작동 원리와 후보로 둔 근거 (Mechanism), 연도, 출처를 한 표에서 고를 수 있게 한다.

**Non-Goal**:

- 후보의 실험, 검증, 선정 (EVD) 은 다루지 않는다.
- R² score 의 현재값과 목표값은 다루지 않는다.

## 2. Summary

- 이 문서는 wafer profile model 의 R² score 가 목표에 못 미치는 원인을 Problem Statement 네 개로 나누고, Problem 마다 해결책 후보를 출처와 함께 정리한 PSM 표를 제공한다.
- P1 과 P2 는 데이터 측면의 원인이고, P3 와 P4 는 model 측면의 원인이다.
- P1 에는 입력 feature 에 남은 신호를 살리는 후보 4 개, P2 에는 학습 기간 밖으로 이동한 입력에 대응하는 후보 5 개를 둔다.
- P3 에는 13 개 위치를 적은 수의 표현으로 묶는 후보 4 개, P4 에는 y 사이 관계 (profile 모양, 합 = 0) 를 학습하는 후보 5 개를 둔다.

## 3. Notation

문서에서 쓰는 기호는 아래 Table 1 이다.

Table 1. Notation

| Symbol              | Meaning                                                              |
| :-----------------: | :------------------------------------------------------------------: |
| x ∈ R^p             | wafer 하나의 입력 feature vector                                     |
| p                   | 입력 feature 의 수                                                   |
| y ∈ R^13            | wafer 하나의 위치별 편차 (위치 두께 − wafer 평균) 13 개              |
| 13p                 | 13 개 위치를 독립 회귀로 풀 때 따로 추정하는 계수의 수               |
| K                   | profile 을 압축한 score 의 수 (K &lt; 13)                            |
| Kp                  | score K 개를 예측할 때 추정하는 계수의 수                            |
| L<sub>diff</sub>    | 이웃 위치의 예측 차이와 실측 차이가 같도록 더하는 손실 항            |
| L<sub>shape</sub>   | 예측 profile 과 실측 profile 의 상관을 넣은 손실 항                  |
| L<sub>sum</sub>     | 예측 13 개의 합을 0 으로 당기는 벌점 항                              |

## 4. Problem Statement

R² score 가 목표에 못 미치는 원인은 데이터 측면 둘 (P1, P2) 과 model 측면 둘 (P3, P4) 이다. 네 Problem Statement 는 아래 Table 2 이다.

Table 2. Problem statement

| No. | Problem Statement |
| :-: | :---------------: |
| P1  | 위치별 편차 (위치 두께 − wafer 평균) 는 공통 성분이 빠져, 가장자리 위치 (P9 등) 는 x 로 설명되는 신호가 작아 SNR 이 낮고, 위치별 R² score &lt;현재값&gt; 이 목표 &lt;목표값&gt; 에 못 미친다 (데이터 측면) |
| P2  | 함께 움직이는 입력 feature (Target Life · DC1 전류 · 전압) 가 학습 기간에 없던 범위로 이동해 (non-stationarity), 학습 기간 이후 wafer 의 R² score &lt;현재값&gt; 이 목표 &lt;목표값&gt; 에 못 미친다 (데이터 측면) |
| P3  | 13 개 위치를 정보를 나누지 않는 독립 회귀로 풀어 계수 13p 개를 따로 추정해, 위치별 R² score &lt;현재값&gt; 이 목표 &lt;목표값&gt; 에 못 미친다 (model 측면) |
| P4  | 학습 손실 (Ridge + Huber) 을 y 마다 독립으로 계산해 y 사이 관계 (profile 모양, 합 = 0) 를 보지 않아, profile 모양의 R² score &lt;현재값&gt; 이 목표 &lt;목표값&gt; 에 못 미친다 (model 측면) |

&lt;현재값&gt; 과 &lt;목표값&gt; 은 과제에서 측정한 값으로 바꾸어 채운다.

## 5. Taxonomy and its Hierarchy

해결책 후보 18 개는 원인의 측면과 목표에 못 미치는 R² score 의 두 축으로 나뉘고, Problem, Method, Model 의 세 층으로 내려간다. 두 축은 아래 [Fig 1](#fig-1) 이다.

```text
AXIS                     VALUES

Cause side           >   Data (P1, P2)          | Model (P3, P4)
R2 score below goal  >   Per-location (P1, P3)  | After training period (P2) | Profile shape (P4)
```

<a id="fig-1"></a>
Fig 1. Two axes of the problem statements

- Cause side 는 Table 2 의 각 Problem Statement 끝 괄호에 적은 측면이다.
- R2 score below goal 은 각 Problem Statement 에서 목표에 못 미치는 R² score 이다.

Problem 하나에 Method 를 여럿 두고 (one-to-many relationship), Method 하나에 model 후보를 하나 둔다. 세 층은 아래 [Fig 2](#fig-2) 이다.

```text
PROBLEM   METHOD                                   MODEL CANDIDATE

P1    >   S1-1 Representation learning         >   Autoencoder latent vector + Ridge
          S1-2 Input history feature           >   Distributed-lag Ridge
          S1-3 Sensor graph                    >   Sensor-graph GCN
          S1-4 Process trace time embedding    >   Graph-attention VM

P2    >   S2-1 Detrending, differencing        >   Detrended, differenced feature + Ridge
          S2-2 Invariant relation over periods >   IRM-regularized regression
          S2-3 Time-decay weighting            >   Time-decay weighted Ridge
          S2-4 Importance weighting            >   Density-ratio weighted Ridge
          S2-5 Training by equipment state     >   Multi-state VM

P3    >   S3-1 PCA-based profile compression   >   PLS
          S3-2 Zernike basis profile           >   Zernike coefficient Ridge
          S3-3 Mean and shape decomposition    >   Time-LLM spatial profiling
          S3-4 Spatial GP profile              >   Additive GP

P4    >   S4-1 Neighbor difference loss        >   Multi-output MLP (difference loss)
          S4-2 Profile shape loss              >   Multi-output MLP (shape loss)
          S4-3 Sum-zero constraint loss        >   Multi-output Ridge (Huber) + sum-zero penalty
          S4-4 Measurement-location graph      >   GCN
          S4-5 Output chain                    >   Regressor chain (Ridge)
```

<a id="fig-2"></a>
Fig 2. Problem, method and model candidate hierarchy

- Problem 에서 Method 로 내려가면 원인 하나에 해결 방법이 여럿으로 늘어난다.
- Method 에서 Model candidate 로 내려가면 해결 방법 하나가 시험할 model 하나로 정해진다.

### 5.1 Comparison

Problem 마다 해결책 후보를 견주면 아래 Table 3 이다.

<a id="table-3"></a>
Table 3. Wafer profile model PSM table

<table>
<tr><th align="center">Problem</th><th align="center">No.</th><th align="center">Method</th><th align="center">Technique</th><th align="center">Mechanism</th><th align="center">Year</th><th align="center">Source</th></tr>
<tr><td align="center" rowspan="4">P1</td><td align="center">1</td><td align="center">표현 학습: Autoencoder 잠재 벡터 + Ridge</td><td align="center">Autoencoder, Ridge</td><td align="center">상관 기준으로 고른 feature 만 쓰면, 하나씩은 상관이 약하지만 <b>함께</b> 편차를 설명하는 정보가 버려진다. 입력 feature <b>전체</b>를 압축한 <b>잠재 벡터</b>를 입력으로 쓰면 버려지던 정보가 신호로 설명된다. 잠재 벡터 크기만큼만 입력이 늘어 계수 수가 적고, <b>y 없이</b> 학습 데이터의 x 만으로 만든다 (test 입력은 쓰지 않는다).</td><td align="center">2006</td><td align="center">

[[1](#ref-1)]

</td></tr>
<tr><td align="center">2</td><td align="center">입력 이력 feature: 분산 시차 Ridge (distributed-lag)</td><td align="center">distributed-lag, lag, 이동평균, Ridge</td><td align="center">편차가 현재 wafer 의 x 뿐 아니라 직전 여러 wafer 의 x <b>누적 이력</b>에도 달라지면, 그 성분은 지금 잡음으로 남는다. x 의 <b>lag · 이동평균</b>을 입력에 넣으면 이 성분이 신호로 설명된다. <b>선형</b>이라 학습 범위 밖에서도 외삽되고, 과거 <b>x</b> 만 쓰며 과거 실측 y 는 쓰지 않는다. lag 계수는 Ridge 로 매끄럽게 줄인다.</td><td align="center">1965</td><td align="center">

[[2](#ref-2)]

</td></tr>
<tr><td align="center">3</td><td align="center">센서 graph 기반 예측 (신규): Sensor-graph GCN (AI)</td><td align="center">GMRF, GCN</td><td align="center">센서 하나씩은 상관이 약해도 센서 사이 <b>의존관계</b>에 편차 정보가 있으면, 센서를 독립 feature 로 넣을 때 그 정보는 잡음으로 남는다. 센서를 노드, 의존관계 (GMRF) 를 edge 로 둔 <b>graph</b> 로 입력하면 이 성분이 신호로 설명된다. 실제 <b>PVD</b> 막 두께 예측으로 평가된 사례가 있다. 위치별 profile 성능은 공개 초록에서 확인되지 않아 <b>입력</b> 개선 후보로 둔다.</td><td align="center">2024</td><td align="center">

[[3](#ref-3)]

</td></tr>
<tr><td align="center">4</td><td align="center">공정 trace 시간 임베딩 (신규): Graph-attention VM (AI)</td><td align="center">graph attention, convolution 인코더</td><td align="center">요약 통계 feature 는 센서 trace 의 <b>시간 모양</b> 정보를 버린다. step–parameter 쌍을 노드로 두고 convolution 인코더로 trace 의 <b>시간 임베딩</b>을 뽑으면 버려지던 정보가 신호로 설명된다. 생산 wafer 센서 데이터로 <b>막 두께</b> 예측을 평가했다 (preprint). 위치별 profile 성능은 확인되지 않았다.</td><td align="center">2026</td><td align="center">

[[4](#ref-4)]

</td></tr>
<tr><td align="center" rowspan="5">P2</td><td align="center">1</td><td align="center">정상화 변환: Detrended · 차분 feature + Ridge</td><td align="center">detrending, 차분, Ridge</td><td align="center">입력의 시간 <b>추세</b>를 빼거나 <b>차분</b>하면 입력 분포가 정상에 가까워져, 학습 때와 같은 범위의 입력으로 예측한다. 추세는 <b>학습 데이터</b>로만 추정한다. 세 feature 의 공통 추세를 빼므로 <b>공선성</b>도 줄어든다.</td><td align="center">1970</td><td align="center">

[[5](#ref-5)]

</td></tr>
<tr><td align="center">2</td><td align="center">기간 간 불변 관계 학습: IRM 정규화 회귀</td><td align="center">IRM</td><td align="center">학습 데이터를 여러 <b>기간</b>으로 나누고, 기간이 바뀌어도 유지되는 <b>x-y 관계</b>만 학습하면, 입력이 학습 범위 밖으로 이동해도 관계가 덜 깨진다. 기간마다의 최적 계수가 같아지도록 하는 <b>벌점</b>을 손실에 더해, 특정 기간에만 맞는 <b>우연 관계</b>를 덜 쓴다.</td><td align="center">2019</td><td align="center">

[[6](#ref-6)]

</td></tr>
<tr><td align="center">3</td><td align="center">최근 가중 학습: 시간 감쇠 가중 Ridge</td><td align="center">time-decay weighting, Ridge</td><td align="center">학습 데이터 안에서 <b>최근 wafer</b> 에 큰 가중을 주어, 학습이 끝나는 시점의 <b>x-y 관계</b>에 맞춘다. 학습 뒤에는 갱신하지 않는다. 가중치를 시간에 따라 지수적으로 줄여, <b>감쇠율</b> 하나로 과거 반영 정도를 정한다.</td><td align="center">2004</td><td align="center">

[[7](#ref-7)]

</td></tr>
<tr><td align="center">4</td><td align="center">공변량 이동 보정: 밀도비 가중 Ridge</td><td align="center">importance weighting, 밀도비 가중, Ridge</td><td align="center">학습 기간의 <b>마지막 구간</b> 입력 분포와 닮은 학습 샘플에 큰 <b>가중</b>을 주어, 분포 차이로 생기는 오차를 줄인다. test 입력은 쓰지 않는다. 가중치를 <b>밀도비</b>로 두면 가중 손실의 최소화가 기준 분포 기준 오차의 최소화와 같다.</td><td align="center">2000</td><td align="center">

[[8](#ref-8)]

</td></tr>
<tr><td align="center">5</td><td align="center">장비 상태별 분리 학습 (신규): Multi-state VM (ML)</td><td align="center">multi-state VM</td><td align="center">PM · 열화로 장비 상태가 바뀌면 하나의 분포로 학습한 관계가 맞지 않는다. 학습 데이터를 여러 <b>operating state</b> 로 나누어 상태마다 <b>x-y 관계</b>를 학습하면, 상태가 바뀌어도 관계가 덜 깨진다. 장비 상태 변화를 <b>분포 이동</b>이 아닌 <b>상태 전환</b>으로 다룬다. 초록 수준만 확인되어 성능 수치는 없다.</td><td align="center">2025</td><td align="center">

[[9](#ref-9)]

</td></tr>
<tr><td align="center" rowspan="4">P3</td><td align="center">1</td><td align="center">PCA 기반 profile 압축 예측 (보강): PLS (Partial Least Squares)</td><td align="center">PCA, PLS</td><td align="center">13 개 위치를 score K 개 (K &lt; 13) 로 <b>압축</b>해 예측하면, 계수가 13p 개에서 <b>Kp</b> 개로 줄고 위치 사이 상관이 score 에 담긴다. x 와 profile score 의 <b>공분산</b>이 최대인 방향으로 압축과 회귀를 한 번에 푼다. 단, K 를 출력 <b>분산</b> 기준만으로 고르면 국소 거동이 빠질 수 있다.</td><td align="center">2001 / 미확인 (보강분)</td><td align="center">

[[10](#ref-10)] [[11](#ref-11)]

</td></tr>
<tr><td align="center">2</td><td align="center">Zernike 기저 profile 표현: Zernike 계수 Ridge</td><td align="center">Zernike 기저, Ridge</td><td align="center">profile 을 Zernike <b>계수</b> 몇 개로 표현해 예측하면, 계수가 줄고 13 개 위치가 하나의 <b>매끄러운 면</b>으로 묶인다. 원판 위의 <b>직교 기저</b>이고 <b>데이터와 무관</b>하게 정해져, 데이터가 적어도 흔들리지 않는다.</td><td align="center">1976</td><td align="center">

[[12](#ref-12)]

</td></tr>
<tr><td align="center">3</td><td align="center">평균 · 형상 분해 예측 (신규): Time-LLM spatial profiling (AI)</td><td align="center">Time-LLM</td><td align="center">profile 을 wafer <b>평균</b>과 공간 <b>형상</b>으로 나누어 함께 예측하면, 형상 예측이 공통 성분에 묻히지 않고 위치들이 형상 하나로 묶인다. 89 점 식각 profile 로 평가했다 (preprint). 편차 = 두께 − 평균 구조와 같으나 <b>PVD</b> 적용성은 검증되지 않았다.</td><td align="center">2026</td><td align="center">

[[13](#ref-13)]

</td></tr>
<tr><td align="center">4</td><td align="center">공간 GP profile 표현 (신규): Additive GP (ST)</td><td align="center">additive GP, kernel</td><td align="center">13 개 위치를 위치 사이 <b>공간 상관</b> (kernel) 로 묶은 하나의 함수로 표현하면, 이웃 위치가 정보를 나눠 위치별 추정이 안정된다. Zernike 와 달리 기저를 <b>데이터</b>로 정한다. wafer profile 모니터링 사례이며, x 로 예측한 VM 사례는 아니다.</td><td align="center">2016</td><td align="center">

[[14](#ref-14)]

</td></tr>
<tr><td align="center" rowspan="5">P4</td><td align="center">1</td><td align="center">이웃 차분 손실: Multi-output MLP (차분 손실)</td><td align="center">loss function, multi-output MLP, 차분 손실, gradient</td><td align="center">이웃 위치의 <b>예측 차이</b>가 <b>실측 차이</b>와 같도록 손실 항 L<sub>diff</sub> 을 더해, 국소 <b>기울기</b>를 학습한다. 13 개 출력을 <b>한 model</b> 이 내므로 출력 사이 손실을 <b>gradient</b> 로 직접 최적화한다.</td><td align="center">2016</td><td align="center">

[[15](#ref-15)]

</td></tr>
<tr><td align="center">2</td><td align="center">Profile 모양 손실: Multi-output MLP (모양 손실)</td><td align="center">loss function, multi-output MLP, 상관 손실, gradient</td><td align="center">예측 profile 과 실측 profile 의 <b>상관</b>을 손실 L<sub>shape</sub> 에 넣어, 전체 <b>모양</b>의 일치를 학습한다. 상관 손실은 <b>닫힌 해</b>가 없어 <b>gradient</b> 로 학습하는 model 이 필요하다.</td><td align="center">2022</td><td align="center">

[[16](#ref-16)]

</td></tr>
<tr><td align="center">3</td><td align="center">합 = 0 제약 손실: 합 = 0 penalty 를 더한 multi-output Ridge (Huber)</td><td align="center">loss function, multi-output Ridge, Huber, 합 = 0 penalty</td><td align="center">편차는 정의상 13 개의 <b>합이 0</b> 이므로, 예측의 합을 0 으로 당기는 <b>벌점</b> L<sub>sum</sub> 을 더해 이 관계를 지킨다. 기존 model 은 y 마다 <b>Huber 가중</b>이 달라 합 = 0 이 깨질 수 있어, 벌점 항 하나만 더한다.</td><td align="center">2019</td><td align="center">

[[17](#ref-17)]

</td></tr>
<tr><td align="center">4</td><td align="center">측정 위치 graph 기반 예측 (보강): GCN (Graph Convolutional Network) (AI)</td><td align="center">GCN</td><td align="center">13 개 위치를 이웃 <b>graph</b> 로 이어 예측하면, 이웃 정보가 <b>전달</b>되어 예측이 이웃과 어긋나지 않는다. 측정 위치의 <b>배치</b>를 graph 연결로 직접 넣는다. 49 점 두께 VM 에서 graph model 의 오차가 가장 작았고, 이웃 정의는 측정 <b>배치</b>와 맞춰야 한다.</td><td align="center">2017 / 미확인 (보강분)</td><td align="center">

[[18](#ref-18)] [[11](#ref-11)]

</td></tr>
<tr><td align="center">5</td><td align="center">출력 연쇄 예측: Regressor chain (Ridge)</td><td align="center">regressor chain, Ridge</td><td align="center">앞 위치의 <b>예측값</b>을 다음 위치의 <b>입력</b>으로 넣어, y 사이 관계를 학습한다. 기존 위치별 <b>Ridge</b> 를 그대로 쓰고 <b>입력</b>만 늘린다.</td><td align="center">2016</td><td align="center">

[[19](#ref-19)]

</td></tr>
</table>

- Method 끝의 (AI), (ML), (ST) 는 후보의 계열 표시이다.
- Method 의 (신규) 는 새로 추가한 후보, (보강) 은 출처를 더한 후보이다.
- S4-3 의 출처 [[17](#ref-17)] 은 같은 방법이 아니라 합 제약을 지키는 예측 (forecast reconciliation) 이라는 같은 개념의 문헌이다.
- Year 의 "미확인" 은 SSRN preprint [[11](#ref-11)] 의 게시 연도를 확인하지 못한 것이다.

## References

<a id="ref-1"></a>
[1] Hinton, G. E., & Salakhutdinov, R. R. (2006). [Reducing the Dimensionality of Data with Neural Networks](https://doi.org/10.1126/science.1127647). *Science*, 313(5786), 504–507.<br>
<a id="ref-2"></a>
[2] Almon, S. (1965). The Distributed Lag Between Capital Appropriations and Expenditures. *Econometrica*, 33(1), 178–196.<br>
<a id="ref-3"></a>
[3] [IEEE Xplore document 10692635](https://ieeexplore.ieee.org/document/10692635/) (2024).<br>
<a id="ref-4"></a>
[4] Han, T., Lee, S. K., Ko, H., et al. (2026). [Graph Attention-Based Virtual Metrology for Film Deposition Processes in Semiconductor Manufacturing](https://arxiv.org/abs/2606.00923). arXiv:2606.00923.<br>
<a id="ref-5"></a>
[5] Box, G. E. P., & Jenkins, G. M. (1970). *Time Series Analysis: Forecasting and Control*. Holden-Day.<br>
<a id="ref-6"></a>
[6] Arjovsky, M., Bottou, L., Gulrajani, I., & Lopez-Paz, D. (2019). [Invariant Risk Minimization](https://arxiv.org/abs/1907.02893). arXiv:1907.02893.<br>
<a id="ref-7"></a>
[7] Klinkenberg, R. (2004). [Learning Drifting Concepts: Example Selection vs. Example Weighting](https://doi.org/10.3233/IDA-2004-8305). *Intelligent Data Analysis*, 8(3), 281–300.<br>
<a id="ref-8"></a>
[8] Shimodaira, H. (2000). [Improving Predictive Inference under Covariate Shift by Weighting the Log-Likelihood Function](https://doi.org/10.1016/S0378-3758(00)00115-4). *Journal of Statistical Planning and Inference*, 90(2), 227–244.<br>
<a id="ref-9"></a>
[9] [IEEE Xplore document 11409696](https://ieeexplore.ieee.org/abstract/document/11409696/) (2025).<br>
<a id="ref-10"></a>
[10] Wold, S., Sjöström, M., & Eriksson, L. (2001). [PLS-regression: a Basic Tool of Chemometrics](https://doi.org/10.1016/S0169-7439(01)00155-1). *Chemometrics and Intelligent Laboratory Systems*, 58(2), 109–130.<br>
<a id="ref-11"></a>
[11] [SSRN abstract 7619899](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7619899). SSRN preprint.<br>
<a id="ref-12"></a>
[12] Noll, R. J. (1976). [Zernike Polynomials and Atmospheric Turbulence](https://doi.org/10.1364/JOSA.66.000207). *Journal of the Optical Society of America*, 66(3), 207–211.<br>
<a id="ref-13"></a>
[13] Kim, H., Lee, M., Jeon, S. H., et al. (2026). [Wafer-Level Etch Spatial Profiling for Process Monitoring from Time-Series with Time-LLM](https://arxiv.org/abs/2603.23576). arXiv:2603.23576.<br>
<a id="ref-14"></a>
[14] Zhang, L., Wang, K., & Chen, N. (2016). [Monitoring Wafers' Geometric Quality Using an Additive Gaussian Process Model](https://doi.org/10.1080/0740817X.2015.1027455). *IIE Transactions*, 48(1), 1–15.<br>
<a id="ref-15"></a>
[15] Mathieu, M., Couprie, C., & LeCun, Y. (2016). [Deep Multi-Scale Video Prediction beyond Mean Square Error](https://arxiv.org/abs/1511.05440). ICLR 2016.<br>
<a id="ref-16"></a>
[16] Chen, C., Yang, X., Huang, R., et al. (2022). [Fine-grained Correlation Loss for Regression](https://arxiv.org/abs/2207.00347). arXiv:2207.00347.<br>
<a id="ref-17"></a>
[17] Wickramasuriya, S. L., Athanasopoulos, G., & Hyndman, R. J. (2019). [Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization](https://doi.org/10.1080/01621459.2018.1448825). *Journal of the American Statistical Association*, 114(526), 804–819.<br>
<a id="ref-18"></a>
[18] Kipf, T. N., & Welling, M. (2017). [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907). ICLR 2017.<br>
<a id="ref-19"></a>
[19] Spyromitros-Xioufis, E., Tsoumakas, G., Groves, W., & Vlahavas, I. (2016). [Multi-Target Regression via Input Space Expansion: Treating Targets as Inputs](https://doi.org/10.1007/s10994-016-5546-z). *Machine Learning*, 104(1), 55–98.

---

## Appendix A. Terminology

- **Additive GP (Additive Gaussian Process)**: 여러 Gaussian process 성분을 더해 하나의 함수를 표현하는 model 이다.
- **Autoencoder**: 입력을 작은 잠재 벡터로 압축한 뒤 다시 입력으로 복원하도록 학습하는 신경망이다.
- **covariate shift (공변량 이동)**: 입력과 출력의 관계는 그대로이고 입력 분포만 학습 때와 달라지는 현상이다.
- **density ratio (밀도비)**: 기준 분포의 확률밀도를 학습 분포의 확률밀도로 나눈 값이다.
- **detrending**: 시계열에서 시간 추세 성분을 빼는 변환이다.
- **distributed lag (분산 시차)**: 현재 출력을 현재와 과거 여러 시점의 입력의 가중합으로 설명하는 회귀 구조이다.
- **forecast reconciliation**: 따로 낸 예측값들이 합 제약 같은 구조 관계를 지키도록 조정하는 방법이다.
- **GCN (Graph Convolutional Network)**: 노드의 feature 를 graph 의 이웃 노드와 섞어 갱신하는 신경망이다.
- **GMRF (Gaussian Markov Random Field)**: graph 의 이웃 관계로 조건부 독립을 정한 다변량 정규분포이다.
- **graph attention**: 이웃 노드의 정보를 섞을 때 이웃마다 학습한 가중을 주는 graph 신경망 연산이다.
- **Huber loss**: 오차가 문턱값보다 작으면 제곱 오차, 크면 절대 오차로 계산하는 손실이다.
- **Importance weighting**: 학습 샘플마다 밀도비를 가중으로 주어 학습하는 공변량 이동 보정 방법이다.
- **IRM (Invariant Risk Minimization)**: 여러 환경에서 같은 계수가 최적이 되도록 벌점을 더해 학습하는 방법이다.
- **MLP (Multi-Layer Perceptron)**: fully connected layer 를 여러 층 쌓은 신경망이다.
- **non-stationarity**: 시계열의 평균이나 분산 같은 분포 특성이 시간에 따라 바뀌는 성질이다.
- **PCA (Principal Component Analysis)**: 상관이 있는 여러 변수를 분산이 큰 순서의 서로 상관없는 score 몇 개로 줄이는 방법이다.
- **PLS (Partial Least Squares)**: 입력 변수와 출력 변수의 공분산이 최대가 되는 score 를 뽑아 그 score 로 출력을 예측하는 회귀 방법이다.
- **PM (Preventive Maintenance)**: 장비를 정해진 주기에 점검하고 부품을 교체하는 예방 정비이다.
- **preprint**: 동료 심사를 거쳐 게재되기 전에 공개한 논문이다.
- **PVD (Physical Vapor Deposition)**: target 물질을 물리적으로 떼어 wafer 위에 막을 쌓는 증착 공정이다.
- **Regressor chain**: 앞 출력의 예측값을 다음 출력 model 의 입력에 더해 차례로 예측하는 multi-output 회귀 방법이다.
- **Ridge**: 계수의 제곱합에 벌점을 주는 선형 회귀이다.
- **R² score**: 1 에서 잔차 제곱합을 전체 제곱합으로 나눈 값을 뺀 회귀 성능 지표이다.
- **SNR (Signal-to-Noise Ratio)**: 신호 성분의 크기를 잡음 성분의 크기로 나눈 비이다.
- **Time-LLM**: 시계열을 대형 언어 model 의 입력 형식으로 바꾸어 예측하는 방법이다.
- **VM (Virtual Metrology)**: 계측 대신 공정·장비 데이터로 계측값을 예측하는 방법이다.
- **Zernike polynomial**: 원판 위에서 서로 직교하는 다항식 기저이다.
