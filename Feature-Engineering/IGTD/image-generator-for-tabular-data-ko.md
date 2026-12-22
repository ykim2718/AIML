# Image Generator for Tabular Data
Version 5 | Created: 2026-12-22 | Updated: 2026-12-22 11:35 CST<br>
총 910 줄 | 읽기 약 60 분 | 이해 약 3 시간 (이공계 학부 4학년 기준)

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Notation](#3-notation)
- [4. Assumptions](#4-assumptions)
- [5. Taxonomy and its Hierarchy](#5-taxonomy-and-its-hierarchy)
    - [5.1 Comparison](#51-comparison)
- [6. Principle](#6-principle)
    - [6.1 Distance Ranking](#61-distance-ranking)
    - [6.2 Rank Error](#62-rank-error)
    - [6.3 Feature Swapping](#63-feature-swapping)
    - [6.4 Image Generation](#64-image-generation)
- [7. Worked Example](#7-worked-example)
    - [7.1 Four Features](#71-four-features)
    - [7.2 Nine Features](#72-nine-features)
- [8. Application](#8-application)
    - [8.1 Distance Selection](#81-distance-selection)
    - [8.2 Image Size](#82-image-size)
    - [8.3 Evaluation](#83-evaluation)
    - [8.4 Data Leakage](#84-data-leakage)
    - [8.5 Virtual Metrology](#85-virtual-metrology)
    - [8.6 Ablation Study](#86-ablation-study)
    - [8.7 Limitations](#87-limitations)
- [9. Implementation](#9-implementation)
- [10. Further Work](#10-further-work)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
    - [A.1 Glossary](#a1-glossary)
    - [A.2 Abbreviations](#a2-abbreviations)
    - [A.3 Symbol Pronunciation](#a3-symbol-pronunciation)
- [Appendix B. Derivation](#appendix-b-derivation)
    - [B.1 QAP](#b1-qap)
    - [B.2 Spearman Correlation](#b2-spearman-correlation)
- [Appendix C. Public Implementations](#appendix-c-public-implementations)
    - [C.1 Official IGTD](#c1-official-igtd)
    - [C.2 TINTOlib](#c2-tintolib)
    - [C.3 Related Repositories](#c3-related-repositories)
    - [C.4 Comparison](#c4-comparison)

## 1. Purpose

**Problem Statement**:

- CNN 은 이웃한 pixel 을 kernel 로 묶어 학습하지만, tabular data 에서 이웃한 열은 서로 관련된다는 보장이 없다.

**Goal**:

1. IGTD 가 feature 를 pixel 에 배치하는 원리를 식과 숫자 예제로 재현한다.
2. IGTD 가 보장하는 것과 보장하지 않는 것을 가린다.
3. 자기 data 에 IGTD 를 적용할 때 거리, image 크기, 평가 지표, data 분할을 정한다.
4. 강의 slide 를 만든다.

**Non-Goal**:

- CNN 의 layer 구성과 hyperparameter 탐색은 다루지 않는다.
- IGTD 와 다른 방법의 예측 성능을 실험으로 비교하지 않는다.

## 2. Summary

1. IGTD 는 feature 거리의 순위와 pixel 거리의 순위가 맞도록 feature 의 위치를 맞바꾸어 배열 하나를 정한다 ([꼭지 6](#6-principle)).
    - Feature 4 개의 예제에서 rank error 는 12 에서 최솟값 4 로 줄어든다 ([7.1](#71-four-features)).
2. IGTD 는 feature 값을 잃지 않지만, 전역 최적 배열과 예측 성능의 향상은 보장하지 않는다 ([6.4](#64-image-generation), [7.2](#72-nine-features), [8.3](#83-evaluation)).
    - IGTD 는 같은 pattern 이 image 의 다른 위치에서 같은 뜻을 갖는 것도 보장하지 않는다 ([8.7](#87-limitations)).
3. 거리는 validation 점수로 고르고, image 크기는 pixel 의 수가 feature 의 수와 같은 정사각형에 가까운 격자로 두고, 배열은 training set 에서만 정하며, rank error 와 예측 지표를 따로 평가한다 ([꼭지 8](#8-application)).
4. 강의에 쓸 IGTD 의 원리, 숫자 예제, 적용 방법은 [강의 slide](https://ykim2718.github.io/AIML/Feature-Engineering/IGTD/IGTD_Lecture_Slides.html) 에 있다.

## 3. Notation

Table 1. Symbols

| Symbol | Size | Meaning |
| :---: | :---: | :---: |
| $M$ | scalar | sample 의 개수 |
| $N$ | scalar | feature 의 개수 |
| $K$ | scalar | feature 쌍의 개수, $N(N-1)/2$ |
| $H$, $W$ | scalar | image 의 세로와 가로 pixel 수 |
| $\mathbf{X}$ | $\mathbb{R}^{M \times N}$ | 행이 sample, 열이 feature 인 data |
| $\mathbf{x}_m$ | $\mathbb{R}^{N}$ | $m$ 번째 sample 의 열 vector |
| $\mathbf{x}_{:,i}$ | $\mathbb{R}^{M}$ | $i$ 번째 feature 의 열 vector |
| $\mathbf{D}^{F}$ | $\mathbb{R}^{N \times N}$ | feature 거리 행렬 |
| $\mathbf{D}^{P}$ | $\mathbb{R}^{N \times N}$ | pixel 거리 행렬 |
| $\mathbf{R}$ | $\mathbb{R}^{N \times N}$ | feature 거리의 순위 행렬 |
| $\mathbf{Q}$ | $\mathbb{R}^{N \times N}$ | pixel 거리의 순위 행렬 |
| $\mathbf{P}$ | $\{0, 1\}^{N \times N}$ | feature 를 pixel 순서로 옮기는 permutation matrix |
| $\mathcal{P}_N$ | 원소 $N!$ 개 | $N \times N$ permutation matrix 전체의 집합 |
| $\mathbf{P}^{\ast}$ | $\{0, 1\}^{N \times N}$ | 탐색으로 정한 배열 |
| $E_1$, $E_2$ | scalar | L1 rank error 와 squared L2 rank error |
| $\mathbf{I}_m$ | $\mathbb{R}^{H \times W}$ | $m$ 번째 sample 의 image |
| $f_{\theta}$ | 출력 scalar | parameter 가 $\theta$ 인 CNN |
| $y$ | scalar | target |

기호를 읽는 법은 [A.3](#a3-symbol-pronunciation) 에 있다.

## 4. Assumptions

- Feature 의 수와 pixel 의 수가 같다 ($N = HW$). Feature 하나는 pixel 하나에만 놓인다.
- 배열 하나를 모든 sample 에 똑같이 적용한다.
- 결측값은 거리를 계산하기 전에 채운다. 값이 일정한 feature 는 상관계수가 정의되지 않으므로, 상관 거리를 쓰면 미리 뺀다.
- 거리가 같은 쌍에는 평균 순위를 준다. Pixel 격자에는 거리가 같은 쌍이 많아, 이 처리에 따라 rank error 의 값이 달라진다.
- 숫자 예제의 거리는 가상의 값이며, 실제 data 의 측정 결과가 아니다.

## 5. Taxonomy and its Hierarchy

IGTD 의 설정은 네 축으로 나뉜다. 배열은 feature 거리와 pixel 거리의 차이를 error 로 재고 그 error 를 탐색으로 줄여 정하므로, 정할 것은 feature 거리, pixel 거리, error, 탐색의 넷이다. 이 분류는 이 문서의 자체 제안이며, 문헌 근거는 없다.

네 축은 아래 Fig 1 이다.

```text
Axes of an IGTD configuration
|
+-- Feature distance ... Euclidean | Pearson | Spearman | ...
|
+-- Pixel distance ..... Euclidean | Manhattan
|
+-- Rank error ......... L1 | squared L2
|
+-- Search ............. least recently considered feature | best pair
```

<a id="fig-1"></a>Fig 1. Taxonomy axes

네 축은 서로 독립이어서, 한 축의 값을 바꾸어도 다른 축은 그대로 쓸 수 있다.

Tabular data 를 image 로 바꾸는 방법에서 IGTD 의 계층은 아래 Fig 2 이다.

```text
Tabular-to-image methods
|
+-- Projection .... DeepInsight ... 2D coordinates, pixels may collide
|
+-- Metric ........ REFINED ....... distance values kept, one feature per pixel
|
+-- Ordinal ....... IGTD .......... distance order kept, one feature per pixel
```

<a id="fig-2"></a>Fig 2. Method hierarchy

세 갈래는 맞추려는 대상이 다르다. DeepInsight 는 비선형 projection 의 좌표를 쓰고, REFINED 는 거리의 값을, IGTD 는 거리의 순서만 맞춘다. 순서만 맞추면 값의 차이는 반영되지 않지만, feature 거리와 pixel 거리의 단위나 분포가 달라도 두 거리를 비교할 수 있다.

### 5.1 Comparison

Table 2. Tabular-to-image methods

| Aspect | DeepInsight | REFINED | IGTD |
| :---: | :---: | :---: | :---: |
| Core method | 비선형 projection | 거리를 보존하는 배치 | 거리 순위의 일치 |
| Optimization | t-SNE 또는 kernel PCA | Bayesian MDS 와 hill climbing | Feature 맞바꾸기 |
| Pixel collision | 생길 수 있음 | 없음 | 없음 |
| Uses target | No | No | No |
| Global optimum | 보장 없음 | 보장 없음 | 보장 없음 |

세 방법의 출처는 IGTD [[1](#ref-1)], DeepInsight [[2](#ref-2)], REFINED [[3](#ref-3)] 이다. 세 방법 모두 $y$ 를 쓰지 않으므로, 어느 방법이 예측에 유리한지는 validation 점수로 정한다.

## 6. Principle

IGTD 는 두 거리의 순위를 구하고, 순위의 차이를 줄이는 배열을 찾고, 그 배열로 image 를 만든다 [[1](#ref-1)]. 전체 흐름은 아래 Fig 3 이다.

```text
Training data X                         Pixel grid H x W
      |                                       |
Feature distance D^F                    Pixel distance D^P
      |                                       |
Feature rank R                          Pixel rank Q
      |                                       |
      +-------------------+-------------------+
                          |
             Minimize the rank difference
              by swapping two features
                          |
                 Fixed arrangement P*
                          |
      Images of training, validation and test data
                          |
                         CNN
```

<a id="fig-3"></a>Fig 3. IGTD workflow

Training data 는 $\mathbf{P}^{\ast}$ 를 정하는 데 쓰고, validation data 와 test data 에는 정해진 $\mathbf{P}^{\ast}$ 를 적용만 한다.

### 6.1 Distance Ranking

#### What

Feature 쌍의 거리와 pixel 쌍의 거리를 각각 순위로 바꾼다. 순위만 쓰므로 두 거리의 단위가 달라도 된다.

#### How

Feature 거리의 두 예는 아래의 Euclidean 거리와 상관 거리이다. $r_{ij}$ 는 feature $i$ 와 $j$ 의 Pearson 상관계수이다.

```math
D^{F}_{ij} = \sqrt{\sum_{m=1}^{M} (x_{mi} - x_{mj})^2} \hspace{19em} (1)
```

```math
D^{F}_{ij} = 1 - r_{ij} \hspace{19em} (2)
```

Pixel 거리의 식은 아래이다. $\mathbf{p}_i = (r_i, c_i)$ 는 $i$ 번째 pixel 의 행 번호와 열 번호이다.

```math
D^{P}_{ij} = \sqrt{(r_i - r_j)^2 + (c_i - c_j)^2} \hspace{19em} (3)
```

1. 식 (1) 이나 식 (2) 로 feature 거리를 구한다.
2. 식 (3) 으로 pixel 거리를 구한다.
3. Feature 쌍 $K$ 개에 거리가 작은 것부터 순위 $R_{ij}$ 를 매긴다. Pixel 쌍 $K$ 개에도 같은 방법으로 순위 $Q_{ij}$ 를 매긴다. 대각 원소는 0 으로 둔다.

#### Interpretation

순위가 작은 쌍은 고른 거리에서 가까운 쌍이다. 거리를 엄격하게 증가하는 함수로 바꾸어도 순위는 그대로이다. 반면 feature 의 scale 을 바꾸면 식 (1) 의 거리 순서가 바뀔 수 있어 순위도 달라진다.

Feature 를 평균 0, 표준편차 1 로 표준화하면 식 (1) 과 식 (2) 의 순위는 같다. 표준화한 두 feature 의 Euclidean 거리는 아래 식이며, $1 - r_{ij}$ 가 커질수록 커진다.

```math
D^{F}_{ij} = \sqrt{2M(1 - r_{ij})} \hspace{19em} (4)
```

### 6.2 Rank Error

#### What

Rank error 는 배열 하나에서 feature 순위와 pixel 순위가 얼마나 다른지를 잰 값이다.

#### How

Feature 를 $\mathbf{P}$ 로 옮기면 순위 행렬은 행과 열이 함께 바뀌어 $\mathbf{R}' = \mathbf{P}\mathbf{R}\mathbf{P}^{\top}$ 가 된다. 두 rank error 는 아래이다.

```math
E_1(\mathbf{P}) = \sum_{i \lt j} |R'_{ij} - Q_{ij}| \hspace{19em} (5)
```

```math
E_2(\mathbf{P}) = \sum_{i \lt j} (R'_{ij} - Q_{ij})^2 \hspace{19em} (6)
```

구하려는 배열은 rank error 가 가장 작은 배열이다. $E$ 는 $E_1$ 과 $E_2$ 가운데 고른 하나이다.

```math
\mathbf{P}^{\ast} = \mathrm{arg\,min}_{\mathbf{P} \in \mathcal{P}_N} E(\mathbf{P}) \hspace{19em} (7)
```

#### Interpretation

$E_2$ 는 차이를 제곱하므로 큰 순위 차이를 $E_1$ 보다 무겁게 본다. 최솟값이 0 이라는 보장은 없다. $\mathbf{R}$ 과 $\mathbf{Q}$ 에서 거리가 같은 쌍의 구성이 다르면 어느 배열에서도 0 이 되지 않는다.

$E_2$ 를 최소화하는 것은 QAP 이고, 두 순위의 Spearman 상관계수를 최대화하는 것과 같다. 유도는 [Appendix B](#appendix-b-derivation) 에 있다. QAP 는 NP-hard 이고 근사해를 구하는 문제도 어렵다고 알려져 있어 [[4](#ref-4)], IGTD 는 탐색으로 해를 구한다.

### 6.3 Feature Swapping

#### What

두 feature 의 위치를 맞바꾸는 일을 되풀이하여 rank error 를 줄이는 local search 이다. 배열은 $N!$ 개이므로 모두 비교할 수 없다. $N = 25$ 이면 약 $1.55 \times 10^{25}$ 개이다.

#### How

맞바꾸기의 효과는 아래 식의 변화량이다. $\mathbf{S}_{ab}$ 는 pixel $a$ 와 $b$ 의 feature 를 맞바꾸는 permutation matrix 이다.

```math
\Delta E_{ab} = E(\mathbf{S}_{ab}\mathbf{P}) - E(\mathbf{P}) \hspace{19em} (8)
```

1. 초기 배열을 정하고 rank error 를 구한다.
2. 가장 오래 검토하지 않은 feature 하나를 고른다.
3. 그 feature 를 다른 모든 feature 와 맞바꾼 $\Delta E_{ab}$ 를 구하고, 가장 작은 쌍을 고른다.
4. Rank error 의 감소율 $-\Delta E_{ab} / E(\mathbf{P})$ 가 $t_{\mathrm{swap}}$ 보다 크면 맞바꾸고, 두 feature 를 모두 검토한 것으로 기록한다. 아니면 고른 feature 만 기록한다.
5. 최근 $S_{\mathrm{con}}$ 번 반복의 감소율이 $t_{\mathrm{con}}$ 보다 작거나 반복이 $S_{\mathrm{max}}$ 번이면 멈추고, 그동안 rank error 가 가장 작았던 배열을 $\mathbf{P}^{\ast}$ 로 정한다. 아니면 2 로 돌아간다.

원 논문의 실험 설정은 아래 Table 3 이다 [[1](#ref-1)].

Table 3. Settings in the original paper

| Parameter | Value |
| :---: | :---: |
| Image size | 50 × 50 ($N = 2500$) |
| $S_{\mathrm{max}}$ | 30,000 |
| $S_{\mathrm{con}}$ | 500 |
| $t_{\mathrm{con}}$ | $10^{-6}$ |
| $t_{\mathrm{swap}}$ | 0 |
| Feature distance | Euclidean |
| Rank error | L1 |

이 값은 한 실험의 설정이며, 다른 data 의 최적값이라는 뜻은 없다.

계산량은 아래 Table 4 이다. $S$ 는 반복 횟수이다.

Table 4. Computational cost

| Operation | Cost |
| :---: | :---: |
| Feature distance | $O(MN^2)$ |
| Pixel distance | $O(N^2)$ |
| Ranking | $O(N^2 \log N)$ |
| One swap candidate | $O(N)$ |
| One iteration, $N - 1$ candidates | $O(N^2)$ |
| $S$ iterations | $O(SN^2)$ |
| Memory | $O(MN + N^2)$ |

두 feature 를 맞바꾸면 그 두 feature 가 든 쌍의 순위 차이만 바뀌므로, 한 후보는 $O(N)$ 으로 계산한다. 후보마다 식 (5) 를 처음부터 계산하면 한 반복이 $O(N^3)$ 이 된다.

#### Interpretation

$t_{\mathrm{swap}}$ 이 0 이상이면 탐색은 rank error 를 늘리지 않는다. 음수로 두면 rank error 가 커지는 맞바꾸기도 허용하여 local optimum 을 벗어날 수 있다. 멈춘 배열은 local optimum 일 수 있고, 전역 최적이라는 보장은 없다. 초기 배열을 여러 개 두고 rank error 가 가장 작은 결과를 고르면 이 위험이 줄어든다.

### 6.4 Image Generation

#### What

정해진 $\mathbf{P}^{\ast}$ 로 sample 마다 image 를 만든다. Pixel 의 밝기는 그 sample 의 feature 값이다.

#### How

```math
\mathbf{I}_m = \mathrm{reshape}_{H,W}(\mathbf{P}^{\ast}\mathbf{x}_m) \hspace{19em} (9)
```

#### Interpretation

모든 image 에서 같은 pixel 은 같은 feature 이다. 값을 반올림하거나 양자화하지 않으면 아래 식으로 원래 값을 되찾으므로, 정보의 손실은 없다. $\mathrm{vec}$ 는 image 를 행 순서로 펼친 vector 이다.

```math
\mathbf{x}_m = (\mathbf{P}^{\ast})^{\top} \mathrm{vec}(\mathbf{I}_m) \hspace{19em} (10)
```

## 7. Worked Example

두 예제는 모두 [src/igtd.py](src/igtd.py) 와 같은 식으로 검산했다. 같은 예제에서 feature 의 위치를 직접 바꾸어 보는 실습은 [강의 slide](https://ykim2718.github.io/AIML/Feature-Engineering/IGTD/IGTD_Lecture_Slides.html) 의 16 쪽과 24 쪽에 있다.

### 7.1 Four Features

Feature A, B, C, D 의 거리를 A–B 와 C–D 는 1, A–C 와 B–D 는 3, A–D 와 B–C 는 4 로 둔다. 2 × 2 격자에서 pixel 거리는 이웃한 4 쌍이 1, 대각선 2 쌍이 $\sqrt{2}$ 이다. 순위는 아래 Table 5 이다.

Table 5. Average ranks of six pairs

| Side | Pairs | Distance | Average rank |
| :---: | :---: | :---: | :---: |
| Feature | A–B, C–D | 1 | 1.5 |
| Feature | A–C, B–D | 3 | 3.5 |
| Feature | A–D, B–C | 4 | 5.5 |
| Pixel | 이웃한 4 쌍 | 1 | 2.5 |
| Pixel | 대각선 2 쌍 | $\sqrt{2}$ | 5.5 |

Pixel 을 행 순서로 읽은 배열이 A, D, B, C 이면 $E_1$ 은 아래이다. 항의 차례는 A–D, A–B, A–C, B–D, C–D, B–C 이다.

```math
E_1 = |5.5 - 2.5| + |1.5 - 2.5| + |3.5 - 5.5| + |3.5 - 5.5| + |1.5 - 2.5| + |5.5 - 2.5| = 12 \hspace{3em} (11)
```

배열이 A, B, C, D 이면 거리가 가장 먼 A–D 와 B–C 가 대각선에 놓인다. 항의 차례는 A–B, A–C, A–D, B–C, B–D, C–D 이다.

```math
E_1 = |1.5 - 2.5| + |3.5 - 2.5| + |5.5 - 5.5| + |5.5 - 5.5| + |3.5 - 2.5| + |1.5 - 2.5| = 4 \hspace{3em} (12)
```

두 배열을 비교하면 아래 Table 6 이다.

Table 6. Rank error before and after

| Arrangement | $E_1$ | $E_2$ | Spearman correlation |
| :---: | :---: | :---: | :---: |
| A, D, B, C | 12 | 28 | 0 |
| A, B, C, D | 4 | 4 | 0.866 |

$E_1$ 의 감소율은 $1 - 4/12 = 66.7$ % 이다. 배열 24 개를 모두 계산하면 $E_1$ 과 $E_2$ 의 최솟값은 모두 4 이고, 8 개의 배열이 이 값을 갖는다. 이 8 개는 정사각 격자를 돌리거나 뒤집은 배열이다. 감소율은 순위의 차이에 대한 값이며, 예측 오차의 감소율이 아니다.

### 7.2 Nine Features

Feature 9 개를 세 묶음 (A–C, D–F, G–I) 으로 두고 3 × 3 격자에 배치한다. Sample 은 2 개이고, feature 의 값은 아래 Table 7 이다.

Table 7. Values of nine features

| Sample | A | B | C | D | E | F | G | H | I |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $x_{1i}$ | 0.00 | 0.12 | 0.30 | 3.00 | 3.20 | 3.30 | 6.00 | 6.20 | 6.40 |
| $x_{2i}$ | 0.00 | 0.25 | 0.50 | 0.00 | 0.20 | 0.40 | 0.00 | 0.15 | 0.40 |

식 (1) 의 Euclidean 거리는 아래이다. 행과 열의 차례는 A 부터 I 까지이며, 소수 셋째 자리에서 반올림했다.

```math
\mathbf{D}^{F} = \begin{bmatrix}
0 & 0.28 & 0.58 & 3.00 & 3.21 & 3.32 & 6.00 & 6.20 & 6.41 \\
0.28 & 0 & 0.31 & 2.89 & 3.08 & 3.18 & 5.89 & 6.08 & 6.28 \\
0.58 & 0.31 & 0 & 2.75 & 2.92 & 3.00 & 5.72 & 5.91 & 6.10 \\
3.00 & 2.89 & 2.75 & 0 & 0.28 & 0.50 & 3.00 & 3.20 & 3.42 \\
3.21 & 3.08 & 2.92 & 0.28 & 0 & 0.22 & 2.81 & 3.00 & 3.21 \\
3.32 & 3.18 & 3.00 & 0.50 & 0.22 & 0 & 2.73 & 2.91 & 3.10 \\
6.00 & 5.89 & 5.72 & 3.00 & 2.81 & 2.73 & 0 & 0.25 & 0.57 \\
6.20 & 6.08 & 5.91 & 3.20 & 3.00 & 2.91 & 0.25 & 0 & 0.32 \\
6.41 & 6.28 & 6.10 & 3.42 & 3.21 & 3.10 & 0.57 & 0.32 & 0
\end{bmatrix} \hspace{5em} (13)
```

반올림하기 전의 거리로 36 쌍에 매긴 순위는 아래이다.

```math
\mathbf{R} = \begin{bmatrix}
0 & 3 & 9 & 16.5 & 24.5 & 26 & 31 & 34 & 36 \\
3 & 0 & 5 & 13 & 20 & 22 & 29 & 32 & 35 \\
9 & 5 & 0 & 11 & 15 & 19 & 28 & 30 & 33 \\
16.5 & 13 & 11 & 0 & 4 & 7 & 16.5 & 23 & 27 \\
24.5 & 20 & 15 & 4 & 0 & 1 & 12 & 18 & 24.5 \\
26 & 22 & 19 & 7 & 1 & 0 & 10 & 14 & 21 \\
31 & 29 & 28 & 16.5 & 12 & 10 & 0 & 2 & 8 \\
34 & 32 & 30 & 23 & 18 & 14 & 2 & 0 & 6 \\
36 & 35 & 33 & 27 & 24.5 & 21 & 8 & 6 & 0
\end{bmatrix} \hspace{5em} (14)
```

3 × 3 격자의 pixel 36 쌍의 순위는 아래 Table 8 이다.

Table 8. Average ranks of 36 pixel pairs

| Distance | Pairs | Average rank |
| :---: | :---: | :---: |
| 1 | 12 | 6.5 |
| $\sqrt{2}$ | 8 | 16.5 |
| 2 | 6 | 23.5 |
| $\sqrt{5}$ | 8 | 30.5 |
| $\sqrt{8}$ | 2 | 35.5 |

배열을 행 순서로 읽으면 초기 배열은 A, E, H, F, C, G, I, D, B 이고, 탐색이 멈춘 배열은 H, G, I, F, D, B, E, C, A 이다. 식 (14) 와 Table 8 의 순위를 식 (5) 에 넣으면 $E_1$ 은 초기 배열에서 467, 멈춘 배열에서 249 이다. 두 배열과 탐색 과정은 아래 Fig 4 이다.

<img src="image-generator-for-tabular-data-ko_fig/fig4.svg" width="800" style="max-width: 100%;" alt="Fig 4">

<a id="fig-4"></a>Fig 4. Local search on nine features

- (a) 초기 배열이다. 색은 묶음이며, 같은 묶음의 feature 가 흩어져 있다.
- (b) 탐색이 멈춘 배열이다. 같은 묶음의 feature 가 이웃한 pixel 에 모여 있다.
- (c) 반복마다의 $E_1$ 이다. 467 에서 249 로 줄어든다. Feature 9 개를 한 번씩 더 검토해도 줄지 않아 탐색을 멈췄다. 빨간 점선은 배열 362,880 개를 모두 계산한 최솟값 244 이다.

탐색은 전역 최솟값보다 5 만큼 큰 local optimum 에서 멈췄다. 무작위 초기 배열 1,000 개에서 같은 탐색을 되풀이하면 26.9 % 가 244 에 이르고, 나머지도 249 를 넘지 않는다. 이 비율은 이 예제의 값이며, feature 가 많은 data 에는 적용되지 않는다.

그림과 숫자는 아래 명령으로 다시 얻는다. `numpy`, `scipy`, `matplotlib` 이 필요하다.

```bash
python3 src/igtd_worked_example.py --output-folder image-generator-for-tabular-data-ko_fig
```

## 8. Application

### 8.1 Distance Selection

Feature 거리는 어떤 관계를 가깝다고 볼지를 정하며, validation 점수로 고른다. 후보는 아래 Table 9 이다.

Table 9. Feature distances

<table>
  <tr>
    <th align="center">Relationship</th>
    <th align="center">Distance</th>
    <th align="center">Definition</th>
    <th align="center">Close features</th>
  </tr>
  <tr>
    <td align="center" rowspan="2">Value</td>
    <td align="center">Euclidean</td>
    <td align="center">차이 제곱합의 제곱근</td>
    <td align="center">값이 비슷한 feature</td>
  </tr>
  <tr>
    <td align="center">Manhattan</td>
    <td align="center">차이 절댓값의 합</td>
    <td align="center">값이 비슷한 feature, 큰 차이의 영향은 Euclidean 보다 작음</td>
  </tr>
  <tr>
    <td align="center" rowspan="3">Linear</td>
    <td align="center">Pearson</td>
    <td align="center">1 − r</td>
    <td align="center">함께 커지는 feature</td>
  </tr>
  <tr>
    <td align="center">Absolute correlation</td>
    <td align="center">1 − |r|</td>
    <td align="center">함께 커지거나 반대로 움직이는 feature</td>
  </tr>
  <tr>
    <td align="center">Cosine</td>
    <td align="center">1 − cosine similarity</td>
    <td align="center">방향이 비슷한 feature</td>
  </tr>
  <tr>
    <td align="center">Monotonic</td>
    <td align="center">Spearman</td>
    <td align="center">1 − Spearman 상관계수</td>
    <td align="center">순위가 함께 커지는 feature</td>
  </tr>
  <tr>
    <td align="center" rowspan="2">Nonlinear</td>
    <td align="center">NMI</td>
    <td align="center">1 − NMI</td>
    <td align="center">비선형 의존성이 큰 feature</td>
  </tr>
  <tr>
    <td align="center">dCor</td>
    <td align="center">1 − dCor</td>
    <td align="center">비선형 의존성이 큰 feature</td>
  </tr>
  <tr>
    <td align="center">Binary</td>
    <td align="center">Jaccard</td>
    <td align="center">1 − Jaccard index</td>
    <td align="center">함께 1 인 sample 이 많은 이진 feature</td>
  </tr>
</table>

원 IGTD 는 Euclidean 거리를 쓰며, 상관 거리를 포함한 다른 거리로 바꾼 비교 연구가 있다 [[5](#ref-5)]. 표의 모든 거리가 그 연구에서 검증된 것은 아니다. 식 (4) 에 따라 표준화한 data 에서는 Euclidean 과 Pearson 의 배열 문제가 같으므로, 둘을 따로 비교하지 않는다.

상관이 음수인 쌍은 거리에 따라 위치가 갈린다. $r = -0.9$ 이면 $1 - r = 1.9$ 로 가장 먼 쪽이고, $1 - |r| = 0.1$ 로 가까운 쪽이다. 반대로 움직이는 두 feature 를 한 kernel 에 넣으려면 $1 - |r|$ 를 쓴다.

### 8.2 Image Size

$H$ 와 $W$ 는 $HW = N$ 인 쌍 가운데 차이가 가장 작은 쌍으로 둔다. $N = 100$ 이면 10 × 10 이다. 위아래나 좌우로 맞닿은 pixel 쌍은 아래 식의 개수이며, $HW$ 가 같으면 $H + W$ 가 작을수록 많다. 이 선택은 이 문서의 자체 제안이다.

```math
H(W - 1) + W(H - 1) = 2HW - H - W \hspace{15em} (15)
```

$N$ 이 소수이거나 $H$ 와 $W$ 의 차이가 커지면, 아래 두 방법 가운데 하나로 두 수를 맞춘다.

- **Feature 선택**: $HW$ 를 $N$ 보다 작게 정하고, training set 에서 분산이 큰 feature $HW$ 개만 쓴다. 표준화하면 모든 분산이 1 이 되므로, 분산은 표준화하기 전에 구한다. 뺀 feature 의 값은 image 에 남지 않는다.
- **빈 pixel**: $HW$ 를 $N$ 보다 크게 정하고, 표준화한 data 에 값이 모두 0 인 열 $HW - N$ 개를 더한다. Feature 의 값은 모두 남는다. 빈 열과 표준화한 feature 의 Euclidean 거리는 모두 $\sqrt{M}$ 이고 빈 열끼리의 거리는 0 이므로, 빈 열은 서로 가까운 feature 로 배치된다. 상관 거리는 값이 일정한 열에서 정의되지 않으므로 쓰지 않는다.

예를 들어 $N = 97$ 이면 분산이 큰 feature 81 개를 골라 9 × 9 로 두거나, 빈 열 3 개를 더해 10 × 10 으로 둔다. 두 방법은 validation 점수로 고른다.

### 8.3 Evaluation

Rank error 와 예측 성능은 다른 양이므로 따로 평가한다. IGTD 의 배열은 $y$ 없이 식 (7) 로 정하지만, 예측에 가장 좋은 배열은 아래 식의 해이다. $\mathcal{L}$ 은 예측 loss 이다.

```math
\mathrm{arg\,min}_{\mathbf{P} \in \mathcal{P}_N} \min_{\theta} \mathcal{L}(y, f_{\theta}(\mathrm{reshape}_{H,W}(\mathbf{P}\mathbf{x}))) \hspace{12em} (16)
```

두 해가 같다는 보장은 없다. 서로 상관이 높은 두 feature 가 $y$ 와 무관할 수 있고, 서로 독립인 두 feature 의 상호작용이 예측에 중요할 수 있다.

원 논문의 약물 반응 예측에서 IGTD image 로 학습한 CNN 의 평균 $R^2$ 는 두 data 모두 비교한 방법 가운데 가장 높았으나, REFINED image 로 학습한 CNN 과의 차이는 통계적으로 유의하지 않았다 [[1](#ref-1)]. 이 결과는 그 data 의 결과이므로, 자기 data 에서는 다시 비교한다.

평가 지표는 아래 Table 10 이다.

Table 10. Evaluation metrics

| Quality | Metric | Better |
| :---: | :---: | :---: |
| Arrangement | $E_1$ 또는 $E_2$ | 작을수록 |
| Arrangement | Spearman correlation | 클수록 |
| Arrangement | $NP(k)$ | 클수록 |
| Prediction, regression | $R^2$ | 클수록 |
| Prediction, regression | RMSE | 작을수록 |
| Prediction, regression | MAE | 작을수록 |
| Prediction, classification | F1 | 클수록 |
| Prediction, classification | AUROC | 클수록 |
| Sensitivity | $S_{\mathrm{arr}}$ | 작을수록 |

$NP(k)$ 는 이웃이 얼마나 보존되었는지를 잰 값이다. $\mathcal{N}^{F}_i(k)$ 와 $\mathcal{N}^{P}_i(k)$ 는 feature $i$ 에서 가장 가까운 feature $k$ 개를 각각 feature 거리와 pixel 거리로 고른 집합이다. 거리가 같을 때 고르는 순서를 미리 정한다.

```math
NP(k) = \frac{1}{Nk} \sum_{i=1}^{N} |\mathcal{N}^{F}_i(k) \cap \mathcal{N}^{P}_i(k)| \hspace{15em} (17)
```

$S_{\mathrm{arr}}$ 는 초기 배열 $B$ 개로 배열 탐색과 CNN 학습을 되풀이하여 얻은 $R^2_1, \ldots, R^2_B$ 의 표준편차이다.

```math
S_{\mathrm{arr}} = \mathrm{std}(R^2_1, \ldots, R^2_B) \hspace{19em} (18)
```

### 8.4 Data Leakage

배열은 training set 에서만 정한다. IGTD 는 $y$ 를 쓰지 않지만, 전체 data 로 거리를 구하면 test set 의 분포가 배열에 들어간다.

1. Data 를 training, validation, test 로 나눈다.
2. Training set 으로 scaler 를 fit 하고, 변환한 training set 으로 $\mathbf{P}^{\ast}$ 를 정한다.
3. 같은 scaler 와 $\mathbf{P}^{\ast}$ 를 validation set 과 test set 에 적용한다.
4. Validation 점수로 거리와 hyperparameter 를 고르고, test set 은 마지막 평가에 한 번 쓴다.

### 8.5 Virtual Metrology

Virtual metrology 에서는 온도, 압력, RF power, 유량 같은 공정 변수를 IGTD 로 배치하고, CNN 으로 wafer 의 두께 profile 을 예측한다.

입력 image 와 출력 wafer 의 공간은 다르다. 입력의 격자는 feature 의 통계적 관계로 만든 인공 공간이고, 출력의 좌표는 wafer 의 실제 측정 위치이다. 따라서 입력 image 의 위치를 wafer 의 위치로 해석하지 않는다.

### 8.6 Ablation Study

IGTD 의 효과는 아래 Table 11 의 실험을 견주어 가린다. 이 실험 구성은 이 문서의 자체 제안이다.

Table 11. Ablation experiments

| Experiment | Representation | Model | Question |
| :---: | :---: | :---: | :---: |
| E1 | Original tabular | LightGBM | Image 로 바꿀 필요가 있는가 |
| E2 | Original tabular | MLP | 신경망에서도 image 가 유리한가 |
| E3 | Random arrangement | CNN | 임의의 배열보다 나은가 |
| E4 | Correlation ordering | CNN | 단순한 정렬보다 나은가 |
| E5 | DeepInsight | CNN | 다른 image 변환보다 나은가 |
| E6 | IGTD | CNN | 기준이 되는 실험 |
| E7 | Feature graph | GAT | 격자로 근사할 필요가 있는가 |
| E8 | Feature token | Set Transformer | 배열이 필요한가 |

모든 실험에서 data 분할, 학습 횟수, seed 를 같게 두고, E3 부터 E6 까지는 CNN 구조도 같게 둔다. E6 가 E3 보다 좋지 않으면 배열 최적화의 효과가 없는 것이고, E1 보다 좋지 않으면 image 로 바꿀 이유가 없다. Wafer 공정 data 는 시간, batch, 장비를 기준으로 나누어, 같은 batch 의 wafer 가 training set 과 test set 에 함께 들지 않게 한다.

### 8.7 Limitations

IGTD 와 CNN 을 함께 쓸 때 남는 한계는 아래 셋이다.

- **Weight sharing**: CNN 은 같은 kernel 을 모든 위치에 적용하므로, 같은 pattern 이 위치가 달라도 같은 뜻일 때 유리하다. IGTD 의 격자에서는 위치마다 다른 feature 가 놓이므로 이 조건이 보장되지 않는다. Fig 4 의 (b) 에서 나란한 H, G 에 곱하는 두 weight 는 나란한 E, C 에도 똑같이 곱해진다. Weight sharing 이 없는 MLP 와의 비교는 Table 11 의 E2 와 E6 이다.
- **세 feature 이상의 상호작용**: 식 (5) 와 식 (6) 은 feature 쌍의 순위만 더한다. $x_1$ 과 $x_2$ 가 서로 독립이고 각각 1 과 −1 을 같은 확률로 가지면, $x_3 = x_1 x_2$ 는 두 feature 로 정해지지만 세 쌍의 상관계수는 모두 0 이다. 상관 거리로는 이 관계가 배열에 반영되지 않는다.
- **Distribution shift**: $\mathbf{P}^{\ast}$ 는 training set 의 거리로 정해 고정한다. 새 data 에서 feature 사이의 관계가 바뀌면 가까이 놓인 feature 가 더는 비슷하지 않을 수 있다. 새 data 와 validation set 에서 같은 수의 sample 로 $\mathbf{R}$ 을 각각 다시 구하고, $\mathbf{P}^{\ast}$ 의 $E_1$ 을 비교하면 이 변화를 확인할 수 있다. 이 확인 방법은 이 문서의 자체 제안이다.

## 9. Implementation

[src/igtd.py](src/igtd.py) 의 `IGTD` class 는 [6.3](#63-feature-swapping) 의 절차를 구현한 학습용 code 이다. 원 논문의 저자가 공개한 code 와는 별개이며, 기본 설정은 Table 3 의 값이다. 공개된 구현과 그 사용 예는 [Appendix C](#appendix-c-public-implementations) 에 있다. 한 반복에서 $N - 1$ 개 후보의 $\Delta E_{ab}$ 를 $O(N^2)$ 로 구한다.

Feature 100 개를 10 × 10 image 로 바꾸는 사용 예는 아래이다. `src/` folder 에서 실행하며, `scikit-learn` 이 더 필요하다.

```python
# Python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from igtd import IGTD

X = np.random.default_rng(seed=0).normal(size=(200, 100))  # replace with your data
X_train, X_test = train_test_split(X, test_size=0.2, random_state=0)

scaler = StandardScaler().fit(X_train)
model = IGTD(height=10, width=10).fit(scaler.transform(X_train))

# PyTorch expects (samples, channels, height, width).
images_train = model.transform(scaler.transform(X_train))[:, np.newaxis]
images_test = model.transform(scaler.transform(X_test))[:, np.newaxis]
print(images_train.shape, images_test.shape)  # (160, 1, 10, 10) (40, 1, 10, 10)
```

- `order_` 는 pixel 마다 놓인 feature 의 번호이고, `history_` 는 반복마다의 rank error 이다.
- `inverse_transform` 은 식 (10) 으로 image 를 원래 data 로 되돌린다.
- Feature 의 수가 $HW$ 와 다르거나 거리를 구할 수 없으면 에러를 낸다.

## 10. Further Work

아래 방향은 이 문서의 연구 제안이며, 원 논문이 검증한 IGTD 의 구성이 아니다. 이름도 표준 명칭이 아니다.

**Neighborhood-weighted IGTD**:

- **무엇을 하는가**: Pixel 거리가 가까운 쌍의 순위 차이에 큰 가중치를 주어, CNN 의 kernel 에 함께 드는 관계를 먼저 맞춘다.

```math
E_{\mathrm{local}}(\mathbf{P}) = \sum_{i \lt j} \frac{1}{1 + D^{P}_{ij}} |R'_{ij} - Q_{ij}| \hspace{15em} (19)
```

- **왜 지금인가**: 식 (5) 는 모든 쌍을 같은 무게로 보지만, 한 kernel 에 드는 쌍은 일부이다. 3 × 3 kernel 하나에는 feature 9 개의 36 쌍만 든다.
- **무엇이 필요한가**: 같은 CNN 에서 식 (5) 와 식 (19) 의 배열을 비교한 validation 점수.

**Supervised IGTD**:

- **무엇을 하는가**: Feature 거리를 1 에서 $A_{ij}$ 를 뺀 값으로 둔다. $A_{ij}$ 는 $y$ 의 예측에서 feature $i$ 와 $j$ 의 상호작용 크기를 0 에서 1 사이로 나타낸 값이다.
- **왜 지금인가**: SHAP interaction value, conditional mutual information, Friedman 의 H-statistic 처럼 상호작용을 쌍마다 재는 방법이 있다.
- **무엇이 필요한가**: Training fold 안에서만 구한 $A_{ij}$. 전체 data 로 구하면 test set 의 $y$ 가 배열에 들어간다.

**End-to-end arrangement**:

- **무엇을 하는가**: 예측 loss 와 rank error 를 함께 줄인다. $\alpha \ge 0$ 는 rank error 의 가중치이다.

```math
\min_{\mathbf{P}, \theta} \left[ \mathcal{L}(\mathbf{P}, \theta) + \alpha E(\mathbf{P}) \right] \hspace{19em} (20)
```

- **왜 지금인가**: Gumbel-Sinkhorn 방법으로 permutation 을 미분할 수 있는 행렬로 근사할 수 있다 [[6](#ref-6)].
- **무엇이 필요한가**: 배열을 고르는 데 쓰지 않은 test set 과, $\alpha$ 를 고를 validation set.

**Physics-informed IGTD**:

- **무엇을 하는가**: 통계적 거리, 물리적 거리, target 관련 거리를 섞는다. $a$, $b$, $c$ 는 0 이상이고 합이 1 이다.

```math
D^{F}_{ij} = a D^{\mathrm{stat}}_{ij} + b D^{\mathrm{phys}}_{ij} + c D^{\mathrm{target}}_{ij} \hspace{15em} (21)
```

- **왜 지금인가**: 공정 변수에는 chamber, subsystem, process step 처럼 통계만으로 드러나지 않는 관계가 기록되어 있다.
- **무엇이 필요한가**: 공정 변수마다 chamber, subsystem, process step 을 적은 표와, 세 거리를 0 에서 1 사이로 맞추는 정규화.

## References

<a id="ref-1"></a>[1] Zhu, Y., Brettin, T., Xia, F., Partin, A., Shukla, M., Yoo, H., Evrard, Y. A., Doroshow, J. H., & Stevens, R. L. (2021). [Converting tabular data into images for deep learning with convolutional neural networks](https://doi.org/10.1038/s41598-021-90923-y). *Scientific Reports*, 11, 11325.<br>
<a id="ref-2"></a>[2] Sharma, A., Vans, E., Shigemizu, D., Boroevich, K. A., & Tsunoda, T. (2019). [DeepInsight: A methodology to transform a non-image data to an image for convolution neural network architecture](https://doi.org/10.1038/s41598-019-47765-6). *Scientific Reports*, 9, 11399.<br>
<a id="ref-3"></a>[3] Bazgir, O., Zhang, R., Dhruba, S. R., Rahman, R., Ghosh, S., & Pal, R. (2020). [Representation of features as images with neighborhood dependencies for compatibility with convolutional neural networks](https://doi.org/10.1038/s41467-020-18197-y). *Nature Communications*, 11, 4391.<br>
<a id="ref-4"></a>[4] Sahni, S., & Gonzalez, T. (1976). [P-Complete Approximation Problems](https://doi.org/10.1145/321958.321975). *Journal of the ACM*, 23(3), 555–565.<br>
<a id="ref-5"></a>[5] Lin, Y.-R., & Wu, H.-M. (2026). [Image generator for tabular data based on non-Euclidean metrics for CNN-based classification](https://doi.org/10.1371/journal.pone.0340005). *PLOS One*, 21(1), e0340005.<br>
<a id="ref-6"></a>[6] Mena, G., Belanger, D., Linderman, S., & Snoek, J. (2018). [Learning Latent Permutations with Gumbel-Sinkhorn Networks](https://arxiv.org/abs/1802.08665). arXiv:1802.08665.<br>
<a id="ref-7"></a>[7] Zhu, Y. [IGTD](https://github.com/zhuyitan/IGTD). GitHub.<br>
<a id="ref-8"></a>[8] oeg-upm. [TINTOlib](https://github.com/oeg-upm/TINTOlib). GitHub.<br>
<a id="ref-9"></a>[9] CBIIT. [NCI-DOE-Collab-Pilot1-Image-Generator-for-Tabular-Data](https://github.com/CBIIT/NCI-DOE-Collab-Pilot1-Image-Generator-for-Tabular-Data). GitHub.<br>
<a id="ref-10"></a>[10] Wu, H.-M. (2026). [S-IGTD: supervised tabular-to-image topology learning via between-group correlation for multiclass classification of biological data](https://doi.org/10.64898/2026.05.19.726105). *bioRxiv*.<br>
<a id="ref-11"></a>[11] shenghaowang. [VitaScreen](https://github.com/shenghaowang/VitaScreen). GitHub.<br>
<a id="ref-12"></a>[12] oeg-upm. [TINTOlib Crash Course](https://github.com/oeg-upm/TINTOlib-Crash_Course). GitHub.

---

## Appendix A. Terminology

### A.1 Glossary

- **Average rank**: 값이 같은 원소들이 차지하는 순위의 평균. 네 원소가 1 위부터 4 위까지 같은 값이면 모두 2.5 이다.
- **dCor**: 두 변수의 표본 쌍 거리 행렬을 각각 중심화하여 구한 공분산을 표준화한 값. 0 에서 1 사이이다.
- **Distribution shift**: 학습에 쓴 data 의 확률분포와 새 data 의 확률분포가 다른 상태.
- **GAT**: graph 에서 이웃 node 의 정보를 attention weight 로 가중 평균하는 신경망.
- **Kernel**: convolution layer 에서 이웃한 pixel 의 값에 곱해 더하는 작은 weight 행렬. 모든 위치에서 같은 값을 쓴다.
- **Local optimum**: 한 번의 맞바꾸기로는 목적 함수가 더 줄지 않는 배열.
- **Local search**: 현재 해를 조금 바꾼 후보 가운데 목적 함수를 줄이는 것으로 옮기기를 되풀이하는 탐색.
- **MDS**: 점 사이의 거리와 저차원 좌표 사이의 거리의 차이를 최소화하는 좌표를 구하는 방법.
- **NMI**: 두 변수의 mutual information 을 각 변수의 entropy 로 나누어 0 에서 1 사이로 만든 값.
- **NP-hard**: 다항 시간에 풀리는 algorithm 이 알려져 있지 않으며, NP 의 모든 문제가 다항 시간에 이 문제로 바뀌는 문제의 성질.
- **Permutation matrix**: 행마다, 열마다 1 이 하나씩 있고 나머지가 0 인 정사각 행렬.
- **QAP**: 두 행렬 $\mathbf{A}$, $\mathbf{B}$ 에 대해 $\mathrm{tr}(\mathbf{P}\mathbf{A}\mathbf{P}^{\top}\mathbf{B})$ 를 최적화하는 permutation matrix $\mathbf{P}$ 를 구하는 문제.
- **Set Transformer**: feature 를 순서가 없는 집합으로 보고 attention 으로 feature 쌍의 관계를 계산하는 신경망.
- **Spearman correlation**: 두 변수를 평균 순위로 바꾼 뒤 구한 Pearson 상관계수.
- **t-SNE**: 고차원에서 점 쌍이 이웃일 확률과 저차원에서 이웃일 확률 사이의 Kullback-Leibler divergence 를 최소화하는 좌표를 구하는 차원 축소.
- **Virtual metrology**: 공정 중에 얻은 장비 data 로 계측값을 예측하는 것.
- **Weight sharing**: 한 layer 의 여러 위치에서 같은 weight 를 쓰는 계산 방법.

### A.2 Abbreviations

- **AUROC**: Area Under the Receiver Operating Characteristic curve
- **BIE**: Binary Image Encoding
- **CNN**: Convolutional Neural Network
- **dCor**: distance Correlation
- **GAT**: Graph Attention Network
- **IGTD**: Image Generator for Tabular Data
- **MAE**: Mean Absolute Error
- **MDS**: Multidimensional Scaling
- **MLP**: Multilayer Perceptron
- **NMI**: Normalized Mutual Information
- **NP**: Neighborhood Preservation (식 (17)), Nondeterministic Polynomial time (NP-hard)
- **PCA**: Principal Component Analysis
- **PNG**: Portable Network Graphics
- **QAP**: Quadratic Assignment Problem
- **REFINED**: REpresentation of Features as Images with NEighborhood Dependencies
- **RF**: Radio Frequency
- **RMSE**: Root Mean Squared Error
- **S-IGTD**: Supervised Image Generator for Tabular Data
- **SHAP**: SHapley Additive exPlanations
- **t-SNE**: t-distributed Stochastic Neighbor Embedding

### A.3 Symbol Pronunciation

- $\mathcal{P}$: 영어로 "script P", 한국어로 "스크립트 피" 라 읽는다.
- $\mathcal{L}$: 영어로 "script L", 한국어로 "스크립트 엘" 이라 읽는다.
- $\mathcal{N}$: 영어로 "script N", 한국어로 "스크립트 엔" 이라 읽는다.
- $\theta$: 영어로 "theta", 한국어로 "세타" 라 읽는다.
- $\alpha$: 영어로 "alpha", 한국어로 "알파" 라 읽는다.
- $\Delta$: 영어로 "delta", 한국어로 "델타" 라 읽는다.
- $\cap$: 영어로 "intersection", 한국어로 "교집합" 이라 읽는다.
- $\mathbf{P}^{\ast}$: 영어로 "P star", 한국어로 "피 스타" 라 읽는다.
- $\mathbf{P}^{\top}$: 영어로 "P transpose", 한국어로 "피 트랜스포즈" 라 읽는다.
- $\mathbf{R}'$: 영어로 "R prime", 한국어로 "알 프라임" 이라 읽는다.

## Appendix B. Derivation

$E_2$ 의 최소화는 trace 의 최대화이고, 순위 vector 사이 상관계수의 최대화이다.

### B.1 QAP

$\mathbf{R}'$ 과 $\mathbf{Q}$ 는 대칭이고 대각 원소가 0 이므로, 모든 원소의 차이 제곱합은 식 (6) 의 2 배이다. $\lVert \cdot \rVert_F$ 는 모든 원소의 제곱합의 제곱근이다.

```math
2E_2(\mathbf{P}) = \lVert \mathbf{P}\mathbf{R}\mathbf{P}^{\top} - \mathbf{Q} \rVert_F^2 \hspace{19em} (22)
```

제곱을 전개하면 아래이다. Permutation 은 원소의 위치만 바꾸므로 $\lVert \mathbf{P}\mathbf{R}\mathbf{P}^{\top} \rVert_F = \lVert \mathbf{R} \rVert_F$ 이다.

```math
2E_2(\mathbf{P}) = \lVert \mathbf{R} \rVert_F^2 + \lVert \mathbf{Q} \rVert_F^2 - 2\,\mathrm{tr}(\mathbf{P}\mathbf{R}\mathbf{P}^{\top}\mathbf{Q}) \hspace{12em} (23)
```

앞의 두 항은 $\mathbf{P}$ 와 무관하다. 따라서 $E_2$ 를 최소화하는 배열은 trace 를 최대화하는 배열이며, 이것이 QAP 의 형태이다.

```math
\mathrm{arg\,min}_{\mathbf{P}} E_2(\mathbf{P}) = \mathrm{arg\,max}_{\mathbf{P}} \mathrm{tr}(\mathbf{P}\mathbf{R}\mathbf{P}^{\top}\mathbf{Q}) \hspace{12em} (24)
```

### B.2 Spearman Correlation

$\mathbf{r} \in \mathbb{R}^{K}$ 와 $\mathbf{q} \in \mathbb{R}^{K}$ 를 $\mathbf{R}'$ 과 $\mathbf{Q}$ 에서 $i \lt j$ 인 원소를 늘어놓은 vector 라 하면 식 (6) 은 아래이다.

```math
E_2(\mathbf{P}) = \lVert \mathbf{r} \rVert^2 + \lVert \mathbf{q} \rVert^2 - 2\,\mathbf{r}^{\top}\mathbf{q} \hspace{17em} (25)
```

배열을 바꾸면 $\mathbf{r}$ 의 원소는 순서만 바뀌므로 평균과 분산, $\lVert \mathbf{r} \rVert$ 가 그대로이다. 상관계수에서 $\mathbf{P}$ 에 따라 바뀌는 것도 $\mathbf{r}^{\top}\mathbf{q}$ 하나이므로, 두 vector 가 상수가 아니면 아래 식이 성립한다.

```math
\mathrm{arg\,min}_{\mathbf{P}} E_2(\mathbf{P}) = \mathrm{arg\,max}_{\mathbf{P}} \mathrm{Corr}(\mathbf{r}, \mathbf{q}) \hspace{15em} (26)
```

$\mathbf{r}$ 과 $\mathbf{q}$ 는 순위이므로 이 상관계수가 Spearman 상관계수이다. 거리가 같은 쌍이 없으면 아래 식으로도 구한다.

```math
\rho_s = 1 - \frac{6E_2}{K(K^2 - 1)} \hspace{19em} (27)
```

격자에는 거리가 같은 쌍이 많으므로 식 (27) 대신 평균 순위의 Pearson 상관계수를 계산한다.

## Appendix C. Public Implementations

원 논문의 algorithm 을 분석하고 재현할 때는 공식 IGTD 를, 여러 변환 방법을 같은 CNN 에서 비교할 때는 TINTOlib 을 쓴다. 저장소의 상태와 실행 결과는 2026-12-22 에 확인한 것이다.

### C.1 Official IGTD

원 논문의 저자가 공개한 Python 구현이며, license 는 MIT 이다 [[7](#ref-7)]. Script 는 branch 마다 다르고, 아래 Table 12 의 다섯 파일이 모두 있는 branch 는 `MultiChannel_Image` 이다. `main` branch 에는 `IGTD_Functions.py` 와 `Example_Run.py` 만 있다.

Table 12. Scripts of the official repository

| Script | Role |
| :---: | :---: |
| `IGTD_Functions.py` | IGTD 의 거리 순위, 맞바꾸기, image 생성 함수 |
| `Examples_Of_Table_To_Image_Conversion.py` | Table 하나를 1 channel image 로 변환 |
| `Examples_Of_Multi_Table_To_Image_Conversion.py` | Table 여럿을 multi-channel image 로 변환 |
| `Prediction_Modeling_Functions.py` | CNN regression 과 classification 함수 |
| `Examples_Of_Prediction_On_Images.py` | CNN 의 학습과 예측 |

암 세포주 100 개의 유전자 1,600 개를 담은 gene expression data 가 `Data/` folder 에 있어, 아래 명령으로 변환 예제를 실행한다. 예제는 분산이 큰 feature 900 개를 골라 30 × 30 image 로 바꾼다.

```bash
# bash
git clone --branch MultiChannel_Image https://github.com/zhuyitan/IGTD.git
cd IGTD/Scripts
conda env create --file environment.yml
conda activate IGTD
python Examples_Of_Table_To_Image_Conversion.py
```

- **실행 환경**: `environment.yml` 은 NumPy 1.18.1 과 TensorFlow 1.14.0 을 지정한다. NumPy 2.5.5 에서 `table_to_image` 를 실행하면 `np.int` 가 없어 `AttributeError` 가 난다.
- **새 data 의 변환**: `table_to_image` 는 받은 data 로 배열을 정하고 바로 image 를 만든다. Training set 의 배열을 test set 에 적용하려면 `IGTD` 함수가 돌려준 반복별 배열 가운데 rank error 가 가장 작은 것을 `generate_image_data` 의 `index` 로 넘긴다.

### C.2 TINTOlib

IGTD 를 포함한 여러 변환 방법을 `fit` 과 `transform` 으로 쓰는 Python library 이며, license 는 Apache 2.0 이다 [[8](#ref-8)]. IGTD 외에 DeepInsight, REFINED, SuperTML, TINTO, BarGraph, DistanceMatrix, Combination, FeatureWrap, BIE, Fotomics, Clusters 를 지원한다.

```bash
# bash
pip install TINTOlib
```

Feature 100 개를 10 × 10 image 로 바꾸는 예는 아래이며, version 1.4.1 에서 실행했다. DataFrame 의 마지막 열이 target 이다.

```python
# Python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from TINTOlib.igtd import IGTD

rng = np.random.default_rng(seed=0)
data = pd.DataFrame(rng.normal(size=(200, 100)), columns=[f"x{i}" for i in range(100)])  # replace with your data
data["y"] = data["x0"] + rng.normal(scale=0.1, size=200)  # the last column is the target
train_df, test_df = train_test_split(data, test_size=0.2, random_state=0)

model = IGTD(
    problem="regression",
    scale=[10, 10],
    fea_dist_method="Pearson",
    image_dist_method="Euclidean",
    error="squared",
    max_step=1000,
    random_seed=42,
)
model.fit(train_df)  # learns the scaler and the arrangement from the training set only
model.transform(train_df, "train_images")
model.transform(test_df, "test_images")
```

- **출력**: Folder 마다 `images/` 에 sample 당 PNG 하나, `regression.csv` 에 image 경로와 target, `features_positions.csv` 에 feature 마다의 행과 열을 저장한다.
- **거리**: `fea_dist_method="Pearson"` 의 거리는 1 에서 상관계수를 뺀 값이다. `error="squared"` 는 L2, `error="abs"` 는 L1 rank error 이다.
- **Pixel 의 수**: Feature 가 pixel 보다 적어도 실행되며, 남는 pixel 은 255 로 채운다. Feature 가 더 많으면 에러를 낸다.
- **밝기**: 기본 출력에서 feature 값이 클수록 pixel 이 어둡다.
- **값의 척도**: PNG 는 image 마다 최솟값을 0, 최댓값을 255 로 바꾸어 저장하므로, sample 사이의 크기 차이가 사라진다. `format="npy"` 는 `transform` 에 넘긴 data 전체의 최솟값과 최댓값으로 바꾸므로, 같은 sample 도 함께 넘긴 행에 따라 값이 달라진다. 척도를 training set 에 맞추려면 `features_positions.csv` 의 행과 열에 training set 으로 fit 한 scaler 의 출력을 직접 넣는다.

### C.3 Related Repositories

공식 구현에서 갈라진 저장소와 응용은 아래 Table 13 이다.

Table 13. Related repositories

| Name | Content |
| :---: | :---: |
| NCI-DOE-Collab-Pilot1 [[9](#ref-9)] | 미국 국립암연구소가 공식 구현을 fork 한 저장소, CNN script 없음 |
| S-IGTD [[10](#ref-10)] | 상관 거리를 class 평균 사이의 상관으로 바꾼 supervised 확장 |
| VitaScreen [[11](#ref-11)] | IGTD image 와 CNN 으로 당뇨병 위험을 예측하는 응용 |
| TINTOlib Crash Course [[12](#ref-12)] | TINTOlib 의 regression 과 classification 실습 notebook |

S-IGTD 의 논문이 적은 GitHub 주소는 열리지 않아, Table 13 의 내용은 논문 초록을 따랐다.

### C.4 Comparison

두 구현의 차이는 아래 Table 14 이다.

Table 14. Official IGTD and TINTOlib

| Criterion | Official IGTD | TINTOlib |
| :---: | :---: | :---: |
| 용도 | 원리 분석, 논문 재현 | Pipeline 구축, 방법 비교 |
| 설치 | `git clone` 과 conda 환경 | `pip install TINTOlib` |
| 변환 방법 | IGTD | IGTD 외 11 가지 |
| 새 data 의 변환 | `index` 를 직접 전달 | `transform` |
| Multi-channel image | `multi_table_to_image` | IGTD class 에 없음 |
| CNN code | Script 로 제공 | 별도 notebook 으로 제공 |
| License | MIT | Apache 2.0 |

TINTOlib 에서는 data 분할과 CNN 구조를 그대로 두고 변환 class 만 바꾸어 IGTD, DeepInsight, REFINED 의 예측 점수를 비교할 수 있다. 비교의 조건은 [8.6](#86-ablation-study) 와 같다.
