# Feature Arrangement for CNN on Tabular Data
Version 0 | Created: 2026-12-21 | Updated: 2026-12-21 21:45 CST<br>
총 517 줄 | 읽기 약 30 분 | 이해 약 2 시간 (이공계 학부 4학년 기준)

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Notation](#3-notation)
- [4. Assumptions](#4-assumptions)
- [5. Taxonomy and its Hierarchy](#5-taxonomy-and-its-hierarchy)
    - [5.1 Comparison](#51-comparison)
- [6. Permutation Sensitivity](#6-permutation-sensitivity)
- [7. Arrangement Optimization](#7-arrangement-optimization)
    - [7.1 DeepInsight](#71-deepinsight)
    - [7.2 REFINED](#72-refined)
    - [7.3 IGTD](#73-igtd)
    - [7.4 Correlation-based Ordering](#74-correlation-based-ordering)
    - [7.5 Learnable Feature Arrangement](#75-learnable-feature-arrangement)
- [8. Sensitivity Reduction](#8-sensitivity-reduction)
    - [8.1 Permutation Augmentation](#81-permutation-augmentation)
    - [8.2 Permutation Ensemble](#82-permutation-ensemble)
- [9. Order-independent Models](#9-order-independent-models)
    - [9.1 Deep Sets](#91-deep-sets)
    - [9.2 Set Transformer](#92-set-transformer)
    - [9.3 Graph Attention Network](#93-graph-attention-network)
- [10. Sensitivity Evaluation](#10-sensitivity-evaluation)
- [11. Application to Wafer Prediction](#11-application-to-wafer-prediction)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
    - [A.1 Glossary](#a1-glossary)
    - [A.2 Symbol Pronunciation](#a2-symbol-pronunciation)

## 1. Purpose

**Problem Statement**:

- 1D feature vector 를 2D image 로 바꾸어 CNN 으로 학습하면, 같은 data 라도 feature 의 배열 순서에 따라 예측 성능이 달라진다.

**Goal**:

1. 배열 순서가 CNN 의 예측을 바꾸는 원인을 식으로 가린다.
2. 배열 문제를 푸는 방법을 분류하고, 상황에 맞는 방법을 고르게 한다.
3. 배열 민감도를 수치로 평가하게 한다.

**Non-Goal**:

- 원래 2D 구조를 가진 data (wafer map, SEM image) 의 CNN 은 다루지 않는다.
- CNN 의 layer 구성과 hyperparameter 탐색은 다루지 않는다.
- 방법들의 성능을 같은 data 로 비교한 benchmark 는 다루지 않는다.

## 2. Summary

1. CNN 의 kernel 은 이웃한 pixel 만 묶어 계산하므로, 배열이 바뀌면 함께 계산되는 feature 조합이 바뀐다 ([꼭지 6](#6-permutation-sensitivity)).
2. 해결 방법은 배열을 고르는 것, 여러 배열을 함께 쓰는 것, 배열을 쓰지 않는 것의 세 갈래이다 ([꼭지 5](#5-taxonomy-and-its-hierarchy)).
    - CNN 을 유지하려면 IGTD 와 learnable feature arrangement 를 먼저 검토한다 ([꼭지 11](#11-application-to-wafer-prediction)).
    - 배열 의존성을 없애려면 GAT 와 Set Transformer 를 먼저 검토한다 ([꼭지 11](#11-application-to-wafer-prediction)).
3. 배열 민감도는 여러 배열에서 얻은 $R^2$ 의 표준편차로 평가한다 ([꼭지 10](#10-sensitivity-evaluation)).

## 3. Notation

Table 1. Symbols

| Symbol | Size | Meaning |
| :---: | :---: | :---: |
| $d$ | scalar | feature 의 개수 |
| $\mathbf{x}$ | $\mathbb{R}^{d}$ | 한 행의 1D feature vector |
| $x_i$ | scalar | $\mathbf{x}$ 의 $i$ 번째 feature |
| $y$ | scalar | target |
| $\mathbf{P}$ | $\{0, 1\}^{d \times d}$ | permutation matrix, feature 의 배열 순서 |
| $H$, $W$ | scalar | image 의 세로와 가로 pixel 수, $HW \ge d$ |
| $\mathcal{R}$ | $\mathbb{R}^{d} \to \mathbb{R}^{H \times W}$ | 1D vector 를 2D image 로 바꾸는 함수, 남는 pixel 은 0 |
| $f_{\theta}$ | scalar 출력 | parameter 가 $\theta$ 인 예측 model |
| $\mathbf{p}_i(\mathbf{P})$ | $\mathbb{R}^{2}$ | 배열 $\mathbf{P}$ 에서 $i$ 번째 feature 가 놓인 pixel 의 좌표 |
| $D^{F}_{ij}$ | scalar | feature $i$ 와 $j$ 사이의 feature 거리 |
| $D^{I}_{ij}(\mathbf{P})$ | scalar | 배열 $\mathbf{P}$ 에서 feature $i$ 와 $j$ 사이의 pixel 거리 |
| $m$ | scalar | feature embedding 의 차원 |
| $\mathbf{E}$ | $\mathbb{R}^{d \times m}$ | feature embedding 행렬, $i$ 번째 행 $\mathbf{e}_i$ 는 feature $i$ 의 embedding |
| $\mathbf{A}$ | $\{0, 1\}^{d \times d}$ | graph 의 adjacency matrix |
| $K$ | scalar | 함께 쓰거나 비교하는 배열의 개수 |
| $R^2_k$ | scalar | $k$ 번째 배열로 학습한 model 의 결정계수 |

기호를 읽는 법은 [A.2](#a2-symbol-pronunciation) 에 있다.

## 4. Assumptions

- $\mathbf{x}$ 의 feature 는 서로 다른 물리량이며, 열 순서에는 정보가 없다. 시간 순서처럼 순서가 정보인 data 는 해당하지 않는다.
- 배열은 모든 행에 똑같이 적용한다.
- 배열과 feature 거리는 training set 으로만 구한다. Test set 까지 넣어 구하면 test set 의 정보가 배열로 새어 든다 (data leakage).
- Feature 는 training set 의 평균과 표준편차로 표준화한다.

## 5. Taxonomy and its Hierarchy

방법은 배열 $\mathbf{P}$ 를 어떻게 다루는가에 따라 셋으로 나뉜다. $\mathbf{P}$ 는 model 에 남거나 남지 않고, 남는 경우에는 하나를 쓰거나 여럿을 쓰므로, 세 범주는 서로 겹치지 않고 모든 경우를 덮는다. 이 분류는 이 문서의 자체 제안이며, 문헌 근거는 없다.

방법을 가르는 축은 아래 Fig 1 이다.

```text
Axes of feature arrangement methods
|
+-- Use of P ............... one P | several P | no P
|
+-- Criterion for P ........ feature similarity | prediction loss | random | none
|
+-- Model .................. CNN | set model | graph model
```

<a id="fig-1"></a>Fig 1. Taxonomy axes

세 축은 서로 다른 질문이다. 첫 축은 배열을 몇 개 쓰는가, 둘째 축은 배열을 무엇으로 정하는가, 셋째 축은 어떤 model 로 예측하는가이다.

갈래마다의 방법과 계층은 아래 Fig 2 이다.

```text
Feature arrangement methods
|
+-- 1. Arrangement optimization ..... one P, CNN kept
|   +-- DeepInsight ................. similar features to nearby pixels
|   +-- REFINED ..................... feature distances kept in 2D
|   +-- IGTD ........................ distance ranks matched
|   +-- Correlation-based ordering .. correlated features side by side
|   +-- Learnable arrangement ....... P learned from the prediction loss
|
+-- 2. Sensitivity reduction ........ several P, CNN kept
|   +-- Permutation augmentation .... several P as training data
|   +-- Permutation ensemble ........ one model per P, outputs averaged
|
+-- 3. Order-independent models ..... no P, CNN replaced
    +-- Deep Sets ................... sum over feature embeddings
    +-- Set Transformer ............. attention over feature embeddings
    +-- GNN / GAT ................... message passing on a feature graph
```

<a id="fig-2"></a>Fig 2. Method hierarchy

아래 갈래로 갈수록 배열에 대한 가정이 줄어든다. 첫 갈래는 좋은 배열 하나가 있다고 가정하고, 둘째 갈래는 그 가정 없이 여러 배열의 결과를 합치며, 셋째 갈래는 배열 자체를 쓰지 않는다. 대신 둘째 갈래는 계산량이 배열의 개수만큼 늘고, 셋째 갈래는 CNN 을 다른 model 로 바꾸어야 한다.

### 5.1 Comparison

Table 2. Methods and their principles

| Method | Group | Core principle | CNN kept | Uses $y$ for arrangement |
| :---: | :---: | :---: | :---: | :---: |
| DeepInsight [[1](#ref-1)] | Arrangement optimization | 유사한 feature 를 인접한 pixel 에 배치 | Yes | No |
| REFINED [[2](#ref-2)] | Arrangement optimization | Feature 간 거리를 보존하는 2D 배치 | Yes | No |
| IGTD [[3](#ref-3)] | Arrangement optimization | Feature 거리와 pixel 거리의 순위 차이 최소화 | Yes | No |
| Correlation-based ordering | Arrangement optimization | 상관관계가 높은 feature 를 인접 배치 | Yes | No |
| Learnable feature arrangement [[4](#ref-4)] | Arrangement optimization | 예측 loss 로 배열 자체를 학습 | Yes | Yes |
| Permutation augmentation | Sensitivity reduction | 여러 배열을 training data 로 사용 | Yes | No |
| Permutation ensemble | Sensitivity reduction | 여러 배열에서 학습한 model 의 결과 통합 | Yes | No |
| Deep Sets [[5](#ref-5)] | Order-independent | 순서와 무관한 합으로 집합 학습 | No | N/A |
| Set Transformer [[6](#ref-6)] | Order-independent | Attention 으로 feature 관계 학습 | No | N/A |
| GNN / GAT [[7](#ref-7)] | Order-independent | Feature 간 관계를 graph 로 표현 | No | N/A |

[[4](#ref-4)] 는 permutation 을 학습하는 Gumbel-Sinkhorn 방법의 출처이다. 이를 CNN 의 feature 배열에 쓰는 것은 이 방법의 응용이다.

## 6. Permutation Sensitivity

CNN 의 출력은 feature 의 배열 순서에 따라 달라진다. CNN 은 이웃한 pixel 이 서로 관련된다는 공간적 국소성 (spatial locality) 을 전제로, 작은 kernel 안의 값만 묶어 계산하기 때문이다.

Feature 9 개 (A 부터 I) 를 3 × 3 image 에 배열한 두 예는 아래 Fig 3 이다.

```text
1D feature vector:  A B C D E F G H I

   Arrangement 1            Arrangement 2

   [A][B] C                 [A][E] H
   [D][E] F                 [F][C] G
    G  H  I                  I  D  B

   kernel: A, B, D, E       kernel: A, E, F, C
        |                        |
      2D CNN                   2D CNN
        |                        |
   Prediction 1      !=     Prediction 2
```

<a id="fig-3"></a>Fig 3. Same features, different kernel contents

대괄호는 왼쪽 위에 놓인 2 × 2 kernel 이 덮는 pixel 이다. 같은 위치의 kernel 이 arrangement 1 에서는 A, B, D, E 를, arrangement 2 에서는 A, E, F, C 를 묶는다.

원래 순서와 다른 배열 $\mathbf{P}$ 에서는 일반적으로 아래 식이 성립한다.

```math
f_{\theta}(\mathcal{R}(\mathbf{x})) \neq f_{\theta}(\mathcal{R}(\mathbf{P}\mathbf{x})) \hspace{19em} (1)
```

이 성질을 feature permutation sensitivity 또는 feature ordering sensitivity 라 부른다.

배열마다 다시 학습해도 CNN 에서는 차이가 남는다. Fully connected layer 는 weight 행렬 $\mathbf{M}$ (열의 개수 $d$) 을 $\mathbf{M}\mathbf{P}^{\top}$ 로 바꾸면 $\mathbf{M}\mathbf{P}^{\top}\mathbf{P}\mathbf{x} = \mathbf{M}\mathbf{x}$ 이므로 ($\mathbf{P}^{\top}\mathbf{P} = \mathbf{I}$), 어떤 배열에서도 같은 함수를 표현한다. Convolution layer 는 모든 위치에서 같은 kernel 을 쓰고 kernel 밖의 pixel 을 보지 않으므로, 이런 weight 교환을 할 수 없다.

모든 배열을 비교하는 방법은 쓸 수 없다. 배열의 수는 $d!$ 이어서, $d = 9$ 만 되어도 362,880 가지이다.

## 7. Arrangement Optimization

배열 최적화는 CNN 을 그대로 두고, 관련된 feature 가 한 kernel 에 들어가는 배열 하나를 구한다. 앞의 네 방법은 feature 사이의 유사성으로, 마지막 방법은 예측 loss 로 배열을 정한다.

### 7.1 DeepInsight

#### What

유사한 feature 를 2D 평면에서 모이게 한 뒤 image 로 바꾼다 (2019) [[1](#ref-1)]. 차원 축소가 feature 의 유사성을 2D 에서 유지한다고 가정한다.

#### How

1. Training set 의 행렬을 전치하여, feature 하나를 점 하나로 둔다.
2. t-SNE 나 kernel PCA 로 각 점을 2D 좌표로 옮긴다.
3. 모든 점을 포함하는 최소 면적의 직사각형을 구하고, 가로와 세로에 맞게 회전한다.
4. 좌표를 pixel 로 바꾸고, 행마다 feature 값을 그 pixel 에 적는다.

#### Interpretation

가까운 pixel 은 유사한 feature 이다. 여러 feature 가 한 pixel 에 겹치면 그 평균이 pixel 값이 되므로 [[8](#ref-8)], 겹친 feature 는 서로 구별되지 않는다. Image 를 키우면 겹침이 줄고, 빈 pixel 이 는다.

### 7.2 REFINED

#### What

Feature 간 거리를 2D 에서도 유지하고, pixel 하나에 feature 를 하나만 둔다 (2020) [[2](#ref-2)]. 이름은 REpresentation of Features as Images with NEighborhood Dependencies 의 약자이다.

#### How

1. Feature 사이의 Euclidean 거리 행렬을 구한다.
2. MDS (multidimensional scaling) 로 초기 2D 좌표를 구한다.
3. Bayesian MDS 로 pixel 하나에 feature 가 하나 이하라는 제약을 넣어 좌표를 추정한다.
4. Hill climbing 으로 이웃한 feature 의 위치를 맞바꾸며, 2D 거리와 추정한 feature 거리의 절대 차이를 줄인다.

#### Interpretation

가까운 pixel 은 거리가 가까운 feature 이고, feature 는 겹치지 않는다. NCI60 data 의 cell line 17 개에서 약물 반응을 분류한 평균 정확도는 REFINED 배열의 CNN 이 75.4 %, 무작위 배열의 CNN 이 71.6 % 였다 [[9](#ref-9)]. 이 차이는 해당 data 의 결과이며, 다른 data 의 개선 폭을 뜻하지 않는다.

### 7.3 IGTD

#### What

Feature 거리의 순위와 pixel 거리의 순위를 맞춘다 (2021) [[3](#ref-3)]. 이름은 Image Generator for Tabular Data 의 약자이다. 거리의 크기가 아니라 순위만 쓰므로, 두 거리의 단위가 달라도 비교할 수 있다.

#### How

Feature 거리는 상관계수로 구한다. 원 논문은 Euclidean 거리와 Pearson 상관을 썼고 [[8](#ref-8)], 절댓값을 쓴 아래 식은 이 문서의 선택이다. 절댓값을 쓰면 음의 상관이 강한 두 feature 도 가깝다.

```math
D^{F}_{ij} = 1 - \left| \mathrm{Corr}(x_i, x_j) \right| \hspace{19em} (2)
```

Pixel 거리는 두 pixel 좌표의 Euclidean 거리이다.

```math
D^{I}_{ij}(\mathbf{P}) = \lVert \mathbf{p}_i(\mathbf{P}) - \mathbf{p}_j(\mathbf{P}) \rVert_2 \hspace{19em} (3)
```

$\mathrm{Rank}$ 를 $d(d-1)/2$ 개의 feature 쌍 가운데 거리가 작은 쪽부터 매긴 순위라 하면, 최적 배열은 순위 차이의 제곱합이 가장 작은 배열이다.

```math
\mathbf{P}^{\ast} = \mathrm{arg\,min}_{\mathbf{P}} \sum_{i \lt j} \left( \mathrm{Rank}(D^{F}_{ij}) - \mathrm{Rank}(D^{I}_{ij}(\mathbf{P})) \right)^2 \hspace{19em} (4)
```

1. 임의의 배열에서 시작한다.
2. 가장 오래 교환 대상으로 검토하지 않은 feature 를 고른다.
3. 식 (4) 의 합을 가장 많이 줄이는 상대 feature 를 찾아 pixel 을 맞바꾼다.
4. 합이 더 줄지 않거나 정한 반복 횟수에 이르면 멈춘다.

#### Interpretation

상관관계가 높은 feature 일수록 가까운 pixel 에 놓인다. Greedy 탐색이므로 결과는 전역 최적이 아닐 수 있고, 초기 배열에 따라 달라진다. 상관관계가 높다는 것이 예측에 유용한 상호작용을 뜻하지는 않는다. 식 (2) 에서 식 (4) 까지 target $y$ 가 들어 있지 않기 때문이다.

### 7.4 Correlation-based Ordering

#### What

상관관계가 높은 feature 를 1D 순서에서 이웃하게 정렬한 뒤 image 로 바꾼다. 계층적 군집의 나무 구조가 feature 의 묶음을 나타낸다고 가정한다.

#### How

1. 식 (2) 의 거리를 모든 feature 쌍에서 구한다.
2. `scipy.cluster.hierarchy.linkage` 로 average linkage 군집을 만든다.
3. `scipy.cluster.hierarchy.leaves_list` 로 leaf 의 순서를 얻는다.
4. 그 순서대로 image 의 첫 행부터 채운다.

#### Interpretation

같은 행에서 이웃한 pixel 은 같은 묶음의 feature 일 가능성이 높다. 위아래로 이웃한 pixel 은 1D 순서에서 $W$ 만큼 떨어져 있으므로, 세로 방향의 유사성은 보장되지 않는다.

### 7.5 Learnable Feature Arrangement

#### What

배열과 CNN 의 parameter 를 예측 loss 로 함께 최적화한다. 유사성으로 정한 배열이 예측에 맞지 않는 한계를 보완한다.

#### How

$\mathcal{L}$ 을 training set 에서 평균한 예측 loss 라 하면, 목적 함수는 아래 식이다.

```math
(\mathbf{P}^{\ast}, \theta^{\ast}) = \mathrm{arg\,min}_{\mathbf{P}, \theta}\ \mathcal{L}\left( y, f_{\theta}(\mathcal{R}(\mathbf{P}\mathbf{x})) \right) \hspace{19em} (5)
```

$\mathbf{P}$ 는 이산 변수여서 gradient 를 바로 구할 수 없으므로, 아래 둘 가운데 하나를 쓴다.

- **Gumbel-Sinkhorn**: $d \times d$ 실수 행렬을 temperature 로 나누어 지수를 취하고, 행의 합과 열의 합이 1 이 되도록 번갈아 정규화하여 $\mathbf{P}$ 를 연속 행렬로 근사한다 [[4](#ref-4)]. 학습이 끝나면 Hungarian algorithm 으로 0 과 1 의 배열로 바꾼다.
- **Genetic algorithm**: 배열 여러 개를 한 세대로 두고, 배열마다 CNN 을 학습해 validation loss 가 작은 배열을 섞어 다음 세대를 만든다.

#### Interpretation

얻은 배열은 유사성이 아니라 예측에 맞춘 배열이다. 배열이 $y$ 를 보고 정해지므로 overfitting 위험이 앞의 네 방법보다 크며, 배열을 고르는 데 쓰지 않은 test set 으로 평가한다. Genetic algorithm 은 세대마다 배열 수만큼 CNN 을 학습한다.

## 8. Sensitivity Reduction

민감도 감소는 최적 배열을 찾지 않고, 무작위 배열 $K$ 개를 써서 배열 하나가 결과를 좌우하지 않게 한다.

### 8.1 Permutation Augmentation

#### What

한 행을 여러 배열의 image 로 만들어 model 하나를 학습한다. 배열이 달라져도 target 은 같다는 것을 data 로 가르친다.

#### How

1. 배열 $\mathbf{P}_1$ 부터 $\mathbf{P}_K$ 를 무작위로 뽑아 고정한다.
2. Training set 의 행마다 image $K$ 개를 만들고, 모두 같은 $y$ 를 준다.
3. CNN 하나를 이 image 전체로 학습한다.
4. 예측할 때는 같은 $K$ 개 배열의 예측을 평균한다.

#### Interpretation

식 (1) 의 차이가 줄지만 0 이 되지는 않는다. 배열이 바뀌면 같은 pixel 에 다른 feature 가 놓이므로, model 은 pixel 위치로 feature 를 구별하지 못한다. $K$ 를 1, 2, 4, 8 로 늘리며 validation $R^2$ 가 떨어지기 전의 값을 쓴다.

### 8.2 Permutation Ensemble

#### What

배열마다 CNN 을 따로 학습하고 결과를 평균한다. 배열마다 model 이 다르므로, 각 model 안에서는 pixel 위치와 feature 의 대응이 유지된다.

#### How

$\mathbf{P}_k$ 를 $k$ 번째 배열, $\theta_k$ 를 그 배열로 학습한 parameter 라 하면, 예측은 아래 식이다.

```math
\hat{y} = \frac{1}{K} \sum_{k=1}^{K} f_{\theta_k}(\mathcal{R}(\mathbf{P}_k \mathbf{x})) \hspace{19em} (6)
```

#### Interpretation

배열에 따른 예측의 편차가 평균으로 줄어든다. Model 들의 오차가 서로 상관되면 줄어드는 폭이 작다. 학습과 예측의 계산량은 CNN 하나의 $K$ 배이다.

## 9. Order-independent Models

배열 의존성을 없애는 model 은 feature 를 2D 에 배치하지 않고 집합이나 graph 로 다룬다. 구조는 아래 Fig 4 이다.

```text
    A         B         C         D         E
    |         |         |         |         |
  Embed     Embed     Embed     Embed     Embed
    |         |         |         |         |
+-------------------------------------------------+
|     Sum / Self-attention / Message passing      |
+-------------------------------------------------+
                        |
                Invariant pooling
                        |
                    Prediction
```

<a id="fig-4"></a>Fig 4. Order-independent model structure

Feature 마다 물리적 의미가 다르므로, 값 $x_i$ 와 함께 feature 를 식별하는 embedding $\mathbf{e}_i$ 를 넣는다. 값만 넣으면 model 은 온도 1.0 과 압력 1.0 을 구별할 수 없다. 값과 embedding 이 함께 움직이면 아래 식이 모든 $\mathbf{P}$ 에서 성립하며, 이 성질이 permutation invariance 이다.

```math
f_{\theta}(\mathbf{P}\mathbf{x}, \mathbf{P}\mathbf{E}) = f_{\theta}(\mathbf{x}, \mathbf{E}) \hspace{19em} (7)
```

### 9.1 Deep Sets

#### What

Feature 마다 같은 함수를 적용하고 결과를 더한다 [[5](#ref-5)]. 합은 더하는 순서와 무관하므로 식 (7) 이 성립한다.

#### How

$\phi$ 와 $\rho$ 를 각각 fully connected network 라 하면, 예측은 아래 식이다.

```math
f_{\theta}(\mathbf{x}, \mathbf{E}) = \rho\left( \sum_{i=1}^{d} \phi(x_i, \mathbf{e}_i) \right) \hspace{19em} (8)
```

#### Interpretation

세 방법 가운데 구조가 가장 단순하고, 계산량은 $d$ 에 비례한다. $\phi$ 는 feature 를 하나씩 따로 계산하므로, feature 사이의 상호작용은 합을 받는 $\rho$ 에서만 학습된다.

### 9.2 Set Transformer

#### What

Self-attention 으로 모든 feature 쌍의 관계를 계산한다 [[6](#ref-6)]. Feature 간 관계를 미리 알 필요가 없다.

#### How

1. Feature 마다 $x_i$ 와 $\mathbf{e}_i$ 로 token 하나를 만든다.
2. Positional encoding 없이 self-attention layer 를 쌓는다. Token 의 순서를 바꾸면 출력의 순서도 똑같이 바뀐다 (permutation equivariance).
3. Attention 기반 pooling 으로 token 들을 vector 하나로 합친다. 이 단계에서 순서가 사라져 식 (7) 이 성립한다.

#### Interpretation

상호작용을 attention layer 에서 직접 학습한다. 계산량은 $d^2$ 에 비례하며, inducing point 를 쓰는 layer 로 바꾸면 $d$ 에 비례한다 [[6](#ref-6)]. Positional encoding 을 넣으면 식 (7) 은 성립하지 않는다.

### 9.3 Graph Attention Network

#### What

Feature 를 node 로, feature 간 관계를 edge 로 둔 graph 에서 이웃 node 의 정보를 attention 으로 모은다 [[7](#ref-7)]. 물리적 관계를 edge 로 직접 넣을 수 있다.

#### How

1. Adjacency matrix $\mathbf{A}$ 를 정한다. 물리적 관계를 알면 그 관계로, 모르면 training set 에서 $|\mathrm{Corr}(x_i, x_j)|$ 가 문턱값보다 큰 쌍으로 edge 를 둔다. 문턱값은 validation $R^2$ 로 고른다.
2. Node 마다 $x_i$ 와 $\mathbf{e}_i$ 를 넣고 graph attention layer 를 쌓는다.
3. 모든 node 의 출력을 평균하여 예측한다.

#### Interpretation

Node 의 순서를 바꿀 때 $\mathbf{A}$ 의 행과 열도 함께 바꾸면 예측이 같다.

```math
f_{\theta}(\mathbf{P}\mathbf{x}, \mathbf{P}\mathbf{E}, \mathbf{P}\mathbf{A}\mathbf{P}^{\top}) = f_{\theta}(\mathbf{x}, \mathbf{E}, \mathbf{A}) \hspace{19em} (9)
```

예측은 배열 대신 graph 에 의존한다. 필요한 edge 가 빠지면 두 feature 의 관계는 여러 layer 를 거치거나 마지막 평균에서만 반영된다.

## 10. Sensitivity Evaluation

배열 민감도는 서로 다른 배열 $K$ 개로 학습한 model 의 $R^2$ 평균과 표준편차로 평가한다.

```math
\overline{R^2} = \frac{1}{K} \sum_{k=1}^{K} R^2_k \hspace{19em} (10)
```

```math
S_{\mathrm{perm}} = \mathrm{Std}(R^2_1, \ldots, R^2_K) \hspace{19em} (11)
```

1. 원래 열 순서를 무작위로 섞은 data 를 $K$ 개 만든다.
2. 섞은 data 마다 평가할 방법을 처음부터 적용한다. IGTD 라면 배열 탐색부터 다시 한다.
3. Data 분할, 학습 조건, random seed 는 $K$ 번 모두 같게 둔다.
4. 같은 test set 에서 $R^2_k$ 를 구해 식 (10) 과 식 (11) 을 계산한다.
5. 열 순서를 고정하고 random seed 만 $K$ 번 바꾸어 $R^2$ 의 표준편차를 구한다.

$\overline{R^2}$ 가 크고 $S_{\mathrm{perm}}$ 이 작은 방법이 좋다. 5 단계는 이 문서의 자체 제안이며, $S_{\mathrm{perm}}$ 이 5 단계의 표준편차보다 클 때만 그 차이를 배열의 영향으로 본다. 식 (7) 이 정확히 구현된 model 은 같은 parameter 에서 열 순서를 바꾸어도 예측이 같으며, 이것을 부동소수점 오차 범위에서 확인하면 구현을 검사할 수 있다.

## 11. Application to Wafer Prediction

반도체 공정의 sensor 와 process parameter 를 feature 로 쓰는 경우, 아래 순서로 검토한다. 이 순서는 이 문서의 자체 제안이며, benchmark 결과가 아니다.

Table 3. Review order for wafer prediction

| Priority | Method | Reason |
| :---: | :---: | :---: |
| 1 | IGTD + CNN | 기존 CNN 구조 유지, 체계적인 배열 최적화 |
| 2 | Learnable feature arrangement + CNN | 예측 목적에 맞춘 feature 배치 |
| 3 | GAT | 공정 변수 간 물리적·통계적 관계 반영 |
| 4 | Set Transformer | 인위적인 공간 배치 없이 feature 상호작용 학습 |
| 5 | Permutation ensemble | 배열에 따른 성능 편차 감소 |

조건에 따라 순서는 아래처럼 바뀐다.

- **CNN 을 유지해야 하는 경우**: IGTD 를 먼저 적용하고, 상관관계로 정한 배열의 $\overline{R^2}$ 가 목표보다 낮으면 learnable feature arrangement 로 바꾼다.
- **배열 의존성을 없애야 하는 경우**: GAT 와 Set Transformer 를 먼저 검토한다.
- **공정 feature 간 물리적 관계를 아는 경우**: 그 관계를 edge 로 둔 GAT 를 먼저 검토한다.

## References

<a id="ref-1"></a>
[1] Sharma, A., Vans, E., Shigemizu, D., Boroevich, K. A., & Tsunoda, T. (2019). [DeepInsight: A methodology to transform a non-image data to an image for convolution neural network architecture](https://doi.org/10.1038/s41598-019-47765-6). *Scientific Reports*, 9, 11399.<br>
<a id="ref-2"></a>
[2] Bazgir, O., Zhang, R., Dhruba, S. R., Rahman, R., Ghosh, S., & Pal, R. (2020). [Representation of features as images with neighborhood dependencies for compatibility with convolutional neural networks](https://doi.org/10.1038/s41467-020-18197-y). *Nature Communications*, 11, 4391.<br>
<a id="ref-3"></a>
[3] Zhu, Y., Brettin, T., Xia, F., Partin, A., Shukla, M., Yoo, H., Evrard, Y. A., Doroshow, J. H., & Stevens, R. L. (2021). [Converting tabular data into images for deep learning with convolutional neural networks](https://doi.org/10.1038/s41598-021-90923-y). *Scientific Reports*, 11, 11325.<br>
<a id="ref-4"></a>
[4] Mena, G., Belanger, D., Linderman, S., & Snoek, J. (2018). [Learning Latent Permutations with Gumbel-Sinkhorn Networks](https://arxiv.org/abs/1802.08665). arXiv:1802.08665.<br>
<a id="ref-5"></a>
[5] Zaheer, M., Kottur, S., Ravanbakhsh, S., Poczos, B., Salakhutdinov, R., & Smola, A. (2017). [Deep Sets](https://arxiv.org/abs/1703.06114). arXiv:1703.06114.<br>
<a id="ref-6"></a>
[6] Lee, J., Lee, Y., Kim, J., Kosiorek, A. R., Choi, S., & Teh, Y. W. (2018). [Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks](https://arxiv.org/abs/1810.00825). arXiv:1810.00825.<br>
<a id="ref-7"></a>
[7] Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2017). [Graph Attention Networks](https://arxiv.org/abs/1710.10903). arXiv:1710.10903.<br>
<a id="ref-8"></a>
[8] Gómez-Martínez, V., Lara-Abelenda, F. J., Peiro-Corbacho, P., Chushig-Muzo, D., Granja, C., & Soguero-Ruiz, C. (2024). [LM-IGTD: a 2D image generator for low-dimensional and mixed-type tabular data to leverage the potential of convolutional neural networks](https://arxiv.org/abs/2406.14566). arXiv:2406.14566.<br>
<a id="ref-9"></a>
[9] Bazgir, O., Zhang, R., Dhruba, S. R., Rahman, R., Ghosh, S., & Pal, R. (2019). [REFINED (REpresentation of Features as Images with NEighborhood Dependencies): A novel feature representation for Convolutional Neural Networks](https://arxiv.org/abs/1912.05687). arXiv:1912.05687.

---

## Appendix A. Terminology

### A.1 Glossary

- **Data leakage**: test set 의 정보가 학습이나 전처리의 계산에 들어가는 것.
- **Feature embedding**: feature 의 번호를 학습 가능한 $m$ 차원 vector 로 바꾼 값.
- **Hill climbing**: 현재 해의 이웃 가운데 목적 함수를 개선하는 해로 옮기기를 개선이 없을 때까지 반복하는 탐색.
- **Hungarian algorithm**: 행과 열을 하나씩 짝지을 때 짝의 점수 합이 최대인 permutation matrix 를 구하는 algorithm.
- **Inducing point**: 모든 token 쌍 대신 token 과의 attention 을 계산하는, 개수가 고정된 학습 가능한 vector.
- **Kernel**: convolution layer 에서 이웃한 pixel 의 값에 곱해 더하는 작은 weight 행렬. 모든 위치에서 같은 값을 쓴다.
- **Kernel PCA**: 표본 사이의 kernel 함수 값으로 만든 행렬을 고유값 분해하여 비선형 주성분을 구하는 차원 축소. 여기의 kernel 함수는 CNN 의 kernel 과 다르다.
- **MDS**: multidimensional scaling. 점 사이의 거리와 저차원 좌표 사이의 거리의 차이를 최소화하는 좌표를 구하는 방법.
- **Permutation equivariance**: 원소의 순서를 바꾸면 출력의 순서도 똑같이 바뀌는 성질. $g(\mathbf{P}\mathbf{x}) = \mathbf{P}g(\mathbf{x})$.
- **Permutation invariance**: 원소의 순서를 바꾸어도 출력이 같은 성질. $g(\mathbf{P}\mathbf{x}) = g(\mathbf{x})$.
- **Permutation matrix**: 행마다, 열마다 1 이 하나씩 있고 나머지가 0 인 정사각 행렬.
- **t-SNE**: 고차원에서 점 쌍이 이웃일 확률과 저차원에서 이웃일 확률 사이의 Kullback-Leibler divergence 를 최소화하는 좌표를 구하는 차원 축소.

### A.2 Symbol Pronunciation

- $\mathcal{R}$: 영어로 "script R", 한국어로 "스크립트 알" 이라 읽는다.
- $\mathcal{L}$: 영어로 "script L", 한국어로 "스크립트 엘" 이라 읽는다.
- $\theta$: 영어로 "theta", 한국어로 "세타" 라 읽는다.
- $\phi$: 영어로 "phi", 한국어로 "파이" 라 읽는다.
- $\rho$: 영어로 "rho", 한국어로 "로" 라 읽는다.
- $\hat{y}$: 영어로 "y hat", 한국어로 "와이 햇" 이라 읽는다.
- $\overline{R^2}$: 영어로 "R squared bar", 한국어로 "알 제곱 바" 라 읽는다.
- $\mathbf{P}^{\ast}$: 영어로 "P star", 한국어로 "피 스타" 라 읽는다.
- $\mathbf{P}^{\top}$: 영어로 "P transpose", 한국어로 "피 트랜스포즈" 라 읽는다.
