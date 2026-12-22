# Machine Learning Architecture Taxonomy: Traditional ML, Shallow and Deep Neural Networks
Version 4 | Created: 2026-12-22 | Updated: 2026-12-22 17:35 CST<br>
총 718 줄 | 읽기 약 60 분 | 이해 약 3.5 시간 (이공계 학부 4학년 기준)

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Notation](#3-notation)
- [4. Assumptions](#4-assumptions)
- [5. Taxonomy and its Hierarchy](#5-taxonomy-and-its-hierarchy)
- [6. Traditional ML](#6-traditional-ml)
- [7. Neural Networks](#7-neural-networks)
    - [7.1 Network Definition](#71-network-definition)
    - [7.2 Shallow Neural Networks](#72-shallow-neural-networks)
    - [7.3 Deep Neural Networks](#73-deep-neural-networks)
- [8. Application](#8-application)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
    - [A.1 Glossary](#a1-glossary)
    - [A.2 Symbol Pronunciation](#a2-symbol-pronunciation)
- [Appendix B. Traditional ML Details](#appendix-b-traditional-ml-details)
    - [B.1 Linear Models](#b1-linear-models)
    - [B.2 Kernel-based Models](#b2-kernel-based-models)
    - [B.3 Tree-based Models](#b3-tree-based-models)
    - [B.4 Other Classical Models](#b4-other-classical-models)
- [Appendix C. Shallow Neural Network Details](#appendix-c-shallow-neural-network-details)
    - [C.1 XOR Problem](#c1-xor-problem)
    - [C.2 RBF Network](#c2-rbf-network)
- [Appendix D. Deep Neural Network Details](#appendix-d-deep-neural-network-details)
    - [D.1 Deep MLP](#d1-deep-mlp)
    - [D.2 Deep CNN](#d2-deep-cnn)
    - [D.3 Deep RNN](#d3-deep-rnn)
    - [D.4 Deep GNN](#d4-deep-gnn)
    - [D.5 Transformer](#d5-transformer)

## 1. Purpose

**Problem Statement**:

- Shallow 와 deep 을 나누는 hidden layer 개수가 문헌마다 달라, 같은 model 이 문서에 따라 다르게 분류된다.
- Neural network (NN), deep neural network (DNN), deep learning (DL) 이 같은 뜻으로 섞여 쓰인다.

**Goal**:

1. Machine learning model 을 traditional ML, single-layer NN, shallow NN, deep NN 가운데 하나로 분류한다.
2. Traditional ML 의 네 갈래와 deep NN 의 다섯 구조를 각각 하나의 표로 구분한다.
3. Shallow NN 과 deep NN 의 차이를 식과 representation 의 단계로 설명한다.
4. NN, shallow neural network (SNN), DNN, DL 을 구분하여 쓴다.

**Non-Goal**:

- 학습 식을 푸는 최적화 algorithm 과 hyperparameter 선택은 다루지 않는다.
- Model 사이의 예측 성능은 비교하지 않는다.

## 2. Summary

1. Machine learning model 은 traditional ML 과 NN 으로 나뉘고, NN 은 hidden layer 가 0 개이면 single-layer NN, 1 개이면 shallow NN, 2 개 이상이면 deep NN 이다 ([Fig 2](#fig-2)).
2. Traditional ML 의 네 갈래는 예측을 계산하는 방식으로 구분하고 ([Table 3](#table-3)), deep NN 의 다섯 구조는 node 하나를 계산할 때 쓰는 값의 범위로 구분한다 ([Table 5](#table-5)).
3. Shallow NN 은 representation 을 한 단계로 만들고, deep NN 은 앞 단계의 representation 으로 다음 단계의 representation 을 만든다 ([7.3](#73-deep-neural-networks)).
4. NN, SNN, DNN 은 architecture 의 이름이고, DL 은 DNN 을 중심으로 data 를 학습하는 방법과 연구 분야의 이름이다 ([Table 6](#table-6)).

## 3. Notation

본문과 Appendix 가 함께 쓰는 기호는 아래 Table 1 이다. Appendix 의 한 꼭지에서만 쓰는 기호는 그 꼭지에서 정의한다.

Table 1. Symbols

| Symbol             | Meaning                                                                     | Size                                            |
| :----------------: | :-------------------------------------------------------------------------: | :---------------------------------------------: |
| $N$                | 학습에 쓰는 행의 수                                                         | 양의 정수                                       |
| $\mathbf{x}$       | feature vector. $i$ 번째 행의 값은 $\mathbf{x}_i$                           | $\mathbb{R}^{n_0}$                              |
| $y_i$              | $i$ 번째 행의 target 값                                                     | scalar                                          |
| $\hat{\mathbf{y}}$ | target 의 예측값. Target 이 하나이면 $\hat{y}$                              | $\mathbb{R}^{n_{H+1}}$                          |
| $H$                | hidden layer 의 개수                                                        | 0 이상의 정수                                   |
| $l$                | layer 의 번호                                                               | $1, \ldots, H+1$                                |
| $n_l$              | $l$ 번째 layer 의 node 수. $n_0$ 은 feature 수, $n_{H+1}$ 은 output node 수 | 양의 정수                                       |
| $\mathbf{h}^{(l)}$ | $l$ 번째 hidden layer 의 출력. $\mathbf{h}^{(0)}$ 은 $\mathbf{x}$           | $\mathbb{R}^{n_l}$                              |
| $\mathbf{W}^{(l)}$ | $l$ 번째 layer 의 weight matrix                                             | $\mathbb{R}^{n_l \times n_{l-1}}$               |
| $\mathbf{b}^{(l)}$ | $l$ 번째 layer 의 bias vector                                               | $\mathbb{R}^{n_l}$                              |
| $\sigma_l$         | $l$ 번째 hidden layer 의 activation function                                | 원소별 함수                                     |
| $g$                | output layer 의 activation function                                         | $\mathbb{R}^{n_{H+1}} \to \mathbb{R}^{n_{H+1}}$ |

기호를 읽는 법은 [A.2](#a2-symbol-pronunciation) 에 있다.

## 4. Assumptions

Shallow 와 deep 을 나누는 layer 개수에는 합의된 값이 없다 [[1](#ref-1)], [[2](#ref-2)]. 이 문서는 실무에서 쓰는 기준을 골라 아래의 operational definition 으로 고정한다.

> **Definition: Shallow and deep neural networks**<br>
> Hidden layer 가 1 개인 NN 을 shallow NN, 2 개 이상인 NN 을 deep NN 이라 한다.

$H$ 는 다음 규칙으로 센다.

- Input layer 와 output layer 는 $H$ 에 넣지 않는다.
- 학습하는 weight 와 비선형 activation function 을 함께 갖는 중간 layer 만 센다. Pooling layer 처럼 학습하는 weight 가 없는 layer 는 세지 않는다.
- Recurrent neural network (RNN) 은 한 시점 안의 hidden layer 만 센다. 시간 방향으로 펼친 길이는 depth 에 넣지 않는다.

이 문서에서 SNN 은 shallow neural network 의 약어이다. 같은 약어가 spiking neural network 를 가리키는 문헌도 있으므로 [[3](#ref-3)], 문서에서 처음 쓸 때 원어를 함께 적는다.

## 5. Taxonomy and its Hierarchy

Machine learning architecture 는 model family, hidden layer 개수, architecture type 의 세 축으로 분류한다. 세 축은 아래 Fig 1 이다.

<img src="machine-learning-architecture-taxonomy-ko_fig/fig1.svg" width="606" style="max-width: 100%;" alt="Fig 1">

<a id="fig-1"></a>Fig 1. Axes of the taxonomy

- **Model family**: model 을 layer 의 합성으로 정의하면 NN, 그 밖의 방법으로 정의하면 traditional ML 이다.
- **Hidden layers**: NN 에만 적용하는 축이다. $H$ 는 0 이상의 정수이므로 $H = 0$, $H = 1$, $H \ge 2$ 의 세 범주는 서로 겹치지 않고 모든 NN 을 포함한다.
- **Architecture type**: layer 안의 연결 방식이다. Multilayer perceptron (MLP), convolutional neural network (CNN), RNN, graph neural network (GNN), Transformer 의 다섯 가지로 나눈다.

Model family 와 hidden layer 개수를 차례로 적용한 계층은 아래 Fig 2 이다.

<img src="machine-learning-architecture-taxonomy-ko_fig/fig2.svg" width="606" style="max-width: 100%;" alt="Fig 2">

<a id="fig-2"></a>Fig 2. Hierarchy of machine learning models

제목의 세 종류를 비교하면 아래 Table 2 이다.

<a id="table-2"></a>Table 2. Comparison of traditional ML, shallow and deep neural networks

| Aspect                          | Traditional ML                                 | Shallow NN                           | Deep NN                                   |
| :-----------------------------: | :--------------------------------------------: | :----------------------------------: | :---------------------------------------: |
| Hidden layers                   | 없음                                           | 1                                    | 2 이상                                    |
| Representation learning         | 없음                                           | 단일 단계                            | 다단계                                    |
| Feature representation          | 주어진 feature 또는 고정된 kernel              | 단일 수준                            | 계층적 수준                               |
| Complex function representation | 함수의 형태를 바꿈                             | 주로 width 확장                      | depth 와 width 확장                       |
| Representative models           | Linear regression, SVM, Random forest, XGBoost | Single-hidden-layer MLP, RBF network | Deep MLP, Deep CNN, Deep GNN, Transformer |
| Section                         | [6](#6-traditional-ml)                         | [7.2](#72-shallow-neural-networks)   | [7.3](#73-deep-neural-networks)           |

Single-layer NN 은 hidden layer 가 없어 representation 을 학습하지 않으므로 표에서 뺐다. Deep 이 붙은 이름은 $H \ge 2$ 인 model 만 가리킨다.

## 6. Traditional ML

Traditional ML 은 예측을 계산하는 방식에 따라 네 갈래로 나눈다. 앞의 세 갈래에 들지 않는 model 은 모두 넷째 갈래에 두므로 빠지는 model 이 없다. 네 갈래의 비교는 아래 Table 3 이다.

<a id="table-3"></a>Table 3. Comparison of traditional ML models

| Group                  | Examples                               | Prediction                     | Decision boundary     | Details                           |
| :--------------------: | :------------------------------------: | :----------------------------: | :-------------------: | :-------------------------------: |
| Linear models          | Linear regression, Logistic regression | feature 의 가중합              | hyperplane            | [B.1](#b1-linear-models)          |
| Kernel-based models    | SVM                                    | 학습 행과의 유사도를 가중한 합 | kernel 에 따른 곡면   | [B.2](#b2-kernel-based-models)    |
| Tree-based models      | Random forest, XGBoost                 | 나눈 영역마다 상수             | 축에 수직인 면의 조합 | [B.3](#b3-tree-based-models)      |
| Other classical models | k-NN, Naive Bayes                      | model 마다 다름                | model 마다 다름       | [B.4](#b4-other-classical-models) |

같은 data 에 네 model 을 학습시켜 decision boundary 를 그리면 아래 Fig 3 이다.

<img src="machine-learning-architecture-taxonomy-ko_fig/fig3.svg" width="606" style="max-width: 100%;" alt="Fig 3">

<a id="fig-3"></a>Fig 3. Decision boundaries of traditional ML models on the same data

점은 학습에 쓴 120 개 행, 검은 선은 decision boundary, 배경색은 예측한 class 이다. Logistic regression 의 경계는 직선이어서 휘어진 두 class 를 나누지 못한다. SVM 의 경계는 매끄러운 곡선이고, random forest 의 경계는 가로선과 세로선으로 이어진 계단 모양이다. k-NN 의 경계는 가까운 점의 배치를 따라간다.

Data 는 scikit-learn 1.9.0 의 `make_moons(n_samples=120, noise=0.25, random_state=0)` 이다. 설정은 SVM 이 `C=1, gamma=1`, random forest 가 `n_estimators=100, random_state=0`, k-NN 이 `n_neighbors=5` 이고, logistic regression 은 기본값이다.

## 7. Neural Networks

NN 은 affine transformation 과 activation function 으로 이루어진 layer 를 차례로 합성한 함수이다. Shallow NN 과 deep NN 은 식이 같고 $H$ 만 다르다.

### 7.1 Network Definition

첫 layer 에 들어가는 값은 feature vector 이다.

```math
\mathbf{h}^{(0)} = \mathbf{x} \hspace{19em} (1)
```

$l$ 번째 hidden layer 는 바로 앞 layer 의 출력을 받아 affine transformation 과 activation function 을 차례로 적용한다.

```math
\mathbf{h}^{(l)} = \sigma_l\left(\mathbf{W}^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right), \quad l = 1, \ldots, H \hspace{10em} (2)
```

Output layer 는 마지막 hidden layer 의 출력으로 target 의 예측값을 계산한다.

```math
\hat{\mathbf{y}} = g\left(\mathbf{W}^{(H+1)}\mathbf{h}^{(H)} + \mathbf{b}^{(H+1)}\right) \hspace{14em} (3)
```

NN 의 분류는 $H$ 하나로 정해진다.

```math
\mathrm{class}(H) = \begin{cases} \text{Single-layer NN} & H = 0 \\ \text{Shallow NN} & H = 1 \\ \text{Deep NN} & H \ge 2 \end{cases} \hspace{13em} (4)
```

$H$ 가 0, 1, 3 인 fully connected network 는 아래 Fig 4 이다.

<img src="machine-learning-architecture-taxonomy-ko_fig/fig4.svg" width="606" style="max-width: 100%;" alt="Fig 4">

<a id="fig-4"></a>Fig 4. Fully connected networks with zero, one and three hidden layers

세 network 는 모두 input node 가 4 개, output node 가 3 개이고, hidden layer 의 node 는 5 개씩이다. 원은 node, 선은 weight 이다. Input layer 와 output layer 를 포함한 layer 수는 $H + 2$ 이며, 분류별 값은 아래 Table 4 이다.

<a id="table-4"></a>Table 4. Number of layers by class

| Class           | Hidden layers | Layers including input and output |
| :-------------: | :-----------: | :-------------------------------: |
| Single-layer NN | 0             | 2                                 |
| Shallow NN      | 1             | 3                                 |
| Deep NN         | 2 이상        | 4 이상                            |

- Weight 는 선 하나하나에 붙은 숫자 값이고, layer 로 들어오는 선의 수는 그 layer 가 가진 weight 의 개수이다.
- Input layer 는 들어오는 선이 없으므로 weight 를 갖지 않는다.
- [Fig 4](#fig-4) (a) 에서 weight 를 가진 layer 는 output layer 1 개이고, weight 는 $4 \times 3 = 12$ 개이다.
- [Fig 4](#fig-4) (b) 에서 weight 를 가진 layer 는 2 개이고, weight 는 hidden 1 에 $4 \times 5 = 20$ 개, output layer 에 $5 \times 3 = 15$ 개이다.
- [Fig 4](#fig-4) (c) 에서 weight 를 가진 layer 는 4 개이고, weight 는 hidden 1 에 $4 \times 5 = 20$ 개, hidden 2 와 hidden 3 에 각각 $5 \times 5 = 25$ 개, output layer 에 $5 \times 3 = 15$ 개이다.

Single-layer NN 의 이름은 weight 를 가진 layer 를 센 것이다. Weight 를 가진 layer 는 $H + 1$ 개이므로 $H = 0$ 이면 1 개이다.

$H = 0$ 이면 식 (1) 과 식 (3) 에서 $\hat{\mathbf{y}} = g(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)})$ 이다. $g$ 가 항등 함수이면 이 식은 linear regression 의 식과 같다. 같은 함수가 linear model 과 single-layer NN 양쪽에 해당하므로, 이 문서는 linear regression 이라는 이름으로 쓴 model 을 traditional ML 로 분류한다.

### 7.2 Shallow Neural Networks

Shallow NN 은 $H = 1$ 이므로 representation 이 $\mathbf{h}^{(1)}$ 하나이다. Feature 에서 한 번 변환한 값이 바로 output layer 로 간다.

- **Hidden layer 의 역할**: hidden layer 는 feature 공간에서 직선으로 나눌 수 없는 class 를 나눌 수 있는 위치로 옮긴다. XOR 은 $H = 0$ 인 network 로 풀 수 없고, node 가 2 개인 hidden layer 하나로 풀린다 ([C.1](#c1-xor-problem)).
- **Width 의 역할**: activation function 이 locally bounded, piecewise continuous 이고 다항식이 아니면, hidden layer 가 1 개인 network 도 node 수를 늘려 compact set 위의 연속 함수를 원하는 정확도로 근사한다 [[4](#ref-4)]. $H = 1$ 로 고정된 shallow NN 에서 늘릴 수 있는 것은 width 이다.

Shallow NN 의 예는 single-hidden-layer MLP 와 radial basis function (RBF) network 이다. RBF network 는 식 (2) 대신 중심 vector 와의 거리로 hidden node 를 계산한다 ([C.2](#c2-rbf-network)).

### 7.3 Deep Neural Networks

Deep NN 과 shallow NN 의 핵심 차이는 hierarchical representation learning 이다. $f_l$ 을 식 (2) 의 $l$ 번째 layer 가 하는 계산이라 하고 식 (2) 를 되풀이해 대입하면, $l$ 번째 representation 은 앞의 모든 layer 를 합성한 함수이다.

```math
\mathbf{h}^{(l)} = \left(f_l \circ f_{l-1} \circ \cdots \circ f_1\right)(\mathbf{x}) \hspace{15em} (5)
```

- **Representation 의 단계**: $H \ge 2$ 이므로 $\mathbf{h}^{(2)}$ 부터는 앞 단계의 representation 을 다시 변환한 값이다. Layer 가 이어지면서 여러 수준의 추상화가 학습된다 [[5](#ref-5)].
- **Depth 의 역할**: 임의의 양의 정수 $k$ 에 대해, layer 가 $\Theta(k^3)$ 개이고 layer 마다 node 수가 일정한 network 가운데 layer 가 $\mathcal{O}(k)$ 개인 network 로 근사하려면 node 가 $\Omega(2^k)$ 개 필요한 것이 있다 [[6](#ref-6)]. $k$ 가 커지면 $2^k$ 이 $k^3$ 보다 빠르게 증가하므로, 이 함수를 근사하는 데 필요한 node 수는 layer 가 많은 network 가 더 적다.
- **비선형성의 조건**: affine transformation 의 합성은 affine transformation 하나와 같다. Hidden layer 의 activation function 이 모두 항등 함수이면 network 전체가 affine transformation 하나에 $g$ 를 적용한 함수가 되므로, [꼭지 4](#4-assumptions) 에서 비선형 activation function 을 갖는 layer 만 $H$ 에 센다.

Deep NN 의 다섯 구조는 $l$ 번째 layer 의 node 하나를 계산할 때 쓰는 값의 범위로 구분한다. 비교는 아래 Table 5 이다.

<a id="table-5"></a>Table 5. Comparison of deep neural network architectures

| Architecture | Values used for one node                     | Shared weights | Data form                     | Details                |
| :----------: | :------------------------------------------: | :------------: | :---------------------------: | :--------------------: |
| Deep MLP     | 앞 layer 의 모든 node                        | 없음           | 표                            | [D.1](#d1-deep-mlp)    |
| Deep CNN     | 앞 layer 에서 이웃한 위치                    | 모든 위치      | image, 일정한 간격의 sequence | [D.2](#d2-deep-cnn)    |
| Deep RNN     | 같은 시점의 앞 layer 와 앞 시점의 같은 layer | 모든 시점      | sequence                      | [D.3](#d3-deep-rnn)    |
| Deep GNN     | graph 에서 edge 로 이어진 node 와 자신       | 모든 node      | graph                         | [D.4](#d4-deep-gnn)    |
| Transformer  | 앞 layer 의 모든 위치                        | 모든 위치      | sequence, 집합                | [D.5](#d5-transformer) |

MLP 와 Transformer 는 모두 앞 layer 전체를 쓰지만 weight 를 정하는 방법이 다르다. MLP 의 weight 는 학습이 끝나면 고정된 값이고, Transformer 가 위치마다 곱하는 weight 는 행마다 그 행의 값으로 계산된다.

## 8. Application

NN, SNN, DNN 은 architecture 를, DL 은 learning paradigm 을 가리킨다. 네 용어의 구분은 아래 Table 6 이다.

<a id="table-6"></a>Table 6. Scope of each term

| Term  | Kind              | Scope                                             |
| :---: | :---------------: | :-----------------------------------------------: |
| NN    | Architecture      | NN architecture 전체                              |
| SNN   | Architecture      | depth 가 얕은 NN architecture                     |
| DNN   | Architecture      | depth 가 깊은 NN architecture                     |
| DL    | Learning paradigm | DNN 을 중심으로 data 를 학습하는 방법과 연구 분야 |

CNN, GNN, MLP 는 architecture type 이므로 이름만으로 shallow 와 deep 이 정해지지 않는다. Convolutional layer 가 1 개이고 다른 hidden layer 가 없는 CNN 은 shallow NN 이고, convolutional layer 가 2 개 이상인 CNN 은 deep NN 이다.

기술 문서에서 model 을 분류할 때는 다음 차례를 따른다.

1. [꼭지 4](#4-assumptions) 의 operational definition 과 $H$ 를 세는 규칙을 문서 앞부분에 적는다.
2. Model 이 layer 의 합성으로 정의되는지 확인하여 traditional ML 과 NN 을 가른다.
3. Traditional ML 이면 [Table 3](#table-3) 의 네 갈래 가운데 하나를 적는다.
4. NN 이면 $H$ 를 세고 식 (4) 로 분류한다.
5. Deep NN 이면 [Table 5](#table-5) 의 architecture type 을 붙여 deep CNN, deep GNN 처럼 적는다.

Operational definition 을 적지 않으면 $H = 2$ 인 model 을 shallow 로 보는 독자와 deep 으로 보는 독자가 같은 문서를 다르게 읽는다.

## References

<a id="ref-1"></a>
[1] Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep Learning, Chapter 1](https://www.deeplearningbook.org/contents/intro.html). MIT Press. ISBN 978-0-262-03561-3.<br>
<a id="ref-2"></a>
[2] Schmidhuber, J. (2015). [Deep learning in neural networks: An overview](https://doi.org/10.1016/j.neunet.2014.09.003). *Neural Networks*, 61, 85–117.<br>
<a id="ref-3"></a>
[3] Maass, W. (1997). [Networks of spiking neurons: The third generation of neural network models](https://doi.org/10.1016/S0893-6080(97)00011-7). *Neural Networks*, 10(9), 1659–1671.<br>
<a id="ref-4"></a>
[4] Leshno, M., Lin, V. Y., Pinkus, A., & Schocken, S. (1993). [Multilayer feedforward networks with a nonpolynomial activation function can approximate any function](https://doi.org/10.1016/S0893-6080(05)80131-5). *Neural Networks*, 6(6), 861–867.<br>
<a id="ref-5"></a>
[5] LeCun, Y., Bengio, Y., & Hinton, G. (2015). [Deep learning](https://doi.org/10.1038/nature14539). *Nature*, 521(7553), 436–444.<br>
<a id="ref-6"></a>
[6] Telgarsky, M. (2016). [Benefits of depth in neural networks](https://arxiv.org/abs/1602.04485). arXiv:1602.04485.<br>
<a id="ref-7"></a>
[7] Hastie, T., Tibshirani, R., & Friedman, J. (2009). [The Elements of Statistical Learning](https://doi.org/10.1007/978-0-387-84858-7). Springer. ISBN 978-0-387-84857-0.<br>
<a id="ref-8"></a>
[8] Cortes, C., & Vapnik, V. (1995). [Support-vector networks](https://doi.org/10.1007/BF00994018). *Machine Learning*, 20(3), 273–297.<br>
<a id="ref-9"></a>
[9] Breiman, L. (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324). *Machine Learning*, 45(1), 5–32.<br>
<a id="ref-10"></a>
[10] Chen, T., & Guestrin, C. (2016). [XGBoost: A Scalable Tree Boosting System](https://doi.org/10.1145/2939672.2939785). *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.<br>
<a id="ref-11"></a>
[11] Cover, T., & Hart, P. (1967). [Nearest neighbor pattern classification](https://doi.org/10.1109/TIT.1967.1053964). *IEEE Transactions on Information Theory*, 13(1), 21–27.<br>
<a id="ref-12"></a>
[12] Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep Learning, Chapter 6](https://www.deeplearningbook.org/contents/mlp.html). MIT Press. ISBN 978-0-262-03561-3.<br>
<a id="ref-13"></a>
[13] Park, J., & Sandberg, I. W. (1991). [Universal Approximation Using Radial-Basis-Function Networks](https://doi.org/10.1162/neco.1991.3.2.246). *Neural Computation*, 3(2), 246–257.<br>
<a id="ref-14"></a>
[14] LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). [Gradient-based learning applied to document recognition](https://doi.org/10.1109/5.726791). *Proceedings of the IEEE*, 86(11), 2278–2324.<br>
<a id="ref-15"></a>
[15] Elman, J. L. (1990). [Finding Structure in Time](https://doi.org/10.1207/s15516709cog1402_1). *Cognitive Science*, 14(2), 179–211.<br>
<a id="ref-16"></a>
[16] Kipf, T. N., & Welling, M. (2017). [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907). arXiv:1609.02907.<br>
<a id="ref-17"></a>
[17] Li, Q., Han, Z., & Wu, X.-M. (2018). [Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning](https://arxiv.org/abs/1801.07606). arXiv:1801.07606.<br>
<a id="ref-18"></a>
[18] Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). arXiv:1706.03762.

---

## Appendix A. Terminology

### A.1 Glossary

- **activation function**: affine transformation 의 결과에 원소별로 적용하는 함수. ReLU 는 $\max(0, z)$ 이다.
- **affine transformation**: 행렬 $\mathbf{A}$ 와 vector $\mathbf{c}$ 로 정해지는 함수 $\mathbf{z} \mapsto \mathbf{A}\mathbf{z} + \mathbf{c}$.
- **bootstrap**: $N$ 개 행에서 중복을 허용하여 $N$ 개 행을 뽑는 것.
- **CNN**: convolutional neural network. 같은 weight 를 위치마다 되풀이해 쓰는 convolution 을 layer 의 연산으로 하는 NN.
- **decision boundary**: 예측한 class 가 바뀌는 feature 공간의 경계.
- **decision tree**: feature 하나와 threshold 의 비교로 공간을 차례로 나누고, 나뉜 영역마다 예측값 하나를 주는 함수.
- **depth**: layer 를 합성한 횟수. 이 문서에서는 hidden layer 의 개수로 잰다.
- **fully connected network**: 이웃한 두 layer 의 모든 node 쌍이 weight 로 이어진 NN.
- **GNN**: graph neural network. Node 의 representation 을 이웃 node 의 representation 을 합한 값으로 갱신하는 NN.
- **hidden layer**: input layer 와 output layer 사이의 layer.
- **hierarchical representation learning**: $l$ 번째 representation 을 $l-1$ 번째 representation 의 함수로 학습하는 것.
- **hyperplane**: $\mathbf{w}^\top\mathbf{x} + b = 0$ 을 만족하는 점의 집합. Feature 가 2 개이면 직선이다.
- **k-NN**: k-nearest neighbors. 거리가 가장 가까운 $k$ 개 행의 target 으로 평균이나 다수결을 구해 예측하는 model.
- **kernel**: 두 vector 를 받아 어떤 feature 공간에서의 내적을 돌려주는 함수.
- **linear regression**: 예측값이 $\mathbf{w}^\top\mathbf{x} + b$ 이고, 잔차 제곱합을 최소로 하는 $\mathbf{w}$ 와 $b$ 를 구하는 model.
- **logistic regression**: $\mathbf{w}^\top\mathbf{x} + b$ 에 sigmoid function 을 적용한 값을 class 1 의 확률로 쓰는 model.
- **margin**: decision boundary 와 가장 가까운 학습 행 사이의 거리.
- **MLP**: multilayer perceptron. Hidden layer 가 1 개 이상인 fully connected network.
- **naive Bayes**: class 가 정해지면 feature 가 서로 독립이라고 가정하고 Bayes 정리로 class 확률을 구하는 model.
- **odds**: 확률 $p$ 에 대해 $p / (1 - p)$.
- **operational definition**: 대상을 재거나 세는 절차로 정한 정의.
- **random forest**: bootstrap 표본마다 학습한 decision tree 의 예측을 평균하거나 다수결로 합한 model.
- **RBF network**: radial basis function network. Hidden node 의 출력이 feature vector 와 중심 vector 사이의 거리에 대한 함수이고, 그 출력의 가중합으로 예측하는 NN.
- **representation**: layer 가 feature vector 를 변환해 얻은 vector.
- **RNN**: recurrent neural network. 현재 시점의 hidden state 를 현재 시점의 feature 와 앞 시점의 hidden state 로 계산하는 NN.
- **self-attention**: 한 sequence 안의 모든 위치 쌍에서 유사도를 구하고, 그 유사도로 각 위치의 값을 가중 평균하는 연산.
- **sigmoid function**: $1 / (1 + e^{-z})$.
- **softmax**: vector $\mathbf{z}$ 의 $j$ 번째 원소를 $e^{z_j} / \sum_k e^{z_k}$ 로 바꾸는 함수. 결과의 합은 1 이다.
- **SVM**: support vector machine. 두 class 사이의 margin 을 최대로 하는 hyperplane 을 구하는 model.
- **Transformer**: self-attention 과 위치마다 적용하는 MLP 를 layer 로 쌓은 NN.
- **width**: hidden layer 하나의 node 수.
- **XGBoost**: 앞 단계까지의 loss 를 줄이도록 decision tree 를 하나씩 더하는 gradient boosting 의 구현.
- **XOR**: exclusive or. 두 값이 서로 다르면 1, 같으면 0 인 연산.

### A.2 Symbol Pronunciation

- $\sigma$: 영어로 "sigma", 한국어로 "시그마" 라 읽는다.
- $\hat{\mathbf{y}}$: 영어로 "y hat", 한국어로 "와이 햇" 이라 읽는다.
- $\mathbb{R}^{n}$: 영어로 "R n", 한국어로 "알 엔" 이라 읽는다.
- $\circ$: 영어로 "composed with", 한국어로 "합성" 이라 읽는다.
- $\Theta$: 영어로 "big theta", 한국어로 "빅 세타" 라 읽는다.
- $\mathcal{O}$: 영어로 "big O", 한국어로 "빅 오" 라 읽는다.
- $\Omega$: 영어로 "big omega", 한국어로 "빅 오메가" 라 읽는다.
- $\xi$: 영어로 "xi", 한국어로 "크사이" 라 읽는다.
- $\kappa$: 영어로 "kappa", 한국어로 "카파" 라 읽는다.
- $\eta$: 영어로 "eta", 한국어로 "에타" 라 읽는다.
- $\lVert \mathbf{w} \rVert$: 영어로 "norm of w", 한국어로 "w 의 노름" 이라 읽는다.

## Appendix B. Traditional ML Details

### B.1 Linear Models

#### What

Linear model 은 feature 의 가중합으로 예측한다. Target 이 연속값이면 linear regression, class 이면 logistic regression 을 쓴다 [[7](#ref-7)]. Target 또는 log odds 가 feature 에 대해 선형이라고 가정한다.

#### How

Weight vector $\mathbf{w} \in \mathbb{R}^{n_0}$ 와 bias $b$ 로 linear regression 의 예측값을 계산한다.

```math
\hat{y} = \mathbf{w}^\top\mathbf{x} + b \hspace{19em} (6)
```

학습은 잔차 제곱합을 최소로 하는 $\mathbf{w}$ 와 $b$ 를 구하는 것이다.

```math
\min_{\mathbf{w}, b} \sum_{i=1}^{N} \left(y_i - \mathbf{w}^\top\mathbf{x}_i - b\right)^2 \hspace{15em} (7)
```

Logistic regression 은 같은 가중합에 sigmoid function 을 적용하여 class 1 의 확률 $p(\mathbf{x})$ 를 계산한다.

```math
p(\mathbf{x}) = \frac{1}{1 + \exp\left(-(\mathbf{w}^\top\mathbf{x} + b)\right)} \hspace{15em} (8)
```

$y_i$ 를 0 또는 1 로 두고 negative log-likelihood 를 최소로 한다.

```math
\min_{\mathbf{w}, b} -\sum_{i=1}^{N} \left[ y_i \log p(\mathbf{x}_i) + (1 - y_i) \log\left(1 - p(\mathbf{x}_i)\right) \right] \hspace{9em} (9)
```

#### Interpretation

- Linear regression 에서 $\mathbf{w}$ 의 $j$ 번째 원소 $w_j$ 는 다른 feature 를 고정하고 $j$ 번째 feature 를 1 늘렸을 때 예측값의 변화이다.
- Logistic regression 에서는 같은 변화로 odds 가 $e^{w_j}$ 배가 된다.
- $p(\mathbf{x}) = 0.5$ 는 $\mathbf{w}^\top\mathbf{x} + b = 0$ 과 같으므로 decision boundary 가 hyperplane 이다. Class 가 휘어진 경계로 나뉘면 맞지 않는다 ([Fig 3](#fig-3) (a)).
- Feature 사이의 상관이 높으면 $w_j$ 의 분산이 커져, 부호와 크기로 feature 의 영향을 읽을 수 없다.

### B.2 Kernel-based Models

#### What

Kernel-based model 은 새 행과 학습 행의 유사도로 예측한다. 대표 model 은 support vector machine (SVM) 이다 [[8](#ref-8)]. Kernel 이 나타내는 feature 공간에서 두 class 가 hyperplane 으로 나뉜다고 가정하고, 나뉘지 않는 행은 slack variable 로 허용한다.

#### How

Target 을 $y_i \in \lbrace -1, 1 \rbrace$ 로 두고, $\phi$ 를 feature vector 를 kernel 의 feature 공간으로 옮기는 함수라 한다. SVM 은 margin 을 넓히면서 위반을 줄이는 값을 구한다. $C \gt 0$ 은 위반에 주는 벌점이고, $\xi_i$ 는 $i$ 번째 행의 slack variable 이다.

```math
\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2}\lVert \mathbf{w} \rVert^2 + C \sum_{i=1}^{N} \xi_i \hspace{15em} (10)
```

모든 행은 다음 제약을 만족해야 한다.

```math
y_i\left(\mathbf{w}^\top\phi(\mathbf{x}_i) + b\right) \ge 1 - \xi_i, \quad \xi_i \ge 0 \hspace{13em} (11)
```

식 (10) 의 dual problem 을 풀면 $\phi$ 를 계산하지 않고 kernel $\kappa(\mathbf{x}, \mathbf{x}') = \phi(\mathbf{x})^\top\phi(\mathbf{x}')$ 만으로 예측할 수 있다. $\alpha_i \ge 0$ 은 dual problem 의 해이다.

```math
\hat{y} = \mathrm{sign}\left(\sum_{i=1}^{N} \alpha_i y_i \kappa(\mathbf{x}_i, \mathbf{x}) + b\right) \hspace{14em} (12)
```

RBF kernel 은 두 행이 가까울수록 1 에 가깝다. $\gamma \gt 0$ 은 유사도가 거리에 따라 줄어드는 속도이다.

```math
\kappa(\mathbf{x}, \mathbf{x}') = \exp\left(-\gamma \lVert \mathbf{x} - \mathbf{x}' \rVert^2\right) \hspace{14em} (13)
```

#### Interpretation

- $\alpha_i \gt 0$ 인 행이 support vector 이다. $\alpha_i = 0$ 인 행을 지우고 다시 학습해도 decision boundary 는 바뀌지 않는다.
- 식 (12) 의 괄호 안의 값은 부호가 class 이고, 확률이 아니다.
- 식 (13) 은 거리로 계산하므로 단위가 큰 feature 가 값을 좌우한다. 학습 전에 feature 를 표준화한다.
- Kernel matrix 의 원소가 $N^2$ 개이므로, 행이 많으면 계산량이 학습을 제한한다.

### B.3 Tree-based Models

#### What

Tree-based model 은 feature 공간을 나눈 영역마다 상수로 예측하는 decision tree 를 여러 개 결합한다. Random forest 는 서로 다르게 학습한 tree 를 평균하고 [[9](#ref-9)], XGBoost 는 앞 tree 의 오차를 줄이는 tree 를 차례로 더한다 [[10](#ref-10)].

#### How

영역 $R_1, \ldots, R_J$ 와 영역마다의 상수 $c_j$ 로 decision tree 하나의 예측값을 계산한다. $\mathbf{1}(\cdot)$ 은 조건이 참이면 1, 거짓이면 0 이다.

```math
f(\mathbf{x}) = \sum_{j=1}^{J} c_j \mathbf{1}(\mathbf{x} \in R_j) \hspace{16em} (14)
```

잔차 제곱합을 줄이는 회귀 tree 에서 $c_j$ 는 $R_j$ 에 든 학습 행의 target 평균이다.

Random forest 는 bootstrap 표본마다 tree $f_m$ 을 학습하고, 분기마다 무작위로 고른 feature 가운데에서 나눌 feature 를 정한다. 회귀의 예측값은 tree $M$ 개의 평균이다.

```math
\hat{y} = \frac{1}{M} \sum_{m=1}^{M} f_m(\mathbf{x}) \hspace{17em} (15)
```

XGBoost 는 $m - 1$ 번째까지의 예측값에 tree $f_m$ 을 더한다. $\eta \in (0, 1]$ 은 tree 하나의 반영 비율이다.

```math
\hat{y}^{(m)} = \hat{y}^{(m-1)} + \eta f_m(\mathbf{x}) \hspace{16em} (16)
```

$f_m$ 은 loss $\ell$ 과 tree 의 복잡도 $\Omega(f_m)$ 의 합을 줄이도록 학습한다. $\Omega(f_m)$ 은 영역의 수와 영역별 상수의 제곱합이 클수록 커진다.

```math
\min_{f_m} \sum_{i=1}^{N} \ell\left(y_i, \hat{y}_i^{(m-1)} + f_m(\mathbf{x}_i)\right) + \Omega(f_m) \hspace{12em} (17)
```

#### Interpretation

- 분기는 feature 하나와 threshold 의 비교이므로 decision boundary 가 축에 수직인 면으로 이루어진다 ([Fig 3](#fig-3) (c)). 같은 이유로 feature 의 단위를 바꾸어도 나누는 순서가 바뀌지 않아 표준화가 필요 없다.
- 영역마다 예측값이 상수이므로, 학습 data 의 범위를 벗어난 방향으로는 예측값이 더 변하지 않는다. Target 이 학습 범위 밖으로 계속 증가하는 data 에는 맞지 않는다.
- Random forest 는 tree 를 늘려도 평균이 수렴하고, XGBoost 는 tree 를 늘릴수록 학습 loss 를 계속 줄이므로 validation loss 로 tree 수를 정한다.

### B.4 Other Classical Models

#### What

k-NN 은 가까운 행의 target 으로 예측하고 [[11](#ref-11)], naive Bayes 는 class 마다의 feature 분포로 예측한다 [[7](#ref-7)]. k-NN 은 가까운 행의 target 이 비슷하다고 가정하고, naive Bayes 는 class 가 정해지면 feature 가 서로 독립이라고 가정한다.

#### How

$\mathcal{N}_k(\mathbf{x})$ 를 $\mathbf{x}$ 와 거리가 가장 가까운 학습 행 $k$ 개의 번호 집합이라 하면, k-NN 회귀의 예측값은 target 의 평균이다. 분류에서는 평균 대신 다수결을 쓴다.

```math
\hat{y} = \frac{1}{k} \sum_{i \in \mathcal{N}_k(\mathbf{x})} y_i \hspace{17em} (18)
```

Naive Bayes 는 class $c$ 의 비율 $P(c)$ 와, class $c$ 안에서 feature vector 의 원소 $x_j$ 가 갖는 확률 $p(x_j \mid c)$ 를 학습 data 에서 추정하고 둘의 곱이 가장 큰 class 를 고른다.

```math
\hat{y} = \underset{c}{\mathrm{argmax}} \; P(c) \prod_{j=1}^{n_0} p(x_j \mid c) \hspace{15em} (19)
```

#### Interpretation

- k-NN 은 학습 때 계산하는 값이 없고 예측할 때 모든 학습 행과의 거리를 계산한다. $k$ 가 작으면 경계가 행 하나하나를 따라가고, $k = N$ 이면 모든 예측값이 전체 평균이다.
- k-NN 도 거리로 계산하므로 학습 전에 feature 를 표준화한다.
- Naive Bayes 에서 feature 사이의 상관이 높으면 같은 정보를 여러 번 곱하게 되어, 계산한 class 확률이 0 이나 1 쪽으로 치우친다.

## Appendix C. Shallow Neural Network Details

### C.1 XOR Problem

#### What

XOR 은 single-layer NN 으로 풀 수 없고 shallow NN 으로 풀리는 가장 작은 예이다. 행은 $(0, 0)$, $(1, 0)$, $(0, 1)$, $(1, 1)$ 의 네 개이고, 두 feature 의 값이 다르면 target 이 1, 같으면 0 이다.

#### How

$H = 0$ 인 network 는 $w_1 x_1 + w_2 x_2 + b$ 가 0 보다 크면 1, 0 이하이면 0 으로 분류한다. 네 행을 모두 맞히려면 다음 네 조건이 필요하다.

- $(0, 0)$ 의 target 이 0 이므로 $b \le 0$ 이다.
- $(1, 0)$ 의 target 이 1 이므로 $w_1 + b \gt 0$ 이다.
- $(0, 1)$ 의 target 이 1 이므로 $w_2 + b \gt 0$ 이다.
- $(1, 1)$ 의 target 이 0 이므로 $w_1 + w_2 + b \le 0$ 이다.

둘째와 셋째 조건을 더하면 $w_1 + w_2 + 2b \gt 0$, 곧 $w_1 + w_2 + b \gt -b$ 이다. 첫째 조건에서 $-b \ge 0$ 이므로 $w_1 + w_2 + b \gt 0$ 이고, 이는 넷째 조건과 모순이다. 따라서 네 행을 모두 맞히는 $w_1$, $w_2$, $b$ 는 없다.

Node 가 2 개인 hidden layer 를 두면 풀린다. 아래 weight 는 문헌의 해이다 [[12](#ref-12)].

```math
\mathbf{h}^{(1)} = \max\left(0, \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}\mathbf{x} + \begin{bmatrix} 0 \\ -1 \end{bmatrix}\right) \hspace{14em} (20)
```

```math
\hat{y} = \begin{bmatrix} 1 & -2 \end{bmatrix}\mathbf{h}^{(1)} \hspace{18em} (21)
```

네 행을 식 (20) 과 식 (21) 에 넣은 값은 아래 Table 7 이다. $h_1$ 과 $h_2$ 는 $\mathbf{h}^{(1)}$ 의 두 원소이다.

<a id="table-7"></a>Table 7. XOR computed by one hidden layer

| $x_1$ | $x_2$ | $h_1$ | $h_2$ | $\hat{y}$ | XOR   |
| :---: | :---: | :---: | :---: | :-------: | :---: |
| 0     | 0     | 0     | 0     | 0         | 0     |
| 1     | 0     | 1     | 0     | 1         | 1     |
| 0     | 1     | 1     | 0     | 1         | 1     |
| 1     | 1     | 2     | 1     | 0         | 0     |

Feature 공간과 hidden layer 의 출력을 나란히 그리면 아래 Fig 5 이다.

<img src="machine-learning-architecture-taxonomy-ko_fig/fig5.svg" width="606" style="max-width: 100%;" alt="Fig 5">

<a id="fig-5"></a>Fig 5. XOR before and after the hidden layer

괄호 안의 값은 두 그림 모두 원래의 $(x_1, x_2)$ 이다. 점선은 $h_1 - 2h_2 = 0.5$ 이다.

#### Interpretation

- (a) 에서는 어떤 직선도 두 색을 나누지 못한다. (b) 에서는 hidden layer 가 $(1, 0)$ 과 $(0, 1)$ 을 한 점으로 모아 점선 하나로 나뉜다.
- Output layer 는 $H = 0$ 인 network 와 같은 선형 경계를 쓴다. 달라진 것은 output layer 에 들어가는 representation 이다.

### C.2 RBF Network

#### What

RBF network 는 feature vector 가 중심 vector 에 얼마나 가까운지를 hidden node 의 값으로 쓰는 shallow NN 이다. 가까운 행의 target 이 비슷한 data 에 맞는다. Hidden node 를 늘리면 연속 함수를 원하는 정확도로 근사할 수 있다 [[13](#ref-13)].

#### How

$j$ 번째 hidden node 는 중심 vector $\mathbf{c}_j \in \mathbb{R}^{n_0}$ 와 폭 $s_j \gt 0$ 으로 값을 계산한다.

```math
h_j = \exp\left(-\frac{\lVert \mathbf{x} - \mathbf{c}_j \rVert^2}{2 s_j^2}\right) \hspace{16em} (22)
```

예측값은 hidden node 의 가중합이다.

```math
\hat{y} = \sum_{j=1}^{n_1} w_j h_j + b \hspace{17em} (23)
```

$\mathbf{c}_j$ 와 $s_j$ 를 먼저 고정하면 식 (23) 은 $h_j$ 를 feature 로 하는 linear regression 이므로, $w_j$ 와 $b$ 를 식 (7) 로 구한다.

#### Interpretation

- $w_j$ 는 중심 $\mathbf{c}_j$ 근처의 행이 예측값에 더하는 양이다.
- 모든 중심에서 먼 행은 $h_j$ 가 모두 0 에 가까워 예측값이 $b$ 에 가까워진다. 학습 data 범위 밖의 예측에는 맞지 않는다.
- Feature 수가 늘면 같은 간격으로 공간을 덮는 데 필요한 중심의 수가 지수적으로 증가한다.

## Appendix D. Deep Neural Network Details

다섯 구조에서 node 하나를 계산할 때 쓰는 값은 아래 Fig 6 이다.

<img src="machine-learning-architecture-taxonomy-ko_fig/fig6.svg" width="606" style="max-width: 100%;" alt="Fig 6">

<a id="fig-6"></a>Fig 6. Values used to compute one node in five architectures

주황색 node 가 계산할 node 이고, 파란색 node 가 그 계산에 쓰는 node 이다. (d) 의 계산에는 주황색 node 자신의 앞 layer 값도 쓴다. (e) 에서 선의 굵기는 행의 값으로 계산되는 weight 의 크기이다.

### D.1 Deep MLP

#### What

Deep MLP 는 이웃한 두 layer 의 모든 node 를 weight 로 잇는다. Feature 의 순서와 위치 관계를 가정하지 않으므로 표 형태의 data 에 쓴다.

#### How

Layer 의 식은 식 (2) 이다. $l$ 번째 layer 의 parameter 는 weight 가 $n_l n_{l-1}$ 개, bias 가 $n_l$ 개이고, 전체 parameter 수 $P_{\mathrm{MLP}}$ 는 모든 layer 의 합이다.

```math
P_{\mathrm{MLP}} = \sum_{l=1}^{H+1} n_l \left(n_{l-1} + 1\right) \hspace{15em} (24)
```

[Fig 4](#fig-4) 의 세 network 는 식 (24) 로 $H = 0$ 일 때 15 개, $H = 1$ 일 때 43 개, $H = 3$ 일 때 103 개이다.

#### Interpretation

- Feature 의 순서를 바꾸고 $\mathbf{W}^{(1)}$ 의 열을 같은 순서로 바꾸면 예측값이 같다. 이웃한 pixel 이나 시점이 갖는 정보는 구조에 들어 있지 않다.
- Pixel 을 그대로 feature 로 쓰면 $n_0$ 이 pixel 수이므로, 첫 layer 의 parameter 수가 image 의 크기에 비례하여 증가한다.

### D.2 Deep CNN

#### What

Deep CNN 은 이웃한 위치만 연결하고 모든 위치에서 같은 weight 를 쓴다 [[14](#ref-14)]. 가까운 위치의 값이 서로 관련되고, 같은 모양이 어느 위치에나 나타날 수 있는 data 에 맞는다.

#### How

$h_{u,v,c}^{(l)}$ 를 $l$ 번째 layer 의 위치 $(u, v)$, channel $c$ 의 값이라 하고, channel 수를 $C_l$, kernel 의 한 변을 $K$ 라 한다. $p$ 와 $q$ 는 $0, \ldots, K-1$, $r$ 은 $1, \ldots, C_{l-1}$ 이다.

```math
h^{(l)}_{u,v,c} = \sigma_l\left(\sum_{p, q, r} W^{(l)}_{p,q,r,c} \, h^{(l-1)}_{u+p,\,v+q,\,r} + b^{(l)}_c\right) \hspace{12em} (25)
```

Weight 가 위치 $(u, v)$ 에 의존하지 않으므로 layer 하나의 parameter 수 $P_{\mathrm{conv}}$ 는 image 의 크기와 관계없다.

```math
P_{\mathrm{conv}} = C_l \left(K^2 C_{l-1} + 1\right) \hspace{16em} (26)
```

#### Interpretation

- Stride 가 1 이고 pooling 이 없으면 $l$ 번째 layer 의 값 하나는 원래 image 에서 한 변이 $1 + l(K - 1)$ 인 영역만 본다. $K = 3$ 이면 layer 가 5 개일 때 $11 \times 11$ 이다.
- 구분에 필요한 모양이 이 영역보다 크면 layer, stride, pooling 을 늘려 영역을 넓힌다.
- Feature 의 순서에 뜻이 없는 표 형태의 data 에는 이웃이라는 가정이 성립하지 않는다.

### D.3 Deep RNN

#### What

Deep RNN 은 앞 시점의 hidden state 를 현재 시점의 계산에 넣는다 [[15](#ref-15)]. 길이가 행마다 다르고 앞의 값이 뒤의 값에 영향을 주는 sequence 에 맞는다.

#### How

$\mathbf{h}^{(l)}_t$ 를 시점 $t$ 에서 $l$ 번째 layer 의 hidden state 라 하고, $\mathbf{h}^{(0)}_t$ 는 시점 $t$ 의 feature vector 로 둔다. $\mathbf{U}^{(l)} \in \mathbb{R}^{n_l \times n_l}$ 은 앞 시점의 hidden state 에 곱하는 weight matrix 이다.

```math
\mathbf{h}^{(l)}_t = \sigma_l\left(\mathbf{W}^{(l)}\mathbf{h}^{(l-1)}_t + \mathbf{U}^{(l)}\mathbf{h}^{(l)}_{t-1} + \mathbf{b}^{(l)}\right) \hspace{12em} (27)
```

$\mathbf{W}^{(l)}$, $\mathbf{U}^{(l)}$, $\mathbf{b}^{(l)}$ 은 모든 시점에서 같으므로 parameter 수는 sequence 의 길이와 관계없다.

#### Interpretation

- 시점 $t$ 의 hidden state 는 시점 1 부터 $t$ 까지의 feature 를 요약한 값이다.
- 떨어진 두 시점 사이의 gradient 에는 시점마다의 Jacobian 이 차례로 곱해진다. 그 norm 이 모두 1 보다 작은 상수 이하이면 gradient 가 시점 간격에 따라 지수적으로 줄어, 먼 시점의 영향을 학습하기 어렵다.
- 시점 $t$ 를 계산하려면 시점 $t - 1$ 의 값이 필요하므로 시점 방향으로는 병렬로 계산할 수 없다.

### D.4 Deep GNN

#### What

Deep GNN 은 graph 에서 edge 로 이어진 node 의 값을 모아 node 의 representation 을 갱신한다. 이어진 node 끼리 관련이 있는 data 에 맞는다.

#### How

여러 GNN 가운데 graph convolutional network (GCN) 의 식을 든다 [[16](#ref-16)]. $\mathbf{h}^{(l)}_v$ 는 node $v$ 의 representation, $\mathcal{N}(v)$ 는 $v$ 와 edge 로 이어진 node 의 집합, $d_v$ 는 $\mathcal{N}(v)$ 의 원소 수에 1 을 더한 값이다.

```math
\mathbf{h}^{(l)}_v = \sigma_l\left(\mathbf{W}^{(l)} \sum_{u \in \mathcal{N}(v) \cup \{v\}} \frac{\mathbf{h}^{(l-1)}_u}{\sqrt{d_u d_v}}\right) \hspace{13em} (28)
```

$\mathbf{W}^{(l)}$ 은 모든 node 에서 같으므로 parameter 수는 graph 의 크기와 관계없다.

#### Interpretation

- $l$ 번째 layer 의 representation 은 edge 를 $l$ 번 이하로 지나 닿는 node 의 정보만 쓴다. [Fig 6](#fig-6) (d) 의 흰 node 는 layer 하나로는 쓰이지 않는다.
- 이웃의 값을 합하므로 이웃의 순서를 바꾸어도 결과가 같다.
- Layer 마다 이웃과 값을 섞으므로, layer 를 많이 쌓으면 이어진 node 의 representation 이 서로 비슷해진다 [[17](#ref-17)].

### D.5 Transformer

#### What

Transformer 는 self-attention 으로 모든 위치의 값을 한 번에 연결한다 [[18](#ref-18)]. 멀리 떨어진 위치 사이의 관계가 중요한 sequence 에 맞는다. 원 논문의 model 은 encoder 와 decoder 를 각각 6 개의 layer 로 쌓고 layer 마다 ReLU 를 쓰는 MLP 가 있으므로, [꼭지 4](#4-assumptions) 의 규칙으로 deep NN 이다.

#### How

길이가 $T$ 인 sequence 의 representation 을 행으로 쌓은 행렬에 서로 다른 weight matrix 를 곱해 $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{T \times d_k}$ 와 $\mathbf{V} \in \mathbb{R}^{T \times d_v}$ 를 만든다. Self-attention 은 $\mathbf{Q}$ 와 $\mathbf{K}$ 의 내적으로 weight 를 구해 $\mathbf{V}$ 의 행을 가중 평균한다. Softmax 는 행마다 적용한다.

```math
\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V} \hspace{12em} (29)
```

그다음 위치마다 같은 MLP 를 적용한다. $\mathbf{z}$ 는 한 위치의 self-attention 결과이고, $\mathbf{A}_1$, $\mathbf{A}_2$ 와 $\mathbf{a}_1$, $\mathbf{a}_2$ 는 MLP 의 weight matrix 와 bias vector 이다.

```math
\mathrm{MLP}(\mathbf{z}) = \mathbf{A}_2 \max\left(0, \mathbf{A}_1\mathbf{z} + \mathbf{a}_1\right) + \mathbf{a}_2 \hspace{13em} (30)
```

두 연산의 결과에는 각각 연산 전의 값을 더하고 (residual connection) layer normalization 을 적용한다.

#### Interpretation

- Softmax 의 결과는 $T \times T$ 행렬이고 행마다 합이 1 이다. $(i, j)$ 원소는 위치 $i$ 를 계산할 때 위치 $j$ 의 값에 곱하는 weight 이다.
- 이 행렬의 크기 때문에 self-attention 의 계산량은 $T^2$ 에 비례한다.
- 식 (29) 와 식 (30) 에는 위치의 순서가 들어 있지 않다. 순서가 필요한 data 에서는 위치를 나타내는 vector 인 positional encoding 을 첫 layer 전에 더한다.
