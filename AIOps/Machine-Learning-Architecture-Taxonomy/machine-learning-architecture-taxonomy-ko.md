# Machine Learning Architecture Taxonomy: Traditional ML, Shallow and Deep Neural Networks
Version 1 | Created: 2026-12-22 | Updated: 2026-12-22 13:29 CST<br>
총 285 줄 | 읽기 약 20 분 | 이해 약 1 시간 (이공계 학부 4학년 기준)

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Notation](#3-notation)
- [4. Assumptions](#4-assumptions)
- [5. Taxonomy and its Hierarchy](#5-taxonomy-and-its-hierarchy)
    - [5.1 Comparison](#51-comparison)
- [6. Principle](#6-principle)
    - [6.1 Network Definition](#61-network-definition)
    - [6.2 Classification by Depth](#62-classification-by-depth)
    - [6.3 Hierarchical Representation Learning](#63-hierarchical-representation-learning)
- [7. Application](#7-application)
    - [7.1 Use of Terms](#71-use-of-terms)
    - [7.2 Classification in Technical Documents](#72-classification-in-technical-documents)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
    - [A.1 Glossary](#a1-glossary)
    - [A.2 Symbol Pronunciation](#a2-symbol-pronunciation)

## 1. Purpose

**Problem Statement**:

- Shallow 와 deep 을 나누는 hidden layer 개수가 문헌마다 달라, 같은 model 이 문서에 따라 다르게 분류된다.
- Neural network (NN), deep neural network (DNN), deep learning (DL) 이 같은 뜻으로 섞여 쓰인다.

**Goal**:

1. Machine learning model 을 traditional ML, single-layer NN, shallow NN, deep NN 가운데 하나로 분류한다.
2. Shallow NN 과 deep NN 의 차이를 식과 representation 의 단계로 설명한다.
3. NN, shallow neural network (SNN), DNN, DL 을 구분하여 쓴다.

**Non-Goal**:

- Model 의 학습 algorithm 과 hyperparameter 선택은 다루지 않는다.
- Model 사이의 예측 성능은 비교하지 않는다.

## 2. Summary

1. Machine learning model 은 traditional ML 과 NN 으로 나뉘고, NN 은 hidden layer 가 0 개이면 single-layer NN, 1 개이면 shallow NN, 2 개 이상이면 deep NN 이다 ([Fig 2](#fig-2)).
    - 이 경계는 분류를 일관되게 하려고 정한 operational definition 이다 ([꼭지 4](#4-assumptions)).
2. Shallow NN 은 representation 을 한 단계로 만들고, deep NN 은 앞 단계의 representation 으로 다음 단계의 representation 을 만든다 ([6.3](#63-hierarchical-representation-learning)).
3. NN, SNN, DNN 은 architecture 의 이름이고, DL 은 DNN 을 중심으로 data 를 학습하는 방법과 연구 분야의 이름이다 ([Table 4](#table-4)).

## 3. Notation

이 문서에서 쓰는 기호는 아래 Table 1 이다.

Table 1. Symbols

| Symbol             | Meaning                                                                     | Size                                            |
| :----------------: | :-------------------------------------------------------------------------: | :---------------------------------------------: |
| $H$                | hidden layer 의 개수                                                        | 0 이상의 정수                                   |
| $l$                | layer 의 번호                                                               | $1, \ldots, H+1$                                |
| $n_l$              | $l$ 번째 layer 의 node 수. $n_0$ 은 feature 수, $n_{H+1}$ 은 output node 수 | 양의 정수                                       |
| $\mathbf{x}$       | feature vector                                                              | $\mathbb{R}^{n_0}$                              |
| $\mathbf{h}^{(l)}$ | $l$ 번째 hidden layer 의 출력. $\mathbf{h}^{(0)}$ 은 $\mathbf{x}$           | $\mathbb{R}^{n_l}$                              |
| $\mathbf{W}^{(l)}$ | $l$ 번째 layer 의 weight matrix                                             | $\mathbb{R}^{n_l \times n_{l-1}}$               |
| $\mathbf{b}^{(l)}$ | $l$ 번째 layer 의 bias vector                                               | $\mathbb{R}^{n_l}$                              |
| $\sigma_l$         | $l$ 번째 hidden layer 의 activation function                                | 원소별 함수                                     |
| $g$                | output layer 의 activation function                                         | $\mathbb{R}^{n_{H+1}} \to \mathbb{R}^{n_{H+1}}$ |
| $\hat{\mathbf{y}}$ | target 의 예측값                                                            | $\mathbb{R}^{n_{H+1}}$                          |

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

Traditional ML 은 함수의 형태에 따라 네 갈래로 나눈다.

- **Linear models**: feature 의 가중합으로 예측한다. 예는 linear regression 이다.
- **Kernel-based models**: 두 행의 유사도를 kernel 함수로 계산한다. 예는 support vector machine (SVM) 이다 [[4](#ref-4)].
- **Tree-based models**: feature 공간을 나누는 decision tree 를 결합한다. 예는 random forest [[5](#ref-5)] 와 XGBoost [[6](#ref-6)] 이다.
- **Other classical models**: 앞의 세 갈래에 들지 않는 model 이다. 예는 k-nearest neighbors (k-NN) 이다.

Deep NN 은 architecture type 에 따라 deep MLP, deep CNN, deep RNN, deep GNN, Transformer 로 다시 나눈다. Transformer 를 deep NN 에 둔 근거는 원 논문의 model 이 encoder 와 decoder 를 각각 6 개의 layer 로 쌓은 구조라는 점이다 [[7](#ref-7)].

### 5.1 Comparison

Shallow NN 과 deep NN 의 비교는 아래 Table 2 이다.

Table 2. Comparison of shallow and deep neural networks

| Aspect                          | Shallow NN                           | Deep NN                                   |
| :-----------------------------: | :----------------------------------: | :---------------------------------------: |
| Hidden layers                   | 1                                    | 2 이상                                    |
| Representation learning         | 단일 단계                            | 다단계                                    |
| Feature representation          | 단일 수준                            | 계층적 수준                               |
| Complex function representation | 주로 width 확장                      | depth 와 width 확장                       |
| Representative models           | Single-hidden-layer MLP, RBF network | Deep MLP, Deep CNN, Deep GNN, Transformer |

Radial basis function (RBF) network 는 hidden layer 가 1 개이므로 shallow NN 이다. Deep 이 붙은 이름은 $H \ge 2$ 인 model 만 가리킨다.

## 6. Principle

### 6.1 Network Definition

NN 은 hidden layer $H$ 개와 output layer 를 차례로 합성한 함수이다. 첫 layer 에 들어가는 값은 feature vector 이다.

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

식 (2) 는 MLP 의 식이다. CNN 과 GNN 에서는 $\mathbf{W}^{(l)}$ 의 구조가 연결 방식에 따라 제한되고, RBF network 에서는 hidden unit 이 $\mathbf{x}$ 와 중심 vector 사이의 거리로 출력을 계산한다. 어느 경우에도 $H$ 를 세는 규칙은 같다.

### 6.2 Classification by Depth

NN 의 분류는 $H$ 하나로 정해진다.

```math
\mathrm{class}(H) = \begin{cases} \text{Single-layer NN} & H = 0 \\ \text{Shallow NN} & H = 1 \\ \text{Deep NN} & H \ge 2 \end{cases} \hspace{13em} (4)
```

$H$ 가 0, 1, 3 인 fully connected network 는 아래 Fig 3 이다.

<img src="machine-learning-architecture-taxonomy-ko_fig/fig3.svg" width="606" style="max-width: 100%;" alt="Fig 3">

<a id="fig-3"></a>Fig 3. Fully connected networks with zero, one and three hidden layers

세 network 는 모두 input node 가 4 개, output node 가 3 개이고, hidden layer 의 node 는 5 개씩이다. 원은 node, 선은 weight 이다. Input layer 와 output layer 를 포함한 layer 수는 $H + 2$ 이며, 분류별 값은 아래 Table 3 이다.

Table 3. Number of layers by class

| Class           | Hidden layers | Layers including input and output |
| :-------------: | :-----------: | :-------------------------------: |
| Single-layer NN | 0             | 2                                 |
| Shallow NN      | 1             | 3                                 |
| Deep NN         | 2 이상        | 4 이상                            |

Single-layer NN 의 이름은 weight 를 가진 layer 를 센 것이다. Weight 를 가진 layer 는 $H + 1$ 개이므로 $H = 0$ 이면 1 개이다.

$H = 0$ 이면 식 (1) 과 식 (3) 에서 $\hat{\mathbf{y}} = g(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)})$ 이다. $g$ 가 항등 함수이면 이 식은 linear regression 의 식과 같다. 같은 함수가 linear model 과 single-layer NN 양쪽에 해당하므로, 이 문서는 linear regression 이라는 이름으로 쓴 model 을 traditional ML 로 분류한다.

### 6.3 Hierarchical Representation Learning

Shallow NN 과 deep NN 의 핵심 차이는 hierarchical representation learning 이다. 식 (2) 를 되풀이해 대입하면 $l$ 번째 representation 은 앞의 모든 layer 를 합성한 함수이다. $f_l$ 을 식 (2) 의 $l$ 번째 layer 가 하는 계산이라 하면 다음 식이 성립한다.

```math
\mathbf{h}^{(l)} = \left(f_l \circ f_{l-1} \circ \cdots \circ f_1\right)(\mathbf{x}) \hspace{15em} (5)
```

- **Shallow NN**: $H = 1$ 이므로 representation 은 $\mathbf{h}^{(1)} = f_1(\mathbf{x})$ 하나이다. Feature 에서 한 번 변환한 값이 바로 output layer 로 간다.
- **Deep NN**: $H \ge 2$ 이므로 $\mathbf{h}^{(2)}$ 부터는 앞 단계의 representation 을 다시 변환한 값이다. Layer 가 이어지면서 여러 수준의 추상화가 학습된다 [[8](#ref-8)].

복잡한 함수를 표현하는 방법도 width 와 depth 로 갈린다.

- **Width**: activation function 이 locally bounded, piecewise continuous 이고 다항식이 아니면, hidden layer 가 1 개인 network 도 node 수를 늘려 compact set 위의 연속 함수를 원하는 정확도로 근사한다 [[9](#ref-9)]. $H = 1$ 로 고정된 shallow NN 에서 늘릴 수 있는 것은 width 이다.
- **Depth**: 임의의 양의 정수 $k$ 에 대해, layer 가 $\Theta(k^3)$ 개이고 layer 마다 node 수가 일정한 network 가운데 layer 가 $\mathcal{O}(k)$ 개인 network 로 근사하려면 node 가 $\Omega(2^k)$ 개 필요한 것이 있다 [[10](#ref-10)]. $k$ 가 커지면 $2^k$ 이 $k^3$ 보다 빠르게 증가하므로, 이 함수를 근사하는 데 필요한 node 수는 layer 가 많은 network 가 더 적다.

Hidden layer 의 activation function 이 모두 항등 함수이면 representation 의 단계가 하나로 합쳐진다. Affine transformation 의 합성은 affine transformation 하나와 같으므로, network 전체가 affine transformation 하나에 $g$ 를 적용한 함수가 된다. [꼭지 4](#4-assumptions) 에서 비선형 activation function 을 갖는 layer 만 $H$ 에 세는 근거가 이것이다.

## 7. Application

### 7.1 Use of Terms

NN, SNN, DNN 은 architecture 를, DL 은 learning paradigm 을 가리킨다. 네 용어의 구분은 아래 Table 4 이다.

<a id="table-4"></a>Table 4. Scope of each term

| Term  | Kind              | Scope                                             |
| :---: | :---------------: | :-----------------------------------------------: |
| NN    | Architecture      | NN architecture 전체                              |
| SNN   | Architecture      | depth 가 얕은 NN architecture                     |
| DNN   | Architecture      | depth 가 깊은 NN architecture                     |
| DL    | Learning paradigm | DNN 을 중심으로 data 를 학습하는 방법과 연구 분야 |

CNN, GNN, MLP 는 architecture type 이므로 이름만으로 shallow 와 deep 이 정해지지 않는다. Convolutional layer 가 1 개이고 다른 hidden layer 가 없는 CNN 은 shallow NN 이고, convolutional layer 가 2 개 이상인 CNN 은 deep NN 이다.

### 7.2 Classification in Technical Documents

기술 문서에서 model 을 분류할 때는 다음 차례를 따른다.

1. [꼭지 4](#4-assumptions) 의 operational definition 과 $H$ 를 세는 규칙을 문서 앞부분에 적는다.
2. Model 이 layer 의 합성으로 정의되는지 확인하여 traditional ML 과 NN 을 가른다.
3. NN 이면 $H$ 를 세고 식 (4) 로 분류한다.
4. Deep NN 이면 architecture type 을 붙여 deep CNN, deep GNN 처럼 적는다.

Operational definition 을 적지 않으면 $H = 2$ 인 model 을 shallow 로 보는 독자와 deep 으로 보는 독자가 같은 문서를 다르게 읽는다.

## References

<a id="ref-1"></a>
[1] Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep Learning, Chapter 1](https://www.deeplearningbook.org/contents/intro.html). MIT Press. ISBN 978-0-262-03561-3.<br>
<a id="ref-2"></a>
[2] Schmidhuber, J. (2015). [Deep learning in neural networks: An overview](https://doi.org/10.1016/j.neunet.2014.09.003). *Neural Networks*, 61, 85–117.<br>
<a id="ref-3"></a>
[3] Maass, W. (1997). [Networks of spiking neurons: The third generation of neural network models](https://doi.org/10.1016/S0893-6080(97)00011-7). *Neural Networks*, 10(9), 1659–1671.<br>
<a id="ref-4"></a>
[4] Cortes, C., & Vapnik, V. (1995). [Support-vector networks](https://doi.org/10.1007/BF00994018). *Machine Learning*, 20(3), 273–297.<br>
<a id="ref-5"></a>
[5] Breiman, L. (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324). *Machine Learning*, 45(1), 5–32.<br>
<a id="ref-6"></a>
[6] Chen, T., & Guestrin, C. (2016). [XGBoost: A Scalable Tree Boosting System](https://doi.org/10.1145/2939672.2939785). *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.<br>
<a id="ref-7"></a>
[7] Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). arXiv:1706.03762.<br>
<a id="ref-8"></a>
[8] LeCun, Y., Bengio, Y., & Hinton, G. (2015). [Deep learning](https://doi.org/10.1038/nature14539). *Nature*, 521(7553), 436–444.<br>
<a id="ref-9"></a>
[9] Leshno, M., Lin, V. Y., Pinkus, A., & Schocken, S. (1993). [Multilayer feedforward networks with a nonpolynomial activation function can approximate any function](https://doi.org/10.1016/S0893-6080(05)80131-5). *Neural Networks*, 6(6), 861–867.<br>
<a id="ref-10"></a>
[10] Telgarsky, M. (2016). [Benefits of depth in neural networks](https://arxiv.org/abs/1602.04485). arXiv:1602.04485.

---

## Appendix A. Terminology

### A.1 Glossary

- **activation function**: affine transformation 의 결과에 원소별로 적용하는 함수. ReLU 는 $\max(0, z)$ 이다.
- **affine transformation**: 행렬 $\mathbf{A}$ 와 vector $\mathbf{c}$ 로 정해지는 함수 $\mathbf{z} \mapsto \mathbf{A}\mathbf{z} + \mathbf{c}$.
- **CNN**: convolutional neural network. 같은 weight 를 위치마다 되풀이해 쓰는 convolution 을 layer 의 연산으로 하는 NN.
- **decision tree**: feature 하나와 threshold 의 비교로 공간을 차례로 나누고, 나뉜 영역마다 예측값 하나를 주는 함수.
- **depth**: layer 를 합성한 횟수. 이 문서에서는 hidden layer 의 개수로 잰다.
- **fully connected network**: 이웃한 두 layer 의 모든 node 쌍이 weight 로 이어진 NN.
- **GNN**: graph neural network. Node 의 representation 을 이웃 node 의 representation 을 합한 값으로 갱신하는 NN.
- **hidden layer**: input layer 와 output layer 사이의 layer.
- **hierarchical representation learning**: $l$ 번째 representation 을 $l-1$ 번째 representation 의 함수로 학습하는 것.
- **k-NN**: k-nearest neighbors. 거리가 가장 가까운 $k$ 개 행의 target 으로 평균이나 다수결을 구해 예측하는 model.
- **kernel**: 두 vector 를 받아 어떤 feature 공간에서의 내적을 돌려주는 함수.
- **linear regression**: 예측값이 $\mathbf{w}^\top\mathbf{x} + b$ 이고, 잔차 제곱합을 최소로 하는 $\mathbf{w}$ 와 $b$ 를 구하는 model.
- **MLP**: multilayer perceptron. Hidden layer 가 1 개 이상인 fully connected network.
- **operational definition**: 대상을 재거나 세는 절차로 정한 정의.
- **random forest**: bootstrap 표본마다 학습한 decision tree 의 예측을 평균하거나 다수결로 합한 model.
- **RBF network**: radial basis function network. Hidden unit 의 출력이 feature vector 와 중심 vector 사이의 거리에 대한 함수이고, 그 출력의 가중합으로 예측하는 NN.
- **representation**: layer 가 feature vector 를 변환해 얻은 vector.
- **RNN**: recurrent neural network. 현재 시점의 hidden state 를 현재 시점의 feature 와 앞 시점의 hidden state 로 계산하는 NN.
- **SVM**: support vector machine. 두 class 사이의 margin 을 최대로 하는 hyperplane 을 구하는 model.
- **Transformer**: 모든 위치 쌍의 유사도로 가중합을 구하는 self-attention 을 layer 의 연산으로 하는 NN.
- **width**: hidden layer 하나의 node 수.
- **XGBoost**: 앞 단계까지의 loss 를 줄이도록 decision tree 를 하나씩 더하는 gradient boosting 의 구현.

### A.2 Symbol Pronunciation

- $\sigma$: 영어로 "sigma", 한국어로 "시그마" 라 읽는다.
- $\hat{\mathbf{y}}$: 영어로 "y hat", 한국어로 "와이 햇" 이라 읽는다.
- $\mathbb{R}^{n}$: 영어로 "R n", 한국어로 "알 엔" 이라 읽는다.
- $\circ$: 영어로 "composed with", 한국어로 "합성" 이라 읽는다.
- $\Theta$: 영어로 "big theta", 한국어로 "빅 세타" 라 읽는다.
- $\mathcal{O}$: 영어로 "big O", 한국어로 "빅 오" 라 읽는다.
- $\Omega$: 영어로 "big omega", 한국어로 "빅 오메가" 라 읽는다.
