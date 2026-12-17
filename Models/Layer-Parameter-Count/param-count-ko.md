# Param # of Keras Layers
Version 7 | Created: 2026-12-12 | Updated: 2026-12-17 01:00 CST

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Notations and Assumptions](#3-notations-and-assumptions)
- [4. Definitions](#4-definitions)
- [5. Practical Interpretation](#5-practical-interpretation)
    - [5.1 Case 1: Conv2D with Bias](#51-case-1-conv2d-with-bias)
    - [5.2 Case 2: Conv2D without Bias](#52-case-2-conv2d-without-bias)
    - [5.3 Case 3: Dense](#53-case-3-dense)
    - [5.4 Case 4: BatchNormalization](#54-case-4-batchnormalization)
    - [5.5 Case 5: Layers without Weights](#55-case-5-layers-without-weights)
    - [5.6 Other Layers in keras.layers](#56-other-layers-in-keraslayers)
- [6. Worked Example](#6-worked-example)
    - [6.1 Case 1: Conv2D with Bias](#61-case-1-conv2d-with-bias)
    - [6.2 Case 2: Conv2D without Bias](#62-case-2-conv2d-without-bias)
    - [6.3 Case 3: Dense](#63-case-3-dense)
    - [6.4 Case 4: BatchNormalization](#64-case-4-batchnormalization)
    - [6.5 Model Totals](#65-model-totals)
    - [6.6 Other Layers](#66-other-layers)
- [7. Application](#7-application)
- [Appendix A. Terminology](#appendix-a-terminology)
- [Appendix B. Model.summary](#appendix-b-modelsummary)
    - [B.1 Arguments](#b1-arguments)
    - [B.2 Example](#b2-example)
    - [B.3 Model Types](#b3-model-types)
- [Appendix C. Keras Layers](#appendix-c-keras-layers)
    - [C.1 Layer Categories](#c1-layer-categories)
    - [C.2 Model and Layer Hierarchy](#c2-model-and-layer-hierarchy)
    - [C.3 Layer Information](#c3-layer-information)

## 1. Purpose

**Problem Statement**:

- Keras 의 `model.summary()` 는 layer 마다 Param # 를 보여 주지만, 그 수가 어떤 계산으로 나왔는지는 보여 주지 않는다.

**Goal**:

1. `model.summary()` 의 한 행이 어느 case 인지 가리고, 그 행의 Param # 를 손으로 구한다.
2. 표 아래에 나오는 Total params, Trainable params, Non-trainable params 를 손으로 구한다.
3. `keras.layers` 에 나오는 layer 의 Param # 를 손으로 계산한다.

**Non-Goal**:<br>
Output Shape 를 구하는 방법은 다루지 않는다.

## 2. Summary

1. Param # 는 layer 가 가진 weight 배열의 원소 수를 모두 더한 값이며, `model.summary()` 의 행은 layer 의 종류와 bias 의 유무에 따라 다섯 case 로 나뉜다.
    - Conv2D 는 bias 가 있으면 $k \times k \times c_{in} \times c_{out} + c_{out}$ 이고, bias 가 없으면 뒤의 $c_{out}$ 이 빠진다.
    - Dense 는 $n_{in} \times n_{out} + n_{out}$ 이고, BatchNormalization 은 $4c$ 이며, weight 가 없는 layer 는 0 이다.
2. Total params 는 모든 행의 합이고, Non-trainable params 는 BatchNormalization 행을 모두 더한 값의 절반이며, Trainable params 는 그 둘의 차이다.
3. `keras.layers` 의 다른 layer 도 Param # 는 weight 배열의 원소 수를 더한 값이며, Pooling, Regularization, Reshaping, Merging 의 layer 는 weight 가 없어 0 이다.

## 3. Notations and Assumptions

기호는 아래 Table 1 이다.

Table 1. Notations

| Symbol              | Meaning                                                         | Shape           | Assumption                                                                |
| :-----------------: | :-------------------------------------------------------------: | :-------------: | :-----------------------------------------------------------------------: |
| $v$                 | layer 가 가진 weight 배열 하나                                  | $d$ 차원 배열   | kernel, bias, $\gamma$, $\beta$, moving mean, moving variance 가운데 하나 |
| $d$                 | 배열 $v$ 의 축의 개수                                           | scalar          | 양의 정수                                                                 |
| $s_j$               | 배열 $v$ 의 $j$ 번째 축의 크기                                  | scalar          | 양의 정수                                                                 |
| $\mathcal{V}_l$     | $l$ 번째 layer 가 가진 배열의 집합                              | 집합            | weight 가 없는 layer 는 공집합                                            |
| $L$                 | model 에 있는 layer 의 개수                                     | scalar          | 양의 정수                                                                 |
| $k$                 | filter 의 높이와 너비                                           | scalar          | 높이와 너비가 같음                                                        |
| $c_{in}$            | convolution layer 에 들어가는 channel 의 개수                   | scalar          | 앞 행 Output Shape 의 마지막 값                                           |
| $c_{out}$           | convolution layer 가 가진 filter 의 개수                        | scalar          | 그 행 Output Shape 의 마지막 값                                           |
| $n_{in}$            | Dense 나 recurrent layer 에 들어가는 값의 마지막 축 크기        | scalar          | 앞 행 Output Shape 의 마지막 값                                           |
| $n_{out}$           | Dense 가 가진 unit 의 개수                                      | scalar          | 그 행 Output Shape 의 마지막 값                                           |
| $c$                 | normalization layer 나 PReLU 에 들어가는 channel 의 개수        | scalar          | 그 행 Output Shape 의 마지막 값                                           |
| $\gamma$            | BatchNormalization 이 학습하는 scale                            | $c$ 차원 vector | 학습하는 배열                                                             |
| $\beta$             | BatchNormalization 이 학습하는 shift                            | $c$ 차원 vector | 학습하는 배열                                                             |
| $H$, $W$            | feature map 의 높이와 너비                                      | scalar          | Output Shape 의 첫째와 둘째 값                                            |
| $m$                 | SeparableConv2D 와 DepthwiseConv2D 의 `depth_multiplier`        | scalar          | 기본값 1                                                                  |
| $u$                 | recurrent layer 의 unit 의 개수 (`units`)                       | scalar          | 양의 정수                                                                 |
| $V$                 | Embedding 이 받는 정수의 가짓수 (`input_dim`)                   | scalar          | 양의 정수                                                                 |
| $D$                 | Embedding 이 내보내는 vector 의 크기 (`output_dim`)             | scalar          | 양의 정수                                                                 |
| $n_q$, $n_k$, $n_v$ | attention layer 에 들어가는 query, key, value 의 마지막 축 크기 | scalar          | key 가 없으면 $n_k = n_v$                                                 |
| $h$                 | MultiHeadAttention 의 head 의 개수 (`num_heads`)                | scalar          | 양의 정수                                                                 |
| $d_k$, $d_v$        | MultiHeadAttention 의 head 하나의 key 와 value 의 크기          | scalar          | `value_dim` 이 없으면 $d_v = d_k$                                         |
| $h_q$, $h_{kv}$     | GroupedQueryAttention 의 query head 와 key-value head 의 개수   | scalar          | $h_q$ 는 $h_{kv}$ 의 배수                                                 |
| $d_h$               | GroupedQueryAttention 의 head 하나의 크기 (`head_dim`)          | scalar          | 양의 정수                                                                 |

수식에 쓰는 특수 기호의 읽는 법은 [Appendix A](#appendix-a-terminology) 에 있다.

문서의 식이 성립하는 가정은 아래이다.

- Convolution layer 는 `groups=1` 이다.
- BatchNormalization 은 `center=True`, `scale=True` 이다.
- 모든 layer 는 `trainable=True` 이다.

## 4. Definitions

> **Definition: Param #**<br>
> Param # 는 layer 하나가 가진 모든 weight 배열의 원소 수를 더한 값 $P_l$ 이다. 배열 하나의 원소 수 $|v|$ 는 모든 축의 크기를 곱한 값이다.
> ```math
> |v| := \prod_{j=1}^{d} s_j
> \hspace{19em} (1)
> ```
> ```math
> P_l := \sum_{v \in \mathcal{V}_l} |v|
> \hspace{19em} (2)
> ```

> **Definition: Total params**<br>
> Total params 는 model 에 있는 모든 layer 의 Param # 를 더한 값이다.
> ```math
> P_{\mathrm{total}} := \sum_{l=1}^{L} P_l
> \hspace{19em} (3)
> ```

> **Definition: Trainable params**<br>
> Trainable params 는 training 중 optimizer 가 gradient 로 고치는 배열의 원소 수를 model 전체에서 더한 값 $P_{\mathrm{train}}$ 이다.

> **Definition: Non-trainable params**<br>
> Non-trainable params 는 Total params 에서 Trainable params 를 뺀 값이다.
> ```math
> P_{\mathrm{non}} := P_{\mathrm{total}} - P_{\mathrm{train}}
> \hspace{19em} (4)
> ```

## 5. Practical Interpretation

Param # 의 계산식은 layer 의 종류와 bias 의 유무로 정해지며, `model.summary()` 의 행은 아래 Table 2 의 다섯 case 로 나뉜다.

Table 2. Cases of Param #

| Case  | Layer                       | Condition          | Param #                                             | Rows  |
| :---: | :-------------------------: | :----------------: | :-------------------------------------------------: | :---: |
| 1     | Conv2D                      | bias 있음 (기본값) | $k \times k \times c_{in} \times c_{out} + c_{out}$ | 19    |
| 2     | Conv2D                      | `use_bias=False`   | $k \times k \times c_{in} \times c_{out}$           | 3     |
| 3     | Dense                       | bias 있음 (기본값) | $n_{in} \times n_{out} + n_{out}$                   | 15    |
| 4     | BatchNormalization          | 기본값             | $4c$                                                | 3     |
| 5     | Flatten, MaxPooling2D, ReLU | weight 없음        | 0                                                   | 24    |

Rows 는 이 문서가 예로 쓰는 일곱 model (`dense_model`, `conv_model`, `small_cnn`, `lenet5_cifar10`, `alexnet_like`, `vgg11`, `batchnorm`) 의 `model.summary()` 에서 그 case 에 속하는 행의 수이다.

한 행의 Param # 는 아래 차례로 구한다.

1. Layer (type) 열에서 layer 의 종류를 읽는다.
2. Conv2D 이면 code 에서 `use_bias=False` 가 있는지 확인하여 case 1 과 case 2 를 가린다.
3. 그 행의 Output Shape 마지막 값을 $c_{out}$, $n_{out}$, $c$ 로 쓴다.
4. 바로 앞 행의 Output Shape 마지막 값을 $c_{in}$, $n_{in}$ 으로 쓴다. 첫 행이면 `keras.Input` 의 `shape` 마지막 값을 쓴다.
5. Conv2D 이면 code 의 kernel 크기를 $k$ 로 쓴다. Summary 표에는 $k$ 가 없다.

### 5.1 Case 1: Conv2D with Bias

Conv2D 는 shape 이 $(k, k, c_{in}, c_{out})$ 인 kernel 과 원소가 $c_{out}$ 개인 bias 를 가진다 [[1](#ref-1)]. 두 배열의 원소 수를 식 (2) 로 더하면 아래 식이다.

```math
P_l = k \times k \times c_{in} \times c_{out} + c_{out}
\hspace{19em} (5)
```

- $k \times k \times c_{in}$ 은 filter 하나의 weight 수이다. Filter 하나는 입력의 모든 channel 을 함께 보므로 $c_{in}$ 을 곱한다.
- 뒤의 $c_{out}$ 은 filter 마다 하나씩 있는 bias 의 수이다.
- 식에 입력 이미지의 높이와 너비, `strides`, `padding` 이 없으므로, 이 값들을 바꾸어도 그 Conv2D 의 Param # 는 같다.

### 5.2 Case 2: Conv2D without Bias

`use_bias=False` 이면 bias 배열이 없으므로 식 (5) 에서 뒤의 $c_{out}$ 이 빠진다.

```math
P_l = k \times k \times c_{in} \times c_{out}
\hspace{19em} (6)
```

일곱 model 가운데 `batchnorm` model 의 Conv2D 세 행이 이 case 이다. 바로 뒤의 BatchNormalization 이 shift $\beta$ 를 더하므로 Conv2D 의 bias 를 쓰지 않는다.

### 5.3 Case 3: Dense

Dense 는 shape 이 $(n_{in}, n_{out})$ 인 kernel 과 원소가 $n_{out}$ 개인 bias 를 가진다 [[2](#ref-2)].

```math
P_l = n_{in} \times n_{out} + n_{out}
\hspace{19em} (7)
```

- $n_{in} \times n_{out}$ 은 입력의 모든 값과 모든 unit 을 잇는 weight 의 수이다.
- 뒤의 $n_{out}$ 은 unit 마다 하나씩 있는 bias 의 수이다.

Flatten 바로 뒤의 Dense 에서는 $n_{in}$ 이 feature map 의 모든 값의 개수이다.

```math
n_{in} = H \times W \times c_{out}
\hspace{19em} (8)
```

식 (8) 의 $c_{out}$ 은 Flatten 앞에 있는 마지막 Conv2D 의 filter 수이다. 식 (8) 에 $H$, $W$ 가 있으므로, Conv2D 와 달리 Flatten 바로 뒤 Dense 의 Param # 는 이미지의 높이와 너비에 따라 바뀐다.

### 5.4 Case 4: BatchNormalization

BatchNormalization 은 channel 마다 $\gamma$, $\beta$, moving mean, moving variance 를 하나씩 가지므로, 원소가 $c$ 개인 배열이 네 개이다 [[3](#ref-3)].

```math
P_l = 4c
\hspace{19em} (9)
```

- $\gamma$ 와 $\beta$ 의 $2c$ 개는 optimizer 가 고치므로 Trainable params 에 든다.
- Moving mean 과 moving variance 의 $2c$ 개는 training 중 batch 의 평균과 분산으로 갱신되고 gradient 로 고치지 않으므로 Non-trainable params 에 든다.

### 5.5 Case 5: Layers without Weights

Flatten, MaxPooling2D, ReLU 는 weight 배열이 없으므로 Param # 가 0 이다.

```math
P_l = 0
\hspace{19em} (10)
```

Flatten 은 값의 배열 모양만 바꾸고, MaxPooling2D 는 영역마다 최댓값을 고르며, ReLU 는 음수를 0 으로 바꾼다. 세 계산에는 학습할 값이 없다. Dropout 과 [B.3](#b3-model-types) 의 InputLayer, Concatenate 도 weight 배열이 없어 Param # 가 0 이다.

### 5.6 Other Layers in keras.layers

[Appendix C](#appendix-c-keras-layers) 의 Table 13 에 있는 다른 layer 도 Param # 는 식 (2) 대로 weight 배열의 원소 수를 더한 값이며, layer 마다 아래 Table 3 의 식이 된다.

Table 3. Param # of other layers in keras.layers

| Layer                           | Category       | Param #                                                                               |
| :-----------------------------: | :------------: | :-----------------------------------------------------------------------------------: |
| Embedding                       | Core           | $V \times D$                                                                          |
| EinsumDense                     | Core           | kernel 과 bias 의 원소 수를 식 (2) 로 더한 값                                         |
| Lambda,<br>Masking,<br>Identity | Core           | 0                                                                                     |
| Conv1D                          | Convolution    | $k \times c_{in} \times c_{out} + c_{out}$                                            |
| Conv3D                          | Convolution    | $k^3 \times c_{in} \times c_{out} + c_{out}$                                          |
| SeparableConv2D                 | Convolution    | $k^2 \times c_{in} \times m + c_{in} \times m \times c_{out} + c_{out}$               |
| DepthwiseConv2D                 | Convolution    | $k^2 \times c_{in} \times m + c_{in} \times m$                                        |
| Conv2DTranspose                 | Convolution    | $k^2 \times c_{out} \times c_{in} + c_{out}$                                          |
| 모든 layer                      | Pooling        | 0                                                                                     |
| SimpleRNN                       | Recurrent      | $n_{in} \times u + u^2 + u$                                                           |
| LSTM                            | Recurrent      | $4 (n_{in} \times u + u^2 + u)$                                                       |
| GRU                             | Recurrent      | $3 (n_{in} \times u + u^2 + 2u)$                                                      |
| ConvLSTM2D                      | Recurrent      | $4 (k^2 \times c_{in} \times c_{out} + k^2 \times c_{out}^2 + c_{out})$               |
| Bidirectional                   | Recurrent      | 감싼 layer 의 Param # 를 2 배 한 값                                                   |
| TimeDistributed                 | Recurrent      | 감싼 layer 의 Param #                                                                 |
| Normalization                   | Preprocessing  | $2c + 1$                                                                              |
| Normalization 을 뺀 layer       | Preprocessing  | 0                                                                                     |
| LayerNormalization              | Normalization  | $2c$                                                                                  |
| GroupNormalization              | Normalization  | $2c$                                                                                  |
| RMSNormalization                | Normalization  | $c$                                                                                   |
| UnitNormalization               | Normalization  | 0                                                                                     |
| 모든 layer                      | Regularization | 0                                                                                     |
| Attention                       | Attention      | 0                                                                                     |
| AdditiveAttention               | Attention      | $n_q$                                                                                 |
| MultiHeadAttention              | Attention      | $(n_q + 1) h d_k + (n_k + 1) h d_k + (n_v + 1) h d_v + h d_v n_q + n_q$               |
| GroupedQueryAttention           | Attention      | $(n_q + 1) h_q d_h + (n_k + 1) h_{kv} d_h + (n_v + 1) h_{kv} d_h + h_q d_h n_q + n_q$ |
| 모든 layer                      | Reshaping      | 0                                                                                     |
| 모든 layer                      | Merging        | 0                                                                                     |
| PReLU                           | Activation     | $H \times W \times c$                                                                 |
| PReLU 를 뺀 layer               | Activation     | 0                                                                                     |

- 식은 Keras 3.16.0 에서 layer 마다 인자를 정해 `count_params()` 로 구한 값과 견주어 확인했다. Layer 의 인자는 기본값이며. 특히 `use_bias=True`, GRU 의 `reset_after=True`, PReLU 의 `shared_axes=None`, AdditiveAttention 의 `use_scale=True` 이다.
- LSTM 은 SimpleRNN 과 같은 모양의 kernel, recurrent kernel, bias 를 gate 4 개만큼 가져 4 배가 된다. GRU 는 gate 가 3 개이고, `reset_after=True` 이면 bias 가 gate 마다 $2u$ 개이다.
- Normalization 의 $2c + 1$ 은 channel 마다의 평균과 분산 $2c$ 개와 표본 수 1 개이며, 모두 Non-trainable params 에 든다.
- MultiHeadAttention 의 다섯 항은 query, key, value 의 kernel 과 bias, output 의 kernel, output 의 bias 이다. GroupedQueryAttention 은 key 와 value 의 head 수가 $h_{kv}$ 이다.
- PReLU 의 식은 입력 shape 이 (None, $H$, $W$, $c$) 일 때이며, 입력의 원소마다 기울기 하나를 가진다.
- Backend-specific layer 는 감싼 model 의 weight 를 그대로 가지므로, Param # 는 layer 의 인자가 아니라 감싼 model 이 정한다.

## 6. Worked Example

꼭지 6.1 부터 꼭지 6.4 까지는 Goal 1 의 계산이고, 꼭지 6.5 는 Goal 2, 꼭지 6.6 은 Goal 3 의 계산이다. Table 4 부터 Table 7 까지에는 일곱 model 에서 Param # 가 0 이 아닌 40 행이 모두 있다.

### 6.1 Case 1: Conv2D with Bias

`small_cnn` 의 `conv2d_6` 은 `Conv2D(32, 3)` 이고 앞 행의 Output Shape 이 (None, 14, 14, 32) 이므로, $k = 3$, $c_{in} = 32$, $c_{out} = 32$ 를 식 (5) 에 넣는다.

```math
3 \times 3 \times 32 \times 32 + 32 = 9{,}216 + 32 = 9{,}248
\hspace{19em} (11)
```

식 (5) 의 두 항을 `lenet5_cifar10` 의 `conv2d_8` 로 그리면 아래 Fig 1 이다.

<img src="param-count-ko_fig/fig1_conv2d.png" width="800" style="max-width: 100%;" alt="Fig 1">

Fig 1. Param # of Conv2D, `conv2d_8` of `lenet5_cifar10`

- 파란 칸 하나가 kernel 의 weight 하나이다. Filter 하나는 5 × 5 칸이 입력 channel 마다 한 장씩 3 장이므로 75 칸이고, filter 6 개는 450 칸이다.
- 주황 칸 하나가 bias 하나이다. Filter 마다 하나씩 있으므로 6 칸이고, 모두 더하면 456 이다.
- `use_bias=False` 이면 주황 칸이 없으므로, 파란 칸의 수가 Param # 이다.

Table 4. Conv2D rows with bias

| #     | Model            | Layer       | $k$   | $c_{in}$ | $c_{out}$ | Param #   |
| :---: | :--------------: | :---------: | :---: | :------: | :-------: | :-------: |
| 1     | `conv_model`     | `conv2d`    | 3     | 1        | 32        | 320       |
| 2     | `small_cnn`      | `conv2d_5`  | 3     | 1        | 32        | 320       |
| 3     | `small_cnn`      | `conv2d_6`  | 3     | 32       | 32        | 9,248     |
| 4     | `small_cnn`      | `conv2d_7`  | 3     | 32       | 32        | 9,248     |
| 5     | `lenet5_cifar10` | `conv2d_8`  | 5     | 3        | 6         | 456       |
| 6     | `lenet5_cifar10` | `conv2d_9`  | 5     | 6        | 16        | 2,416     |
| 7     | `alexnet_like`   | `conv2d`    | 11    | 1        | 48        | 5,856     |
| 8     | `alexnet_like`   | `conv2d_1`  | 5     | 48       | 128       | 153,728   |
| 9     | `alexnet_like`   | `conv2d_2`  | 3     | 128      | 192       | 221,376   |
| 10    | `alexnet_like`   | `conv2d_3`  | 3     | 192      | 192       | 331,968   |
| 11    | `alexnet_like`   | `conv2d_4`  | 3     | 192      | 128       | 221,312   |
| 12    | `vgg11`          | `conv2d_5`  | 3     | 1        | 64        | 640       |
| 13    | `vgg11`          | `conv2d_6`  | 3     | 64       | 128       | 73,856    |
| 14    | `vgg11`          | `conv2d_7`  | 3     | 128      | 256       | 295,168   |
| 15    | `vgg11`          | `conv2d_8`  | 3     | 256      | 256       | 590,080   |
| 16    | `vgg11`          | `conv2d_9`  | 3     | 256      | 512       | 1,180,160 |
| 17    | `vgg11`          | `conv2d_10` | 3     | 512      | 512       | 2,359,808 |
| 18    | `vgg11`          | `conv2d_11` | 3     | 512      | 512       | 2,359,808 |
| 19    | `vgg11`          | `conv2d_12` | 3     | 512      | 512       | 2,359,808 |

`conv2d_8` 은 color image 를 받으므로 첫 layer 인데도 $c_{in}$ 이 3 이다.

### 6.2 Case 2: Conv2D without Bias

`batchnorm` model 의 `conv2d_1` 은 `Conv2D(128, 3, use_bias=False)` 이고 앞 행의 마지막 값이 64 이므로, $k = 3$, $c_{in} = 64$, $c_{out} = 128$ 을 식 (6) 에 넣는다.

```math
3 \times 3 \times 64 \times 128 = 73{,}728
\hspace{19em} (12)
```

Table 5. Conv2D rows without bias

| #     | Model       | Layer      | $k$   | $c_{in}$ | $c_{out}$ | Param # |
| :---: | :---------: | :--------: | :---: | :------: | :-------: | :-----: |
| 1     | `batchnorm` | `conv2d`   | 3     | 1        | 64        | 576     |
| 2     | `batchnorm` | `conv2d_1` | 3     | 64       | 128       | 73,728  |
| 3     | `batchnorm` | `conv2d_2` | 3     | 128      | 256       | 294,912 |

`vgg11` 의 `conv2d_6` 은 $k$, $c_{in}$, $c_{out}$ 이 식 (12) 와 같고 bias 만 있어서, 128 개 많은 73,856 이다.

### 6.3 Case 3: Dense

`small_cnn` 의 `dense_3` 은 Flatten 뒤에 있고, Flatten 앞의 Output Shape 이 (None, 3, 3, 32) 이다. 식 (8) 로 $n_{in}$ 을 먼저 구한다.

```math
n_{in} = 3 \times 3 \times 32 = 288
\hspace{19em} (13)
```

이 값과 $n_{out} = 10$ 을 식 (7) 에 넣는다.

```math
288 \times 10 + 10 = 2{,}880 + 10 = 2{,}890
\hspace{19em} (14)
```

식 (14) 의 두 항을 그리면 아래 Fig 2 이다.

<img src="param-count-ko_fig/fig2_dense.svg" width="800" style="max-width: 100%;" alt="Fig 2">

Fig 2. Param # of Dense, `dense_3` of `small_cnn`

- 왼쪽에서 파란 선 하나가 weight 하나이다. 입력값 288 개가 unit 10 개와 모두 이어지므로 선은 2,880 개이며, 그림에는 입력값 5 개만 그렸다.
- 왼쪽에서 주황 칸 하나가 bias 하나이다. Unit 마다 하나씩 있으므로 10 칸이다.
- 오른쪽은 같은 weight 를 배열로 그린 것이다. Kernel 은 288 행 10 열이고 bias 는 10 칸이므로, 모두 더하면 2,890 이다.

Table 6. Dense rows

| #     | Model            | Layer     | $n_{in}$ | $n_{out}$ | Param #    |
| :---: | :--------------: | :-------: | :------: | :-------: | :--------: |
| 1     | `dense_model`    | `dense`   | 784      | 384       | 301,440    |
| 2     | `dense_model`    | `dense_1` | 384      | 10        | 3,850      |
| 3     | `conv_model`     | `dense_2` | 2,592    | 10        | 25,930     |
| 4     | `small_cnn`      | `dense_3` | 288      | 10        | 2,890      |
| 5     | `lenet5_cifar10` | `dense_4` | 400      | 120       | 48,120     |
| 6     | `lenet5_cifar10` | `dense_5` | 120      | 84        | 10,164     |
| 7     | `lenet5_cifar10` | `dense_6` | 84       | 10        | 850        |
| 8     | `alexnet_like`   | `dense`   | 128      | 4,096     | 528,384    |
| 9     | `alexnet_like`   | `dense_1` | 4,096    | 4,096     | 16,781,312 |
| 10    | `alexnet_like`   | `dense_2` | 4,096    | 10        | 40,970     |
| 11    | `vgg11`          | `dense_3` | 2,048    | 4,096     | 8,392,704  |
| 12    | `vgg11`          | `dense_4` | 4,096    | 4,096     | 16,781,312 |
| 13    | `vgg11`          | `dense_5` | 4,096    | 10        | 40,970     |
| 14    | `batchnorm`      | `dense`   | 2,304    | 512       | 1,180,160  |
| 15    | `batchnorm`      | `dense_1` | 512      | 10        | 5,130      |

### 6.4 Case 4: BatchNormalization

`batch_normalization` 은 Output Shape 이 (None, 28, 28, 64) 이므로 $c = 64$ 를 식 (9) 에 넣는다.

```math
4 \times 64 = 256
\hspace{19em} (15)
```

식 (15) 의 네 배열을 그리면 아래 Fig 3 이다.

<img src="param-count-ko_fig/fig3_batchnorm.svg" width="800" style="max-width: 100%;" alt="Fig 3">

Fig 3. Param # of BatchNormalization, `batch_normalization` of `batchnorm`

- 칸 하나가 channel 하나의 값이다. 배열마다 64 칸이고 배열이 4 개이므로 256 칸이며, 그림에는 배열마다 7 칸만 그렸다.
- 파란 두 배열 $\gamma$ 와 $\beta$ 의 128 칸은 Trainable params 에 든다.
- 회색 두 배열 moving mean 과 moving variance 의 128 칸은 Non-trainable params 에 든다.

Table 7. BatchNormalization rows

| #     | Model       | Layer                   | $c$   | Param # | Trainable | Non-trainable |
| :---: | :---------: | :---------------------: | :---: | :-----: | :-------: | :-----------: |
| 1     | `batchnorm` | `batch_normalization`   | 64    | 256     | 128       | 128           |
| 2     | `batchnorm` | `batch_normalization_1` | 128   | 512     | 256       | 256           |
| 3     | `batchnorm` | `batch_normalization_2` | 256   | 1,024   | 512       | 512           |

### 6.5 Model Totals

`batchnorm` model 의 Total params 는 식 (3) 으로 Conv2D 행의 합, BatchNormalization 행의 합, Dense 행의 합을 더한 값이다.

```math
P_{\mathrm{total}} = 369{,}216 + 1{,}792 + 1{,}185{,}290 = 1{,}556{,}298
\hspace{19em} (16)
```

Non-trainable params 는 BatchNormalization 행을 모두 더한 1,792 의 절반이다.

```math
P_{\mathrm{non}} = 1{,}792 \div 2 = 896
\hspace{19em} (17)
```

Trainable params 는 식 (4) 를 $P_{\mathrm{train}}$ 에 대해 푼 값이다.

```math
P_{\mathrm{train}} = 1{,}556{,}298 - 896 = 1{,}555{,}402
\hspace{19em} (18)
```

Table 8. Totals of the seven models

| #     | Model            | Conv2D    | Dense      | BatchNormalization | Total      | Trainable  | Non-trainable |
| :---: | :--------------: | :-------: | :--------: | :----------------: | :--------: | :--------: | :-----------: |
| 1     | `dense_model`    | 0         | 305,290    | 0                  | 305,290    | 305,290    | 0             |
| 2     | `conv_model`     | 320       | 25,930     | 0                  | 26,250     | 26,250     | 0             |
| 3     | `small_cnn`      | 18,816    | 2,890      | 0                  | 21,706     | 21,706     | 0             |
| 4     | `lenet5_cifar10` | 2,872     | 59,134     | 0                  | 62,006     | 62,006     | 0             |
| 5     | `alexnet_like`   | 934,240   | 17,350,666 | 0                  | 18,284,906 | 18,284,906 | 0             |
| 6     | `vgg11`          | 9,219,328 | 25,214,986 | 0                  | 34,434,314 | 34,434,314 | 0             |
| 7     | `batchnorm`      | 369,216   | 1,185,290  | 1,792              | 1,556,298  | 1,555,402  | 896           |

BatchNormalization 이 없는 여섯 model 은 Non-trainable params 가 0 이다.

`model.summary()` 의 Total params 옆 괄호 안 값 ([B.2](#b2-example) 의 출력) 은 weight 가 차지하는 memory 이다. Weight 하나는 float32 로 4 byte 이므로, `batchnorm` model 은 $1{,}556{,}298 \times 4 = 6{,}225{,}192$ byte 이고, 이를 $1024^2$ 으로 나눈 5.94 MB 가 그 괄호 안에 나온다.

### 6.6 Other Layers

이 꼭지는 Goal 3 의 계산이다. LSTM 에 shape 이 (None, 5, 8) 인 입력을 주고 `units=16` 으로 두면, $n_{in} = 8$, $u = 16$ 을 Table 3 의 식에 넣는다.

```math
4 (8 \times 16 + 16^2 + 16) = 4 \times 400 = 1{,}600
\hspace{19em} (19)
```

MultiHeadAttention 에 query 와 value 로 shape 이 (None, 5, 16) 인 입력을 주고 `num_heads=4`, `key_dim=8` 로 두면, $n_q = n_k = n_v = 16$, $h = 4$, $d_k = d_v = 8$ 을 Table 3 의 식에 넣는다.

```math
3 \times (16 + 1) \times 4 \times 8 + 4 \times 8 \times 16 + 16 = 1{,}632 + 528 = 2{,}160
\hspace{19em} (20)
```

같은 방법으로 구한 값은 아래 Table 9 이며, 모두 Keras 3.16.0 의 `count_params()` 값과 같다.

Table 9. Param # of other layers, worked values

| Layer                 | Argument                                               | Input Shape | Param # |
| :-------------------: | :----------------------------------------------------: | :---------: | :-----: |
| Embedding             | `input_dim=1000, output_dim=64`                        | (10,)       | 64,000  |
| Conv1D                | `filters=16, kernel_size=3`                            | (20, 8)     | 400     |
| SeparableConv2D       | `filters=16, kernel_size=3`                            | (10, 10, 8) | 216     |
| DepthwiseConv2D       | `kernel_size=3`                                        | (10, 10, 8) | 80      |
| SimpleRNN             | `units=16`                                             | (5, 8)      | 400     |
| LSTM                  | `units=16`                                             | (5, 8)      | 1,600   |
| GRU                   | `units=16`                                             | (5, 8)      | 1,248   |
| Bidirectional         | `LSTM(16)` 을 감쌈                                     | (5, 8)      | 3,200   |
| Normalization         | 기본값                                                 | (16,)       | 33      |
| LayerNormalization    | 기본값                                                 | (10, 16)    | 32      |
| RMSNormalization      | 기본값                                                 | (10, 16)    | 16      |
| MultiHeadAttention    | `num_heads=4, key_dim=8`                               | (5, 16)     | 2,160   |
| GroupedQueryAttention | `head_dim=8, num_query_heads=4, num_key_value_heads=2` | (5, 16)     | 1,616   |
| PReLU                 | 기본값                                                 | (5, 5, 16)  | 400     |

## 7. Application

Layer 의 인자를 바꾸면 아래 Table 10 처럼 식이 바뀌거나 그대로이다. 값은 Keras 3.16.0 에서 layer 를 만들어 `count_params()` 로 확인했다.

Table 10. Effect of layer arguments on Param #

| Layer              | Argument                         | Input Shape  | Effect                                     | Param # |
| :----------------: | :------------------------------: | :----------: | :----------------------------------------: | :-----: |
| Conv2D             | `filters=32, kernel_size=3`      | (28, 28, 1)  | 식 (5) 그대로                              | 320     |
| Conv2D             | 위에 `strides=2, padding='same'` | (28, 28, 1)  | 바뀌지 않음                                | 320     |
| Conv2D             | `filters=32, kernel_size=3`      | (14, 14, 32) | 식 (5) 그대로                              | 9,248   |
| Conv2D             | 위에 `groups=4`                  | (14, 14, 32) | 식 (5) 의 $c_{in}$ 이 $c_{in} / 4$ 로 바뀜 | 2,336   |
| Dense              | `units=10`                       | (2592,)      | 식 (7) 그대로                              | 25,930  |
| Dense              | 위에 `use_bias=False`            | (2592,)      | 식 (7) 에서 뒤의 $n_{out}$ 이 빠짐         | 25,920  |
| BatchNormalization | 기본값                           | (28, 28, 64) | 식 (9) 그대로                              | 256     |
| BatchNormalization | `scale=False`                    | (28, 28, 64) | $\gamma$ 가 빠져 $3c$ 로 바뀜              | 192     |

`layer.trainable = False` 로 두면 그 layer 의 Param # 는 그대로이고, 모든 원소가 Trainable params 에서 Non-trainable params 로 옮겨 간다. 이때는 Non-trainable params 가 BatchNormalization 행을 모두 더한 값의 절반이라는 계산이 성립하지 않는다.

`model.summary()` 의 인자, 실행 예시, model type 별 출력은 [Appendix B](#appendix-b-modelsummary) 에, Keras layer 의 분류와 layer 정보를 읽는 방법은 [Appendix C](#appendix-c-keras-layers) 에 있다.

## References

<a id="ref-1"></a>
[1] Keras. [Conv2D layer](https://keras.io/api/layers/convolution_layers/convolution2d/). Keras 3 API documentation.<br>
<a id="ref-2"></a>
[2] Keras. [Dense layer](https://keras.io/api/layers/core_layers/dense/). Keras 3 API documentation.<br>
<a id="ref-3"></a>
[3] Keras. [BatchNormalization layer](https://keras.io/api/layers/normalization_layers/batch_normalization/). Keras 3 API documentation.<br>
<a id="ref-4"></a>
[4] Keras. [Model class, summary method](https://keras.io/api/models/model/#summary-method). Keras 3 API documentation.<br>
<a id="ref-5"></a>
[5] Keras. [Layers API](https://keras.io/api/layers/). Keras 3 API documentation.

---

## Appendix A. Terminology

- **activation function**: layer 의 출력값마다 적용하는 비선형 함수 (ReLU 처럼)
- **backend**: Keras 가 계산을 맡기는 library (JAX, PyTorch, TensorFlow)
- **bias**: filter 나 unit 마다 하나씩 더하는 학습 값
- **build**: layer 가 입력의 shape 을 받아 weight 배열을 만드는 단계
- **channel**: feature map 이나 image 의 마지막 축을 따라 나뉜 2 차원 배열 하나
- **docstring**: Python 의 함수나 class 정의 바로 아래에 둔 설명 문자열
- **feature map**: Conv2D 의 filter 하나를 입력 전체에 적용해 얻은 2 차원 출력
- **filter**: 입력 위를 옮겨 다니며 곱하는 weight 묶음 하나
- **forward pass**: 입력에서 layer 를 차례로 계산해 출력을 얻는 계산
- **gate**: LSTM 과 GRU 가 값을 얼마나 남기고 더할지를 정하는 계산 하나. Gate 마다 kernel, recurrent kernel, bias 를 따로 가진다
- **head**: MultiHeadAttention 과 GroupedQueryAttention 이 query, key, value 를 나누어 따로 계산하는 단위 하나
- **kernel**: Conv2D 나 Dense 가 입력에 곱하는 weight 전체를 담은 배열
- **moving mean**: BatchNormalization 이 training 중 batch 의 평균을 지수 이동 평균으로 모은 값
- **moving variance**: BatchNormalization 이 training 중 batch 의 분산을 지수 이동 평균으로 모은 값
- **overfitting**: training data 에서는 오차가 작지만 새 data 에서는 오차가 커지는 현상
- **query, key, value**: attention layer 가 받는 세 입력. Query 와 key 로 가중치를 구하고, 그 가중치로 value 를 더한다
- **recurrent kernel**: recurrent layer 가 앞 시점의 출력에 곱하는 weight 배열
- **skip connection**: 한 layer 의 출력을 중간 layer 를 건너 뒤 layer 에 더하거나 이어 붙이는 연결
- **tensor**: Keras 의 layer 가 주고받는 다차원 배열
- **unit**: Dense 의 출력값 하나를 계산하는 단위
- **weight**: layer 가 저장하고 계산에 쓰는 값

특수 기호는 아래처럼 읽는다.

- $|v|$: 영어로 "size of v", 한국어로 "v 의 원소 수" 라 읽는다.
- $\sum$: 영어로 "sum", 한국어로 "시그마" 또는 "합" 이라 읽는다.
- $\prod$: 영어로 "product", 한국어로 "곱" 이라 읽는다.
- $\in$: 영어로 "in", 한국어로 "속한다" 라 읽는다.

## Appendix B. Model.summary

### B.1 Arguments

Keras 의 `model.summary()` 의 인자는 아래 Table 11 의 여섯 개이며, 모두 기본값이 있다 [[4](#ref-4)].

Table 11. Arguments of Model.summary

| Argument         | Default | Meaning                                                                           |
| :--------------: | :-----: | :-------------------------------------------------------------------------------: |
| `line_length`    | `None`  | 출력 한 줄의 전체 글자 수                                                         |
| `positions`      | `None`  | 한 줄 안에서 열마다 끝나는 위치, `None` 이면 `[0.3, 0.6, 0.70, 1.]`               |
| `print_fn`       | `None`  | 출력을 한 줄씩 받는 함수, `None` 이면 `stdout` 에 쓴다                            |
| `expand_nested`  | `False` | `True` 이면 layer 로 든 model 의 layer 도 한 행씩 보인다                          |
| `show_trainable` | `False` | `True` 이면 layer 마다 `trainable` 값을 보이는 Trainable 열을 더한다              |
| `layer_range`    | `None`  | 보일 첫 layer 와 마지막 layer 의 이름, 정규 표현식 (regular expression) 도 받는다 |

Keras 3.16.0 의 `Model.summary` docstring 은 build 하기 전의 model 에서 `model.summary()` 를 부르면 `ValueError` 가 난다고 적지만, Keras 3.16.0 에서는 에러 없이 Output Shape 를 `?`, Param # 를 `0 (unbuilt)` 로 보였다.

### B.2 Example

아래 code 는 Keras 3.16.0 과 JAX backend 에서 실행한 예시이다.

```python
# Python
import keras
from keras import layers

model = keras.Sequential(
    [
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, use_bias=False),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(10),
    ],
    name="example",
)

model.summary(line_length=100, positions=[0.4, 0.7, 0.85, 1.0], show_trainable=True)
model.summary(layer_range=["conv2d", "re_lu"])
```

첫 호출의 출력은 아래이다.

```text
Model: "example"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                        ┃ Output Shape               ┃       Param # ┃   Trainable   ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ conv2d (Conv2D)                     │ (None, 26, 26, 32)         │           288 │       Y       │
├─────────────────────────────────────┼────────────────────────────┼───────────────┼───────────────┤
│ batch_normalization                 │ (None, 26, 26, 32)         │           128 │       Y       │
│ (BatchNormalization)                │                            │               │               │
├─────────────────────────────────────┼────────────────────────────┼───────────────┼───────────────┤
│ re_lu (ReLU)                        │ (None, 26, 26, 32)         │             0 │       -       │
├─────────────────────────────────────┼────────────────────────────┼───────────────┼───────────────┤
│ max_pooling2d (MaxPooling2D)        │ (None, 13, 13, 32)         │             0 │       -       │
├─────────────────────────────────────┼────────────────────────────┼───────────────┼───────────────┤
│ flatten (Flatten)                   │ (None, 5408)               │             0 │       -       │
├─────────────────────────────────────┼────────────────────────────┼───────────────┼───────────────┤
│ dense (Dense)                       │ (None, 10)                 │        54,090 │       Y       │
└─────────────────────────────────────┴────────────────────────────┴───────────────┴───────────────┘
 Total params: 54,506 (212.91 KB)
 Trainable params: 54,442 (212.66 KB)
 Non-trainable params: 64 (256.00 B)
```

- Param # 의 288, 128, 54,090 은 식 (6), 식 (9), 식 (7) 로 구한 $3 \times 3 \times 1 \times 32$, $4 \times 32$, $5{,}408 \times 10 + 10$ 이다.
- Trainable 열은 layer 의 `trainable` 값이며, weight 가 없는 layer 는 `-` 이다. `batch_normalization` 은 Y 이지만, 128 개 가운데 moving mean 과 moving variance 의 64 개는 Non-trainable params 에 든다.
- `positions` 의 마지막 열을 0.85 에서 1.0 까지로 넓혀 Trainable 열 제목이 잘리지 않게 했다. Terminal 폭이 100 글자일 때 `positions` 를 기본값으로 두면 열 제목이 `Traina…` 로 잘려 나왔다.

둘째 호출의 출력은 아래이다.

```text
Model: "example"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                         ┃ Output Shape                ┃         Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ conv2d (Conv2D)                      │ (None, 26, 26, 32)          │             288 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ batch_normalization                  │ (None, 26, 26, 32)          │             128 │
│ (BatchNormalization)                 │                             │                 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ re_lu (ReLU)                         │ (None, 26, 26, 32)          │               0 │
└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘
 Total params: 54,506 (212.91 KB)
 Trainable params: 54,442 (212.66 KB)
 Non-trainable params: 64 (256.00 B)
```

`layer_range` 는 표의 행만 `conv2d` 부터 `re_lu` 까지로 줄이고, 표 아래의 Total params, Trainable params, Non-trainable params 는 model 전체의 값 그대로 보인다.

### B.3 Model Types

Keras 의 model 은 만드는 방법에 따라 아래 Table 12 의 세 type 으로 나뉜다 [[4](#ref-4)].

Table 12. Keras model types

| Model Type | Definition                                              | Feature                                                          |
| :--------: | :-----------------------------------------------------: | :--------------------------------------------------------------: |
| Sequential | layer 목록을 받은 `keras.Sequential`                    | 한 입력에서 한 출력까지 layer 를 차례로 잇는다                   |
| Functional | `keras.Input` 에서 layer 호출을 이어 만든 `keras.Model` | 여러 입력과 출력, 분기, 병합, skip connection 을 만들 수 있다    |
| Subclassed | `keras.Model` 을 상속한 class                           | `__init__()` 에 layer 를 두고 `call()` 에 forward pass 를 적는다 |

세 type 에서 layer 가 이어지는 모양을 그리면 아래 Fig 4 이다.

```text
 Sequential                Functional                      Subclassed

   Input          Input A             Input B                 Input
     |               |                   |                      |
     v               v                   v            +-------------------+
   Dense           Dense               Dense          | call()            |
     |               |                   |            |   custom layers   |
     v               +---> Concatenate <-+            |   custom logic    |
   Dense                       |                      +-------------------+
     |                         v                                |
     v                       Output                             v
   Output                                                     Output
```

Fig 4. Layer connections of the three model types

- Sequential 은 layer 가 한 줄로 이어지며, [B.2](#b2-example) 의 `example` 이 이 type 이다.
- Functional 은 두 입력이 각각 Dense 를 지난 뒤 Concatenate 에서 합쳐진다.
- Subclassed 는 layer 사이의 연결이 `call()` 의 code 안에 있어, Keras 가 model 을 실행하기 전에는 연결을 알 수 없다.

아래 code 는 Fig 4 의 Functional 과 Subclassed 를 만들어 `model.summary()` 를 부른다.

```python
# Python
import keras
from keras import layers

input_a = keras.Input(shape=(8,), name="input_a")
input_b = keras.Input(shape=(4,), name="input_b")
merged = layers.Concatenate()([layers.Dense(16)(input_a), layers.Dense(16)(input_b)])
functional = keras.Model([input_a, input_b], layers.Dense(1)(merged), name="functional_example")
functional.summary()


class SubclassedExample(keras.Model):
    def __init__(self):
        super().__init__(name="subclassed_example")
        self.dense_1 = layers.Dense(16)
        self.dense_2 = layers.Dense(1)

    def call(self, inputs):
        return self.dense_2(self.dense_1(inputs))


subclassed = SubclassedExample()
subclassed.summary()
subclassed(keras.ops.zeros((1, 8)))
subclassed.summary()
```

Functional model 의 출력은 아래이다.

```text
Model: "functional_example"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                  ┃ Output Shape              ┃         Param # ┃ Connected to               ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ input_a (InputLayer)          │ (None, 8)                 │               0 │ -                          │
├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
│ input_b (InputLayer)          │ (None, 4)                 │               0 │ -                          │
├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
│ dense (Dense)                 │ (None, 16)                │             144 │ input_a[0][0]              │
├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
│ dense_1 (Dense)               │ (None, 16)                │              80 │ input_b[0][0]              │
├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
│ concatenate (Concatenate)     │ (None, 32)                │               0 │ dense[0][0], dense_1[0][0] │
├───────────────────────────────┼───────────────────────────┼─────────────────┼────────────────────────────┤
│ dense_2 (Dense)               │ (None, 1)                 │              33 │ concatenate[0][0]          │
└───────────────────────────────┴───────────────────────────┴─────────────────┴────────────────────────────┘
 Total params: 257 (1.00 KB)
 Trainable params: 257 (1.00 KB)
 Non-trainable params: 0 (0.00 B)
```

- Functional model 에는 Connected to 열이 더해져, 행마다 그 layer 가 입력으로 받는 layer 를 보인다.
- 두 `InputLayer` 행은 weight 가 없으므로 Param # 가 0 이다.
- `dense` 와 `dense_1` 의 144 와 80 은 식 (7) 로 구한 $8 \times 16 + 16$ 과 $4 \times 16 + 16$ 이고, `dense_2` 의 33 은 Concatenate 에서 나온 32 개 값을 받은 $32 \times 1 + 1$ 이다.

Subclassed model 을 실행하기 전에 부른 첫 `summary()` 의 출력은 아래이다.

```text
Model: "subclassed_example"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                         ┃ Output Shape                ┃         Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ dense_3 (Dense)                      │ ?                           │     0 (unbuilt) │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense_4 (Dense)                      │ ?                           │     0 (unbuilt) │
└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘
 Total params: 0 (0.00 B)
 Trainable params: 0 (0.00 B)
 Non-trainable params: 0 (0.00 B)
```

Subclassed model 에 shape 이 (1, 8) 인 값을 한 번 넣은 뒤에 부른 둘째 `summary()` 의 출력은 아래이다.

```text
Model: "subclassed_example"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                         ┃ Output Shape                ┃         Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ dense_3 (Dense)                      │ (1, 16)                     │             144 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense_4 (Dense)                      │ (1, 1)                      │              17 │
└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘
 Total params: 161 (644.00 B)
 Trainable params: 161 (644.00 B)
 Non-trainable params: 0 (0.00 B)
```

- 실행 전에는 layer 의 weight 가 아직 만들어지지 않아 Output Shape 가 `?`, Param # 가 `0 (unbuilt)` 이다.
- 실행 뒤의 144 와 17 은 식 (7) 로 구한 $8 \times 16 + 16$ 과 $16 \times 1 + 1$ 이다.
- Output Shape 의 첫 값은 `None` 대신 넣은 값의 batch 크기 1 이다. Subclassed model 에는 `keras.Input` 이 없어, Keras 가 실제로 받은 shape 을 보인다.

## Appendix C. Keras Layers

### C.1 Layer Categories

Keras 3 의 Layers API 문서는 `keras.layers` 의 layer 를 기능에 따라 아래 Table 13 의 12 개 category 로 나눈다 [[5](#ref-5)].

Table 13. Keras layer categories

| Category         | Layer                                                                                                            | Function                          |
| :--------------: | :--------------------------------------------------------------------------------------------------------------: | :-------------------------------: |
| Core             | Dense,<br>Embedding,<br>Lambda,<br>Masking,<br>EinsumDense,<br>Identity                                          | 기본 연산과 feature 변환          |
| Convolution      | Conv1D,<br>Conv2D,<br>Conv3D,<br>SeparableConv2D,<br>DepthwiseConv2D,<br>Conv2DTranspose                         | 공간에서 국소 pattern 학습        |
| Pooling          | MaxPooling2D,<br>AveragePooling2D,<br>GlobalMaxPooling2D,<br>GlobalAveragePooling2D,<br>AdaptiveAveragePooling2D | feature map 의 크기 축소          |
| Recurrent        | SimpleRNN,<br>LSTM,<br>GRU,<br>ConvLSTM2D,<br>Bidirectional,<br>TimeDistributed                                  | 순서가 있는 data 의 pattern 학습  |
| Preprocessing    | Normalization,<br>Rescaling,<br>Discretization,<br>TextVectorization,<br>StringLookup,<br>CategoryEncoding       | data 전처리                       |
| Normalization    | BatchNormalization,<br>LayerNormalization,<br>GroupNormalization,<br>UnitNormalization,<br>RMSNormalization      | 출력값의 normalization            |
| Regularization   | Dropout,<br>SpatialDropout2D,<br>GaussianDropout,<br>GaussianNoise,<br>AlphaDropout                              | overfitting 방지                  |
| Attention        | Attention,<br>MultiHeadAttention,<br>AdditiveAttention,<br>GroupedQueryAttention                                 | 위치 사이의 관계 학습             |
| Reshaping        | Reshape,<br>Flatten,<br>RepeatVector,<br>Permute,<br>Cropping2D,<br>UpSampling2D,<br>ZeroPadding2D               | tensor 의 shape 변환              |
| Merging          | Concatenate,<br>Add,<br>Subtract,<br>Multiply,<br>Average,<br>Maximum,<br>Minimum,<br>Dot                        | 여러 tensor 의 결합               |
| Activation       | ReLU,<br>LeakyReLU,<br>PReLU,<br>ELU,<br>Softmax                                                                 | activation function 적용          |
| Backend-specific | TorchModuleWrapper,<br>TFSMLayer,<br>JaxLayer,<br>FlaxLayer                                                      | backend 별 model 을 layer 로 사용 |

- Layer 열에는 category 마다 대표 layer 만 적었으며, 모든 이름이 Keras 3.16.0 의 `keras.layers` 에 있다.
- 이름이 2D 로 끝나는 Pooling, Recurrent, Regularization, Reshaping 의 layer 에는 1D 와 3D 판도 있다 (예: `MaxPooling1D`, `MaxPooling3D`).
- Keras 3.16.0 source 의 `keras/src/layers/` 아래 folder 11 개가 Backend-specific 을 뺀 11 개 category 와 하나씩 대응한다. Backend-specific 의 네 layer 는 `keras/src/utils/` 와 `keras/src/export/` 에 있다.
- 이 문서의 layer 는 Conv2D 가 Convolution, Dense 가 Core, BatchNormalization 이 Normalization, MaxPooling2D 가 Pooling, Flatten 이 Reshaping, ReLU 가 Activation, Concatenate 가 Merging 에 든다.

### C.2 Model and Layer Hierarchy

Model 의 세 type 과 그 model 이 가진 layer 의 관계를 그리면 아래 Fig 5 이다.

```text
                          keras.Model
                               |
          +--------------------+--------------------+
          |                    |                    |
     Sequential            Functional           Subclassed
          |                    |                    |
          +--------------------+--------------------+
                               |  model.layers
                               v
                          keras.layers
                               |
   +---------+---------+-------+-------+-----------+---------+
   |         |         |               |           |         |
 Dense    Conv2D      LSTM         Attention    Dropout    Others
```

Fig 5. Model types and the layers they hold

- 위 단은 class 의 상속 관계이다. `keras.Sequential` 과 Functional model 의 class 는 `keras.Model` 을 상속하고, Subclassed model 은 사용자가 `keras.Model` 을 상속해 만든 class 이다.
- 아래 단은 model 이 layer 를 가진 관계이며, model 이 가진 layer 는 `model.layers` 로 읽는다.
- `keras.Model` 도 `keras.layers.Layer` 를 상속하므로, model 하나를 다른 model 의 layer 로 넣을 수 있다. Table 11 의 `expand_nested` 는 이렇게 넣은 model 의 layer 를 보일지를 정한다.

### C.3 Layer Information

Model 과 layer 의 정보는 아래 Table 14 의 method 와 attribute 로 읽는다.

Table 14. Methods and attributes for layer information

| Method or Attribute    | Information                      |
| :--------------------: | :------------------------------: |
| `model.summary()`      | model 전체 구조의 요약           |
| `model.layers`         | model 이 가진 layer 의 list      |
| `layer.name`           | layer 의 이름                    |
| `type(layer).__name__` | layer 의 class 이름              |
| `layer.get_config()`   | layer 를 만든 인자의 dict        |
| `layer.get_weights()`  | layer 가 가진 weight 배열의 list |
| `layer.count_params()` | layer 의 Param #                 |
| `model.get_config()`   | model 구성의 dict                |

아래 code 는 [B.2](#b2-example) 의 `example` model 에서 Table 14 의 method 와 attribute 를 부른다.

```python
# Python
import keras
from keras import layers

model = keras.Sequential(
    [
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, use_bias=False),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(10),
    ],
    name="example",
)

for layer in model.layers:
    print(layer.name, type(layer).__name__, layer.count_params())

dense = model.layers[-1]
print(dense.get_config()["units"], dense.get_config()["use_bias"])
print([weight.shape for weight in dense.get_weights()])
print(len(model.get_config()["layers"]))
```

출력은 아래이다.

```text
conv2d Conv2D 288
batch_normalization BatchNormalization 128
re_lu ReLU 0
max_pooling2d MaxPooling2D 0
flatten Flatten 0
dense Dense 54090
10 True
[(5408, 10), (10,)]
7
```

- `count_params()` 의 288, 128, 0, 0, 0, 54090 은 B.2 의 `model.summary()` 에 나온 Param # 와 같다.
- `dense` 의 `get_weights()` 는 shape 이 (5408, 10) 인 kernel 과 (10,) 인 bias 이며, 두 배열의 원소 수가 식 (7) 의 $n_{in} \times n_{out}$ 과 $n_{out}$ 이다.
- `model.get_config()` 의 layer 는 7 개이며, `model.layers` 의 6 개에 `keras.Input` 이 만든 `InputLayer` 하나가 더해진 수이다.
