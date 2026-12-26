# From Neuron to Perceptron
Version 1 | Created: 2026-12-26 | Updated: 2026-12-26 02:02 CST<br>
총 610 줄 | 읽기 약 50 분 | 이해 약 2.5 시간 (이공계 학부 4학년 기준)

- [1. Neuron and Perceptron](#1-neuron-and-perceptron)
    - [1.1 Definitions](#11-definitions)
    - [1.2 Definitions in the Literature](#12-definitions-in-the-literature)
    - [1.3 History](#13-history)
- [2. Boundary Lines of One Neuron](#2-boundary-lines-of-one-neuron)
    - [2.1 Checking Procedure](#21-checking-procedure)
    - [2.2 AND: Separable](#22-and-separable)
    - [2.3 XOR: Not Separable](#23-xor-not-separable)
- [3. Weights and Bias That Set the Gate](#3-weights-and-bias-that-set-the-gate)
    - [3.1 Two Inputs](#31-two-inputs)
    - [3.2 More Than Two Inputs](#32-more-than-two-inputs)
- [4. Networks of Neurons](#4-networks-of-neurons)
    - [4.1 XOR with Two Layers](#41-xor-with-two-layers)
    - [4.2 Combinational Circuits](#42-combinational-circuits)
    - [4.3 Sequential Circuits](#43-sequential-circuits)
- [5. AND Learned from Data](#5-and-learned-from-data)
    - [5.1 Why Data Is Needed](#51-why-data-is-needed)
    - [5.2 Learning Step by Step](#52-learning-step-by-step)
    - [5.3 Code](#53-code)
- [6. Reason the Learning Ends](#6-reason-the-learning-ends)
    - [6.1 Idea](#61-idea)
    - [6.2 Derivation](#62-derivation)
    - [6.3 Check with AND and XOR](#63-check-with-and-and-xor)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
    - [A.1 Glossary](#a1-glossary)
    - [A.2 Abbreviations](#a2-abbreviations)
    - [A.3 Symbol Pronunciation](#a3-symbol-pronunciation)
- [Appendix B. Quiz](#appendix-b-quiz)
- [Appendix C. Gates and Circuits with Weights from 0 to 1](#appendix-c-gates-and-circuits-with-weights-from-0-to-1)
    - [C.1 Gates](#c1-gates)
    - [C.2 Circuits](#c2-circuits)
    - [C.3 Code](#c3-code)
- [Appendix D. Perceptron on Measured Values](#appendix-d-perceptron-on-measured-values)
    - [D.1 Data and Learning](#d1-data-and-learning)
    - [D.2 Code](#d2-code)

## 1. Neuron and Perceptron

Neuron 과 perceptron 은 계산식이 같고, weight 를 정하는 방법이 다르다. 사람이 정하면 neuron, data 로 학습하면 perceptron 이다.

<img src="neuron-to-perceptron-lecture-ko_fig/fig1.svg" width="606" style="max-width: 100%;" alt="Fig 1">

Fig 1. Same calculation and different ways to set the weights

### 1.1 Definitions

> **Definition: Neuron**<br>
> 입력이 $n$ 개일 때 $\mathbf{x} \in \mathbb{R}^n$ 을 입력 vector, $\mathbf{w} \in \mathbb{R}^n$ 을 weight vector, $b$ 를 bias 라 하자. Neuron 은 가중합 $\mathbf{w}^\top \mathbf{x} + b$ 가 0 보다 크면 1, 아니면 0 을 출력 $y$ 로 내보내는 계산 단위이며, $\mathbf{w}$ 와 $b$ 는 사람이 정한다.
>
> ```math
> y = \begin{cases} 1 & \mathbf{w}^\top \mathbf{x} + b \gt 0 \\ 0 & \mathbf{w}^\top \mathbf{x} + b \le 0 \end{cases} \hspace{19em} (1)
> ```

> **Definition: Perceptron**<br>
> Perceptron 은 neuron 의 계산식에 학습 규칙을 더한 것이다. 정답 $t$ 와 출력 $y$ 가 다를 때마다 양수인 learning rate $\eta$ 로 $\mathbf{w}$ 와 $b$ 를 고친다.
>
> ```math
> \mathbf{w} \leftarrow \mathbf{w} + \eta\,(t - y)\,\mathbf{x} \hspace{19em} (2)
> ```
>
> ```math
> b \leftarrow b + \eta\,(t - y) \hspace{19em} (3)
> ```

기준을 0 대신 threshold $\theta$ 로 적어도 같은 식이다. $\mathbf{w}^\top \mathbf{x} + b \gt 0$ 은 $\mathbf{w}^\top \mathbf{x} \gt \theta$ 와 같고, $\theta = -b$ 이다.

### 1.2 Definitions in the Literature

Perceptron 이라는 이름은 문헌마다 가리키는 대상이 다르다.

Table 1. Definitions of neuron and perceptron by source

| Term | Definition | Source |
| :---: | :---: | :---: |
| Neuron | 입력의 합이 threshold 를 넘으면 켜지는 단위. Weight 는 정수 | McCulloch 와 Pitts 의 논문 해설 [[1](#ref-1)] |
| Perceptron | Binary classifier 를 학습하는 algorithm | Wikipedia, Perceptron [[2](#ref-2)] |
| Perceptron | 직선 하나로 나뉘는 논리 함수 | Wikipedia, Linear separability [[3](#ref-3)] |

이 문서는 둘째 정의를 따라, 학습 규칙이 있는 것만 perceptron 이라 부른다. 사람이 weight 를 정한 것을 neuron 으로 따로 부르는 것은 이 문서의 구분이다.

### 1.3 History

논리 회로를 만들 수 있다는 점은 1943 년의 neuron 에서 강조되었고, 1958 년의 perceptron 은 학습을 강조했다.

Table 2. Emphasis of three early studies

| Year | Study | Emphasis |
| :---: | :---: | :---: |
| 1943 | McCulloch 와 Pitts 의 neuron [[4](#ref-4)] | Neuron 은 켜지거나 꺼지므로 신경의 동작을 논리식으로 다룰 수 있다. Neuron 을 연결하면 어떤 논리 함수도 나타낼 수 있다. |
| 1958 | Rosenblatt 의 perceptron [[5](#ref-5)] | 세부 구조를 모르는 뇌에는 논리식이 덜 적합하다고 보고 확률로 model 을 만들었다. 강조점이 논리에서 학습으로 옮겨 갔다. |
| 1969 | Minsky 와 Papert 의 *Perceptrons* [[6](#ref-6)] | 단층 perceptron 이 XOR 같은 함수를 계산하지 못한다는 한계를 보였다. 신경망 연구가 한동안 위축되는 데 영향을 주었다. |

## 2. Boundary Lines of One Neuron

Neuron 하나는 직선 하나로 나뉘는 함수만 계산한다. 입력이 2 개이면 $w_1 x_1 + w_2 x_2 + b = 0$ 이 평면 위의 직선이고, 그 직선의 한쪽에서만 출력이 1 이기 때문이다. 0 과 1 만 입력하면 neuron 하나가 logic gate 하나가 된다.

<img src="neuron-to-perceptron-lecture-ko_fig/fig2.svg" width="606" style="max-width: 100%;" alt="Fig 2">

Fig 2. Four input points and boundary lines of each gate

- **(a), (b)**: AND 와 OR 은 출력이 1 인 점과 0 인 점이 직선 하나로 나뉜다.
- **(c)**: XOR 은 직선 2 개가 필요하다. Neuron 하나로는 만들 수 없는 반례이다.

> **Definition: Linearly separable**<br>
> 출력이 1 인 모든 입력에서 $\mathbf{w}^\top \mathbf{x} + b \gt 0$ 이고 출력이 0 인 모든 입력에서 $\mathbf{w}^\top \mathbf{x} + b \le 0$ 인 $\mathbf{w}$ 와 $b$ 가 있으면, 그 함수는 linearly separable 하다.

### 2.1 Checking Procedure

Truth table 이 있으면 아래 순서로 linearly separable 한지 확인한다.

1. Truth table 의 행마다 부등식을 하나씩 적는다. 출력이 1 이면 $\mathbf{w}^\top \mathbf{x} + b \gt 0$, 0 이면 $\mathbf{w}^\top \mathbf{x} + b \le 0$ 이다.
2. 모든 부등식을 만족하는 $\mathbf{w}$ 와 $b$ 를 찾는다.
3. 찾으면 linearly separable 하고, 그 값이 gate 의 weight 와 bias 이다.
4. 부등식끼리 모순되면 linearly separable 하지 않다.

### 2.2 AND: Separable

AND 의 부등식 4 개는 $w_1 = w_2 = 1$, $b = -1.5$ 로 모두 만족된다.

Table 3. Inequalities of AND

| $x_1$ | $x_2$ | $y$ | Condition | Sum at $w_1 = w_2 = 1$ and $b = -1.5$ |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 0 | 0 | $b \le 0$ | -1.5 |
| 0 | 1 | 0 | $w_2 + b \le 0$ | -0.5 |
| 1 | 0 | 0 | $w_1 + b \le 0$ | -0.5 |
| 1 | 1 | 1 | $w_1 + w_2 + b \gt 0$ | 0.5 |

### 2.3 XOR: Not Separable

XOR 의 부등식 4 개는 서로 모순된다.

Table 4. Inequalities of XOR

| $x_1$ | $x_2$ | $y$ | Condition |
| :---: | :---: | :---: | :---: |
| 0 | 0 | 0 | $b \le 0$ |
| 0 | 1 | 1 | $w_2 + b \gt 0$ |
| 1 | 0 | 1 | $w_1 + b \gt 0$ |
| 1 | 1 | 0 | $w_1 + w_2 + b \le 0$ |

가운데 두 식을 더하면 $w_1 + w_2 + 2b \gt 0$, 즉 $w_1 + w_2 + b \gt -b$ 이다. 첫 식에서 $-b \ge 0$ 이므로 $w_1 + w_2 + b \gt 0$ 이고, 이는 마지막 식과 모순이다.

2 입력 논리 함수 16 개 중 14 개는 linearly separable 하고, XOR 과 XNOR 2 개만 그렇지 않다.

## 3. Weights and Bias That Set the Gate

같은 neuron 이라도 weight 와 bias 를 바꾸면 다른 gate 가 된다. $w_1 = w_2 = 1$ 로 두고 $b$ 만 바꾸어도 출력은 네 가지로 갈린다.

<img src="neuron-to-perceptron-lecture-ko_fig/fig3.svg" width="606" style="max-width: 100%;" alt="Fig 3">

Fig 3. Output of one neuron by bias

- **굵은 선**: 그 입력의 출력이 1 이 되는 $b$ 의 범위이다. 00 은 $b \gt 0$, 01 과 10 은 $b \gt -1$, 11 은 $b \gt -2$ 이다.
- **AND**: $-2 \lt b \le -1$ 이면 11 에서만 1 이다.
- **OR**: $-1 \lt b \le 0$ 이면 00 에서만 0 이다.
- **Gate 가 되지 않는 범위**: $b \le -2$ 이면 항상 0, $b \gt 0$ 이면 항상 1 이다.

### 3.1 Two Inputs

NAND 와 NOR 은 AND 와 OR 에서 $w_1$, $w_2$, $b$ 의 부호를 모두 바꾼 것이다.

Table 5. Weights, bias, and outputs of four gates

| Gate | $w_1$ | $w_2$ | $b$ | 00 | 01 | 10 | 11 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AND | 1 | 1 | -1.5 | 0 | 0 | 0 | 1 |
| OR | 1 | 1 | -0.5 | 0 | 1 | 1 | 1 |
| NAND | -1 | -1 | 1.5 | 1 | 1 | 1 | 0 |
| NOR | -1 | -1 | 0.5 | 1 | 0 | 0 | 0 |

AND 와 OR 의 $b$ 는 위 두 범위의 한가운데 값이다. Weight 와 threshold 를 0 에서 1 사이로 제한해도 모든 gate 를 만들 수 있으며, 그 방법은 [Appendix C](#appendix-c-gates-and-circuits-with-weights-from-0-to-1) 에 있다.

### 3.2 More Than Two Inputs

입력이 $n$ 개일 때도 weight 를 모두 1 로 두고 $b$ 만 바꾼다. 가중합이 1 의 개수에 $b$ 를 더한 값이므로, $b$ 가 필요한 1 의 개수를 정한다.

Table 6. Bias of gates with n inputs

| Function | $b$ | Condition for output 1 |
| :---: | :---: | :---: |
| $n$ 입력 AND | $-(n - 0.5)$ | 1 이 $n$ 개 |
| $n$ 입력 OR | $-0.5$ | 1 이 1 개 이상 |
| $n$ 개 중 $k$ 개 이상 | $-(k - 0.5)$ | 1 이 $k$ 개 이상 |

## 4. Networks of Neurons

Neuron 을 연결하면 neuron 하나로 안 되는 계산도 할 수 있다. 앞으로만 연결하면 어떤 truth table 도 만들 수 있고, 출력을 입력으로 돌려보내면 1 bit 를 기억한다.

<img src="neuron-to-perceptron-lecture-ko_fig/fig4.svg" width="606" style="max-width: 100%;" alt="Fig 4">

Fig 4. Neurons connected forward and with feedback

- **(a)**: [2.3](#23-xor-not-separable) 에서 neuron 하나로 안 되던 XOR 이 neuron 3 개, 2 층으로 된다. 화살표의 수는 weight 이다.
- **(b)**: NOR 2 개가 서로의 출력을 입력으로 받는다.

### 4.1 XOR with Two Layers

1 층의 OR 은 00 을, NAND 는 11 을 걸러 내고, 2 층의 AND 가 둘을 합친다.

```math
x_1 \oplus x_2 = (x_1 \lor x_2) \land \lnot (x_1 \land x_2) \hspace{19em} (4)
```

Table 7. Outputs of the two layers

| $x_1$ | $x_2$ | $h_1$ = OR | $h_2$ = NAND | $y$ = AND($h_1$, $h_2$) |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 0 | 0 | 1 | 0 |
| 0 | 1 | 1 | 1 | 1 |
| 1 | 0 | 1 | 1 | 1 |
| 1 | 1 | 1 | 0 | 0 |

1 층은 입력 $(x_1, x_2)$ 를 1 층의 출력 $(h_1, h_2)$ 로 옮긴다. 01 과 10 이 같은 점 $(1, 1)$ 로 모이므로 2 층에서는 직선 하나로 나뉜다. Layer 를 쌓는 이유가 이것이다.

이 방법은 일반화된다. 출력이 1 인 행마다 1 층에 AND 를 하나씩 두고 2 층에서 OR 로 묶으면, 어떤 truth table 도 2 층으로 구현된다. 이때 0 이어야 하는 입력의 weight 는 -1 로 둔다. 다만 1 층의 neuron 은 최대 $2^n$ 개까지 늘어난다. NAND 만으로도 모든 논리 함수를 만들 수 있으므로, neuron 을 연결하면 어떤 digital circuit 도 만들 수 있다.

### 4.2 Combinational Circuits

Combinational circuit 은 gate 를 앞으로만 연결해 만든다.

Table 8. Expressions of three combinational circuits

<table>
<tr><th align="center">Circuit</th><th align="center">Output</th><th align="center">Expression</th></tr>
<tr><td align="center" rowspan="2">Half adder</td><td align="center">C</td><td align="center">a AND b</td></tr>
<tr><td align="center">S</td><td align="center">a XOR b</td></tr>
<tr><td align="center" rowspan="2">Full adder</td><td align="center">cout</td><td align="center">a, b, cin 중 둘 이상이 1</td></tr>
<tr><td align="center">S</td><td align="center">a XOR b XOR cin</td></tr>
<tr><td align="center" rowspan="3">2:1 MUX</td><td align="center">p</td><td align="center">a AND (NOT s)</td></tr>
<tr><td align="center">q</td><td align="center">b AND s</td></tr>
<tr><td align="center">y</td><td align="center">p OR q</td></tr>
</table>

- **Half adder**: 두 bit a, b 를 더해 합 S 와 carry C 를 구한다.
- **Full adder**: 아래 bit 에서 올라온 carry cin 까지 세 bit 를 더해 합 S 와 carry cout 을 구한다. Full adder n 개를 cout 에서 다음 cin 으로 이으면 n-bit adder 이다.
- **2:1 MUX**: s = 0 이면 a, s = 1 이면 b 를 출력한다. 1 층의 p, q 와 2 층의 y 로 neuron 3 개이다.

### 4.3 Sequential Circuits

SR latch 는 값이 더 바뀌지 않을 때까지 아래 두 식을 반복해 계산한다. 첫 계산에는 저장되어 있던 $Q$ 와 $\bar{Q}$ 를 쓴다.

```math
Q = \mathrm{NOR}(R, \bar{Q}) \hspace{19em} (5)
```

```math
\bar{Q} = \mathrm{NOR}(S, Q) \hspace{19em} (6)
```

Table 9. Operation of the SR latch

| S | R | Next Q | Operation |
| :---: | :---: | :---: | :---: |
| 0 | 0 | Q | 유지 |
| 1 | 0 | 1 | 1 을 저장 |
| 0 | 1 | 0 | 0 을 저장 |
| 1 | 1 | 쓰지 않음 | $Q$ 와 $\bar{Q}$ 가 모두 0 이 됨 |

D latch 는 SR latch 앞에 gate 2 개를 두어 S 와 R 이 동시에 1 이 되지 않게 한 것이다. EN = 1 이면 D 를 따라가고, EN = 0 이면 값을 유지한다.

Table 10. Expressions of the D latch

| Signal | Expression |
| :---: | :---: |
| $S$ | D AND EN |
| $R$ | (NOT D) AND EN |
| $Q$ | NOR($R$, $\bar{Q}$) |
| $\bar{Q}$ | NOR($S$, $Q$) |

## 5. AND Learned from Data

[2.2](#22-and-separable) 에서 사람이 푼 AND 를 perceptron 으로 학습하면, weight 는 다르지만 네 입력의 출력은 모두 같다.

<img src="neuron-to-perceptron-lecture-ko_fig/fig5.svg" width="606" style="max-width: 100%;" alt="Fig 5">

Fig 5. Boundary lines of AND set by hand and AND learned from data

- **(a)**: 사람은 경계를 두 부류의 한가운데에 두었다.
- **(b)**: 학습한 경계는 점 10 에 닿아 있다. 이 점에서는 가중합이 정확히 0 이어서 출력은 0 이다.

### 5.1 Why Data Is Needed

입력이 하나 늘 때마다 truth table 이 두 배로 길어지므로, 사람이 부등식을 풀어 weight 를 정하는 방법은 곧 쓸 수 없게 된다.

Table 11. Number of inequalities by number of inputs

| Number of inputs | Rows of the truth table = inequalities |
| :---: | :---: |
| 2 | 4 |
| 10 | 1,024 |
| 20 | 1,048,576 |
| 30 | 1,073,741,824 |

입력이 온도나 압력 같은 측정값이면 값이 무수히 많아 truth table 을 아예 쓸 수 없다. 그래서 weight 를 data 로 정하는 방법이 필요하다. 측정값을 학습한 예는 [Appendix D](#appendix-d-perceptron-on-measured-values) 에 있다.

### 5.2 Learning Step by Step

$\mathbf{w} = (0, 0)$, $b = 0$, $\eta = 1$ 에서 시작해 00, 01, 10, 11 순서로 식 (1) 로 출력을 구하고, 틀리면 식 (2) 와 식 (3) 으로 고친다.

Table 12. First two epochs of learning AND

| Epoch | Input | Weighted sum | $y$ | $t$ | $t - y$ | $w_1$ | $w_2$ | $b$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 00 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 01 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 11 | 0 | 0 | 1 | 1 | 1 | 1 | 1 |
| 2 | 00 | 1 | 1 | 0 | -1 | 1 | 1 | 0 |
| 2 | 01 | 1 | 1 | 0 | -1 | 1 | 0 | -1 |
| 2 | 10 | 0 | 0 | 0 | 0 | 1 | 0 | -1 |
| 2 | 11 | 0 | 0 | 1 | 1 | 2 | 1 | 0 |

- **틀린 행**: $t - y$ 가 0 이 아닌 행이다. 이 행에서만 $w_1$, $w_2$, $b$ 가 바뀐다.
- **Epoch 1 의 11**: $t - y = 1$ 이므로 $\mathbf{x} = (1, 1)$ 을 $\mathbf{w}$ 에 더하고 $b$ 에 1 을 더한다.

같은 계산을 계속하면 6 회째 epoch 에 오류가 0 이 된다.

Table 13. Learning of AND by epoch

| Epoch | Errors | $w_1$ | $w_2$ | $b$ |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 1 | 1 | 1 | 1 |
| 2 | 3 | 2 | 1 | 0 |
| 3 | 3 | 2 | 1 | -1 |
| 4 | 2 | 2 | 2 | -1 |
| 5 | 1 | 2 | 1 | -2 |
| 6 | 0 | 2 | 1 | -2 |

### 5.3 Code

Table 13 은 아래 code 로 구한 값이다. 마지막 줄의 출력은 `([2, 1], -2, [1, 3, 3, 2, 1, 0])` 이다.

```python
def predict(w, b, x):
    return int(w[0]*x[0] + w[1]*x[1] + b > 0)

def train(data, eta=1, epochs=1000):
    w, b, log = [0, 0], 0, []
    for ep in range(1, epochs + 1):
        err = 0
        for x, t in data:                # x is the input, t is the answer
            e = t - predict(w, b, x)
            if e:                        # update only when wrong
                w = [w[0] + eta*e*x[0], w[1] + eta*e*x[1]]
                b += eta*e
                err += 1
        log.append(err)
        if err == 0:
            break
    return w, b, log

AND_DATA = [((0, 0), 0), ((0, 1), 0), ((1, 0), 0), ((1, 1), 1)]
print(train(AND_DATA))               # weights, bias, errors per epoch
```

## 6. Reason the Learning Ends

AND 의 학습이 끝난 것은 AND 가 linearly separable 하기 때문이고, 같은 규칙으로 XOR 을 학습하면 끝나지 않는다.

<img src="neuron-to-perceptron-lecture-ko_fig/fig6.svg" width="606" style="max-width: 100%;" alt="Fig 6">

Fig 6. Errors per epoch when learning AND and XOR

- **AND**: 6 회째부터 오류가 0 이고 weight 가 더 바뀌지 않는다.
- **XOR**: 3 회째부터 네 입력을 모두 틀린다. 2 회째 epoch 부터 끝날 때마다 $\mathbf{w} = (-1, 0)$, $b = 1$ 로 돌아오므로 같은 계산이 되풀이된다.

### 6.1 Idea

틀릴 때마다 weight 는 정답 방향으로 일정한 양 이상 나아간다. 반면 weight 의 L2 norm 은 천천히 커진다. 고친 횟수가 많아지면 두 사실이 함께 성립할 수 없으므로, 고치는 횟수에는 상한이 있다. 이 증명은 Novikoff 의 것이다 [[2](#ref-2)].

### 6.2 Derivation

$\eta = 1$ 이고 $\mathbf{w}$ 와 $b$ 를 0 에서 시작한다. $\mathbf{w}$ 와 $b$ 를 이은 vector 를 $\mathbf{v} = (\mathbf{w}, b) \in \mathbb{R}^{n+1}$, 입력에 1 을 이은 뒤 $t = 0$ 이면 부호를 바꾼 vector 를 $\mathbf{z} \in \mathbb{R}^{n+1}$ 이라 하자. $\mathbf{z}$ 는 $t = 1$ 이면 $(\mathbf{x}, 1)$, $t = 0$ 이면 $-(\mathbf{x}, 1)$ 이다. 그러면 식 (2) 와 식 (3) 은 한 식이 된다.

```math
\mathbf{v} \leftarrow \mathbf{v} + \mathbf{z} \hspace{19em} (7)
```

입력의 수가 유한하고 함수가 linearly separable 하면, 모든 입력에서 $\mathbf{u}^\top \mathbf{z} \ge \gamma$ 인 단위 vector $\mathbf{u} \in \mathbb{R}^{n+1}$ 와 양수 $\gamma$ 가 있다. 출력이 1 인 점의 가중합은 모두 0 보다 크므로, $b$ 를 조금 낮추어도 그대로 0 보다 크고, 출력이 0 인 점의 가중합은 0 보다 작아지기 때문이다. $\lVert \mathbf{z} \rVert$ 의 최댓값을 $R$, 고친 횟수를 $k$ 라 하자.

1. **아래 한계**: 한 번 고칠 때 $\mathbf{u}^\top \mathbf{v}$ 는 $\mathbf{u}^\top \mathbf{z}$, 즉 $\gamma$ 이상 커진다. 0 에서 시작해 $k$ 번 고치면 $k\gamma$ 이상이다. $\mathbf{u}$ 가 단위 vector 이므로 $\lVert \mathbf{v} \rVert \ge \mathbf{u}^\top \mathbf{v}$ 이다.

```math
\lVert \mathbf{v} \rVert \ge k \gamma \hspace{19em} (8)
```

2. **위 한계**: 틀린 입력에서는 $\mathbf{v}^\top \mathbf{z} \le 0$ 이다. 따라서 $\lVert \mathbf{v} + \mathbf{z} \rVert^2 = \lVert \mathbf{v} \rVert^2 + 2\mathbf{v}^\top \mathbf{z} + \lVert \mathbf{z} \rVert^2 \le \lVert \mathbf{v} \rVert^2 + R^2$ 이다. 한 번 고칠 때 $\lVert \mathbf{v} \rVert^2$ 은 $R^2$ 이하로 커진다.

```math
\lVert \mathbf{v} \rVert^2 \le k R^2 \hspace{19em} (9)
```

식 (8) 을 제곱해 식 (9) 와 이으면 $k^2 \gamma^2 \le k R^2$ 이고, 양변을 $k \gamma^2$ 으로 나누면 고친 횟수의 상한이 나온다.

```math
k \le \frac{R^2}{\gamma^2} \hspace{19em} (10)
```

### 6.3 Check with AND and XOR

- **AND 의 상한**: $\mathbf{z}$ 의 L2 norm 은 입력 11 에서 가장 크고 $R^2 = 1 + 1 + 1 = 3$ 이다. $\mathbf{w} = (2, 2)$, $b = -3$ 이면 입력 00, 01, 10, 11 의 $(\mathbf{w}, b)^\top \mathbf{z}$ 가 3, 1, 1, 1 이므로 가장 작은 값은 1 이다. $(2, 2, -3)$ 의 L2 norm 은 $\sqrt{17}$ 이므로 $\gamma = 1/\sqrt{17}$ 이고, 상한은 $3 \times 17 = 51$ 회이다.
- **AND 의 실제 횟수**: Table 13 의 오류를 더하면 $1 + 3 + 3 + 2 + 1 = 10$ 회이며 51 회보다 작다.
- **XOR**: Table 4 의 모순 때문에 모든 입력에서 $\mathbf{u}^\top \mathbf{z}$ 가 양수인 $\mathbf{u}$ 가 없다. 식 (8) 을 쓸 수 없으므로 상한도 없다. 오류가 0 이 되는 $\mathbf{w}$ 와 $b$ 가 없으니 학습은 끝나지 않는다.
- **경계가 점 10 에 닿는 이유**: 식 (2) 와 식 (3) 은 틀린 입력에서만 weight 를 고친다. 오류가 0 이 되면 경계가 점에 닿아 있어도 더 움직이지 않는다.

## References

<a id="ref-1"></a>[1] Wikipedia. [A Logical Calculus of the Ideas Immanent in Nervous Activity](https://en.wikipedia.org/wiki/A_Logical_Calculus_of_the_Ideas_Immanent_in_Nervous_Activity).<br>
<a id="ref-2"></a>[2] Wikipedia. [Perceptron](https://en.wikipedia.org/wiki/Perceptron).<br>
<a id="ref-3"></a>[3] Wikipedia. [Linear separability](https://en.wikipedia.org/wiki/Linear_separability).<br>
<a id="ref-4"></a>[4] McCulloch, W. S., & Pitts, W. (1943). [A Logical Calculus of the Ideas Immanent in Nervous Activity](https://doi.org/10.1007/BF02478259). *The Bulletin of Mathematical Biophysics*, 5(4), 115–133.<br>
<a id="ref-5"></a>[5] Rosenblatt, F. (1958). [The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain](https://doi.org/10.1037/h0042519). *Psychological Review*, 65(6), 386–408.<br>
<a id="ref-6"></a>[6] Minsky, M., & Papert, S. (1969). [Perceptrons](https://en.wikipedia.org/wiki/Perceptrons_%28book%29). Wikipedia.

---

## Appendix A. Terminology

### A.1 Glossary

- **bias**: 가중합에 더하는 상수 $b$.
- **carry**: 두 bit 이상을 더한 값이 2 이상일 때 윗 bit 로 올리는 1.
- **epoch**: 학습 data 전체를 한 번 도는 단위.
- **L2 norm**: 원소 제곱의 합에 제곱근을 취한 값.
- **latch**: 출력을 입력으로 되돌려 1 bit 를 유지하는 circuit.
- **learning rate**: Weight 를 고치는 양에 곱하는 양수 $\eta$.
- **step function**: 값이 0 보다 크면 1, 아니면 0 인 함수.
- **threshold**: 가중합이 넘어야 출력이 1 이 되는 값 $\theta$. $\theta = -b$ 이다.
- **truth table**: 가능한 모든 입력과 그 출력을 나열한 표.

### A.2 Abbreviations

- **EN**: Enable
- **MUX**: Multiplexer
- **NAND**: NOT AND
- **NOR**: NOT OR
- **SR**: Set-Reset
- **XNOR**: Exclusive NOR
- **XOR**: Exclusive OR

### A.3 Symbol Pronunciation

- $\mathbf{w}^\top$: 영어로 "w transpose", 한국어로 "더블유 트랜스포즈" 라 읽는다.
- $\bar{x}$: 영어로 "x bar", 한국어로 "엑스 바" 라 읽는다.
- $\gamma$: 영어로 "gamma", 한국어로 "감마" 라 읽는다.
- $\eta$: 영어로 "eta", 한국어로 "에타" 라 읽는다.
- $\theta$: 영어로 "theta", 한국어로 "세타" 라 읽는다.
- $\land$: 영어로 "and", 한국어로 "앤드" 라 읽는다.
- $\lor$: 영어로 "or", 한국어로 "오어" 라 읽는다.
- $\lnot$: 영어로 "not", 한국어로 "낫" 이라 읽는다.
- $\oplus$: 영어로 "x or", 한국어로 "엑스오어" 라 읽는다.
- $\leftarrow$: 영어로 "is updated to", 한국어로 "왼쪽 값을 오른쪽 값으로 바꾼다" 라 읽는다.

## Appendix B. Quiz

1. Neuron 과 perceptron 에서 같은 것 하나와 다른 것 하나를 적어라. ([꼭지 1](#1-neuron-and-perceptron))
2. XNOR 의 출력은 00, 01, 10, 11 에서 1, 0, 0, 1 이다. 부등식 4 개를 적고 모순됨을 보여라. ([꼭지 2](#2-boundary-lines-of-one-neuron))
3. $w_1 = w_2 = 1$ 이고 $b = -1$ 이면 어떤 gate 인가? ([꼭지 3](#3-weights-and-bias-that-set-the-gate))
4. 입력 5 개 중 3 개 이상이 1 일 때만 1 을 출력하는 neuron 의 weight 와 bias 를 정하라. ([3.2](#32-more-than-two-inputs))
5. Fig 4 (a) 에서 2 층의 AND 를 OR 로 바꾸면 네 입력의 출력은 무엇인가? ([4.1](#41-xor-with-two-layers))
6. OR 을 $\mathbf{w} = (0, 0)$, $b = 0$, $\eta = 1$ 에서 시작해 00, 01, 10, 11 순서로 학습한다. 첫 epoch 이 끝났을 때의 $w_1$, $w_2$, $b$ 와 오류 수를 구하라. ([5.2](#52-learning-step-by-step))
7. OR 에서 $\mathbf{w} = (2, 2)$, $b = -1$ 을 써서 고치는 횟수의 상한을 구하라. ([꼭지 6](#6-reason-the-learning-ends))

<details>
<summary>Show answers</summary>

1. 계산식인 식 (1) 이 같고, weight 를 정하는 방법이 다르다. Neuron 은 사람이 정하고 perceptron 은 data 로 학습한다.
2. 부등식은 $b \gt 0$, $w_2 + b \le 0$, $w_1 + b \le 0$, $w_1 + w_2 + b \gt 0$ 이다. 가운데 두 식을 더하면 $w_1 + w_2 + b \le -b$ 이고, 첫 식에서 $-b \lt 0$ 이므로 $w_1 + w_2 + b \lt 0$ 이다. 이는 마지막 식과 모순이다.
3. AND 이다. 가중합은 -1, 0, 0, 1 이고 0 은 출력 0 이다. $b = -1$ 은 AND 의 범위 $-2 \lt b \le -1$ 에 든다.
4. Weight 는 모두 1, $b = -(3 - 0.5) = -2.5$ 이다.
5. 1, 1, 1, 1 이다. OR 과 NAND 가운데 하나는 항상 1 이다.
6. $w_1 = 0$, $w_2 = 1$, $b = 1$, 오류 수 1 이다. 00 은 가중합이 0 이어서 맞고, 01 은 가중합이 0 이어서 틀리므로 $\mathbf{w} = (0, 1)$, $b = 1$ 로 바뀐다. 10 과 11 의 가중합은 1 과 2 이어서 맞다.
7. $R^2 = 3$ 이다. 입력 00, 01, 10, 11 의 $(\mathbf{w}, b)^\top \mathbf{z}$ 는 1, 1, 1, 3 이고 $(2, 2, -1)$ 의 L2 norm 은 3 이므로 $\gamma = 1/3$ 이다. 상한은 $3 \times 9 = 27$ 회이다.

</details>

## Appendix C. Gates and Circuits with Weights from 0 to 1

입력마다 반대값 $\bar{x} = 1 - x$ 를 함께 넣으면, weight 와 threshold $\theta$ 를 모두 0 에서 1 사이에 두고 모든 gate 와 circuit 을 만들 수 있다.

```math
y = \begin{cases} 1 & \mathbf{w}^\top \mathbf{x} \gt \theta \\ 0 & \mathbf{w}^\top \mathbf{x} \le \theta \end{cases} \hspace{19em} (11)
```

여기서 weight 는 $0 \le w_i \le 1$, threshold 는 $0 \le \theta \le 1$ 이다. Weight 가 0 이상이면 입력이 켜질 때 합이 줄어들지 않는다. 그래서 $x$ 만으로는 NOT, NAND, NOR 을 만들 수 없다. $\bar{x}$ 는 $x$ 가 켜질 때 꺼지므로, $\bar{x}$ 를 입력으로 쓰면 이 gate 들도 만들 수 있다.

### C.1 Gates

Weight 는 모두 0.5 이다. 입력이 2 개인 gate 의 $\theta$ 는 둘 다 켜져야 하면 0.75, 하나만 켜져도 되면 0.25 이다.

<img src="neuron-to-perceptron-lecture-ko_fig/fig7.svg" width="606" style="max-width: 100%;" alt="Fig 7">

Fig 7. Gates with weights from 0 to 1

- **NAND 와 OR**: 구조와 $\theta$ 가 같고, 입력만 $\bar{x}$ 와 $x$ 로 다르다. NOR 과 AND 도 그렇다.
- **XOR**: OR 과 NAND 의 출력을 AND 에 넣는 [4.1](#41-xor-with-two-layers) 의 연결을 그대로 쓴다.

### C.2 Circuits

다음 neuron 이 반대값을 필요로 하면, 그 반대값도 neuron 으로 만든다.

Table 14. Weighted sums and neuron counts of the circuits

<table>
<tr><th align="center">Circuit</th><th align="center">Output</th><th align="center">Weighted sum</th><th align="center">θ</th><th align="center">Neurons in the circuit</th></tr>
<tr><td align="center">Half adder</td><td align="center">S</td><td align="center">0.5 (NOT C) + 0.25 a + 0.25 b</td><td align="center">0.625</td><td align="center">3</td></tr>
<tr><td align="center" rowspan="2">Full adder</td><td align="center">cout</td><td align="center">0.5 a + 0.5 b + 0.5 cin</td><td align="center">0.75</td><td align="center" rowspan="2">3</td></tr>
<tr><td align="center">S</td><td align="center">0.5 (NOT cout) + 0.25 a + 0.25 b + 0.25 cin</td><td align="center">0.625</td></tr>
<tr><td align="center">2:1 MUX</td><td align="center">y</td><td align="center">0.5 (a AND (NOT s)) + 0.5 (b AND s)</td><td align="center">0.25</td><td align="center">3</td></tr>
<tr><td align="center">4-bit adder</td><td align="center">S, cout</td><td align="center">Full adder 4 개</td><td align="center">Full adder 와 같음</td><td align="center">12</td></tr>
<tr><td align="center">SR latch</td><td align="center">Q</td><td align="center">0.5 S + 0.5 (NOT R) + 0.5 Q</td><td align="center">0.75</td><td align="center">2</td></tr>
<tr><td align="center">D latch</td><td align="center">Q</td><td align="center">SR latch 와 같음</td><td align="center">0.75</td><td align="center">6</td></tr>
</table>

### C.3 Code

`P` 는 0 에서 1 사이를 벗어난 값이 들어오면 멈춘다. Gate 와 circuit 에 가능한 입력을 모두 넣어 확인했고 전부 truth table 과 일치했다. SR latch 에서 쓰지 않는 입력 S = R = 1 은 뺐다.

```python
def P(w, th):
    assert all(0 <= v <= 1 for v in (*w, th))   # enforce the range
    return lambda *x: int(sum(wi*xi for wi, xi in zip(w, x)) > th)

ALL2 = P((0.5, 0.5), 0.75)           # both inputs are 1
ANY2 = P((0.5, 0.5), 0.25)           # at least one input is 1
TWO3 = P((0.5, 0.5, 0.5), 0.75)      # at least two of three inputs are 1
SUM2 = P((0.25, 0.25, 0.5), 0.625)
SUM3 = P((0.25, 0.25, 0.25, 0.5), 0.625)

# a signal is a pair (value, inverted value)
def pair(x): return x, 1 - x

def AND(a, b):  return ALL2(a[0], b[0])
def OR(a, b):   return ANY2(a[0], b[0])
def NAND(a, b): return ANY2(a[1], b[1])
def NOR(a, b):  return ALL2(a[1], b[1])
def NOT(a):     return P((0.5,), 0.25)(a[1])
def ANDN(a, b): return ALL2(a[0], b[1])
def XOR(a, b):  return ALL2(OR(a, b), NAND(a, b))

def half(a, b):                      # S, C
    return SUM2(a[0], b[0], NAND(a, b)), AND(a, b)

def full(a, b, c):                   # S, (cout, inverted cout)
    m  = TWO3(a[0], b[0], c[0])
    mn = TWO3(a[1], b[1], c[1])
    return SUM3(a[0], b[0], c[0], mn), (m, mn)

def MUX(s, a, b): return ANY2(ANDN(a, s), AND(b, s))

def add(x, y, n=4):
    c, out = pair(0), 0
    for i in range(n):
        s, c = full(pair(x >> i & 1), pair(y >> i & 1), c)
        out |= s << i
    return out | c[0] << n

def SR(s, r, q):                     # q = (Q, inverted Q)
    return TWO3(s[0], r[1], q[0]), TWO3(s[1], r[0], q[1])

def D(d, en, q):
    s = AND(d, en), NAND(d, en)
    r = ANDN(en, d), ANY2(en[1], d[0])
    return SR(s, r, q)
```

## Appendix D. Perceptron on Measured Values

온도와 압력으로 양품과 불량을 나누는 문제에는 truth table 이 없다. 정답이 있는 data 만 있으므로 perceptron 으로 weight 를 학습한다.

### D.1 Data and Learning

아래 data 는 설명을 위해 만든 것이며 실측값이 아니다. 온도와 압력이 함께 높으면 불량이 되도록 했고, 경계에 아주 가까운 점은 뺐다. 온도 380 에서 420 °C 와 압력 2 에서 6 Torr 를 각각 0 에서 1 사이로 맞춘 뒤, [5.3](#53-code) 의 `train` 으로 학습했다.

<img src="neuron-to-perceptron-lecture-ko_fig/fig8.svg" width="606" style="max-width: 100%;" alt="Fig 8">

Fig 8. Example data of 40 points and the learned boundary line

Table 15. Learning result of the example data

| Item | Result |
| :---: | :---: |
| 학습 data | 40 개 (불량 18 개) |
| 1 회째 오류 수 | 9 |
| 2 회째 오류 수 | 0 |
| 학습한 $w_1$ | 1.303 |
| 학습한 $w_2$ | 0.773 |
| 학습한 $b$ | -1 |
| 0 에서 1 사이로 바꾼 $w_1$ | 1 |
| 0 에서 1 사이로 바꾼 $w_2$ | 0.5934 |
| 0 에서 1 사이로 바꾼 $\theta$ | 0.7677 |
| 학습에 쓰지 않은 새 data | 20 개 중 19 개 맞음 |

- **0 에서 1 사이로 바꾼 값**: $\mathbf{w}$ 와 $b$ 를 같은 양수로 나누어도 출력은 바뀌지 않으므로, $w_1$ 으로 나누고 $\theta = -b$ 로 적은 것이다.
- **새 data**: AND 에서는 네 입력을 모두 보고 학습했다. 이 예에서는 본 적 없는 입력에도 답을 구한다. 이것이 사람이 정한 neuron 과 학습한 perceptron 의 가장 큰 차이이다.

### D.2 Code

`scale` 은 온도, 압력, 정답의 목록을 받아 온도와 압력을 0 에서 1 사이로 맞춘다. 그 결과를 [5.3](#53-code) 의 `train` 에 넣는다.

```python
def scale(rows):                         # map temperature and pressure to 0-1
    return [(((T-380)/40, (p-2)/4), y) for T, p, y in rows]
```
