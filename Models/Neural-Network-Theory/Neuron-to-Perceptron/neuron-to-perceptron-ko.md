# From Neuron to Perceptron
Version 0 | Created: 2026-12-26 | Updated: 2026-12-26 00:09 GMT<br>
총 500 줄 | 읽기 약 40 분 | 이해 약 2 시간 (이공계 학부 4학년 기준)

- [1. Purpose of the Lecture](#1-purpose-of-the-lecture)
    - [1.1 Why This Lecture](#11-why-this-lecture)
    - [1.2 Flow of the Lecture](#12-flow-of-the-lecture)
    - [1.3 History of Logic Circuits and Perceptrons](#13-history-of-logic-circuits-and-perceptrons)
- [2. Neuron as a Logic Gate](#2-neuron-as-a-logic-gate)
- [3. Basic Gates](#3-basic-gates)
- [4. Weights Set by Hand](#4-weights-set-by-hand)
- [5. Two Layers for XOR](#5-two-layers-for-xor)
    - [5.1 Why One Neuron Fails](#51-why-one-neuron-fails)
    - [5.2 Solution with Two Layers](#52-solution-with-two-layers)
- [6. Combinational Circuits](#6-combinational-circuits)
    - [6.1 Half Adder](#61-half-adder)
    - [6.2 Full Adder](#62-full-adder)
    - [6.3 2:1 MUX](#63-21-mux)
- [7. Sequential Circuits](#7-sequential-circuits)
    - [7.1 SR Latch](#71-sr-latch)
    - [7.2 D Latch](#72-d-latch)
- [8. Weights Limited to 0 to 1](#8-weights-limited-to-0-to-1)
    - [8.1 Gates](#81-gates)
    - [8.2 Circuits](#82-circuits)
    - [8.3 Code](#83-code)
- [9. Limits of Weights Set by Hand](#9-limits-of-weights-set-by-hand)
- [10. Transition from Neuron to Perceptron](#10-transition-from-neuron-to-perceptron)
    - [10.1 Learning Rule](#101-learning-rule)
    - [10.2 Same AND from Two Methods](#102-same-and-from-two-methods)
- [11. Perceptron on Measured Values](#11-perceptron-on-measured-values)
    - [11.1 Data and Learning](#111-data-and-learning)
    - [11.2 Code](#112-code)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
    - [A.1 Glossary](#a1-glossary)
    - [A.2 Abbreviations](#a2-abbreviations)

## 1. Purpose of the Lecture

### 1.1 Why This Lecture

신경망이 어떤 계산을 할 수 있고 왜 layer 를 쌓아야 하는지를, 답이 정해진 가장 작은 예로 직접 확인하기 위한 강의이다.

- **Layer 가 필요한 이유**: XOR 은 neuron 하나로 안 되고 2 층이면 된다. Deep learning 이 layer 를 쌓는 이유를 손계산으로 증명할 수 있다.
- **Weight 의 의미**: 입력이 4 가지뿐이라 weight 와 threshold 가 출력을 어떻게 바꾸는지 전부 확인할 수 있다.
- **계산 능력**: Gate 를 만들 수 있으면 adder 와 기억 회로도 만들 수 있다. 즉, neuron 을 연결하면 digital circuit 이 하는 계산을 모두 할 수 있다.

### 1.2 Flow of the Lecture

Neuron 과 perceptron 은 계산식이 같고, weight 를 정하는 방법이 다르다. 이 강의는 사람이 weight 를 정하는 neuron 에서 시작해, data 로 weight 를 정하는 perceptron 으로 넘어간다.

1. **Neuron (꼭지 2 에서 8)**: 사람이 weight 를 정해 gate 와 circuit 을 만든다.
2. **한계 (꼭지 9)**: 입력이 늘면 사람이 weight 를 정할 수 없다.
3. **전환 (꼭지 10)**: 같은 neuron 에 학습 규칙을 더하면 perceptron 이 된다. 학습한 AND 와 사람이 정한 AND 를 비교한다.
4. **측정값 (꼭지 11)**: Truth table 이 없는 data 를 perceptron 으로 나눈다.

### 1.3 History of Logic Circuits and Perceptrons

논리 회로를 만들 수 있다는 점은 perceptron 보다 그 전신인 McCulloch–Pitts neuron 에서 강조되었다. Perceptron 은 학습을 강조했다.

Table 1. Emphasis of three early studies

| Year | Study | Emphasis |
| :---: | :---: | :---: |
| 1943 | McCulloch 와 Pitts 의 neuron [[1](#ref-1)] | Neuron 은 켜지거나 꺼지므로 신경의 동작을 논리식으로 다룰 수 있다. Neuron 을 연결하면 어떤 논리 함수도 나타낼 수 있다. |
| 1958 | Rosenblatt 의 perceptron [[2](#ref-2)] | 세부 구조를 모르는 뇌에는 논리식이 덜 적합하다고 보고 확률로 model 을 만들었다. 강조점이 논리에서 학습으로 옮겨 갔다. |
| 1969 | Minsky 와 Papert 의 *Perceptrons* [[3](#ref-3)] | 단층 perceptron 이 XOR 같은 함수를 계산하지 못한다는 한계를 보였다. 신경망 연구가 한동안 위축되는 데 영향을 주었다. |

이 강의의 gate 와 circuit 은 1943 년의 관점을, 꼭지 10 의 학습은 1958 년의 관점을, 꼭지 5 의 XOR 은 1969 년의 관점을 따른다.

## 2. Neuron as a Logic Gate

Neuron 은 입력에 weight 를 곱해 더하고, 그 값이 기준을 넘으면 1, 아니면 0 을 출력한다. 0 과 1 만 넣으면 neuron 하나가 logic gate 하나가 되고, weight 와 bias 가 gate 의 종류를 정한다. 꼭지 8 까지는 이 값을 사람이 정한다.

입력이 $n$ 개일 때 $\mathbf{x} \in \mathbb{R}^n$ 은 입력 vector, $\mathbf{w} \in \mathbb{R}^n$ 은 weight vector, $b$ 는 bias, $y$ 는 출력이다.

```math
y = \begin{cases} 1 & \mathbf{w}^\top \mathbf{x} + b \gt 0 \\ 0 & \mathbf{w}^\top \mathbf{x} + b \le 0 \end{cases} \hspace{19em} (1)
```

입력이 2 개이면 $w_1 x_1 + w_2 x_2 + b = 0$ 은 평면 위의 직선이다. 입력 조합은 정사각형의 꼭짓점 4 개이므로, gate 를 만드는 일은 출력이 1 인 꼭짓점과 0 인 꼭짓점을 직선으로 나누는 일이다.

<img src="neuron-to-perceptron-ko_fig/fig1.svg" width="606" style="max-width: 100%;" alt="Fig 1">

Fig 1. Four input points and boundary lines of each gate

- **(a), (b)**: AND 와 OR 은 직선 하나로 나뉜다.
- **(c)**: XOR 은 직선 2 개가 필요하다.

## 3. Basic Gates

AND 와 OR 은 neuron 하나로 된다.

Table 2. Weights, bias, and outputs of AND and OR

| Gate | $w_1$ | $w_2$ | $b$ | 00 | 01 | 10 | 11 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AND | 1 | 1 | -1.5 | 0 | 0 | 0 | 1 |
| OR | 1 | 1 | -0.5 | 0 | 1 | 1 | 1 |

Table 2 의 값은 경계를 두 부류의 한가운데에 둔 것이다. 두 gate 의 구조는 아래 Fig 2 이다.

<img src="neuron-to-perceptron-ko_fig/fig2.svg" width="606" style="max-width: 100%;" alt="Fig 2">

Fig 2. Neuron structure of AND and OR

- **AND 와 OR 의 차이는 $b$ 뿐이다.** 합이 2 일 때만 켜지면 AND, 1 이상에서 켜지면 OR 이다.
- **NAND 만으로 모든 논리 함수를 만들 수 있다.** 따라서 neuron 을 연결하면 어떤 digital circuit 도 만들 수 있다. NAND 의 구현은 [꼭지 8](#8-weights-limited-to-0-to-1) 에 있다.

입력이 $n$ 개일 때도 weight 를 모두 1 로 두고 $b$ 만 바꾼다.

Table 3. Bias of gates with n inputs

| Function | $b$ | Condition for output 1 |
| :---: | :---: | :---: |
| $n$ 입력 AND | $-(n - 0.5)$ | 1 이 $n$ 개 |
| $n$ 입력 OR | $-0.5$ | 1 이 1 개 이상 |
| $n$ 개 중 $k$ 개 이상 | $-(k - 0.5)$ | 1 이 $k$ 개 이상 |

## 4. Weights Set by Hand

Truth table 을 부등식으로 옮긴 뒤, 모든 부등식을 만족하는 weight 를 사람이 고른다. Truth table 의 한 행이 부등식 하나가 된다.

Table 4. Inequalities of AND

| $x_1$ | $x_2$ | $y$ | Condition | Sum at $w_1 = w_2 = 1$ and $b = -1.5$ |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 0 | 0 | $b \le 0$ | -1.5 |
| 0 | 1 | 0 | $w_2 + b \le 0$ | -0.5 |
| 1 | 0 | 0 | $w_1 + b \le 0$ | -0.5 |
| 1 | 1 | 1 | $w_1 + w_2 + b \gt 0$ | 0.5 |

$w_1 = w_2 = 1$ 로 두면 네 조건은 $-2 \lt b \le -1$ 로 줄어든다. 그 가운데 값이 -1.5 이다.

## 5. Two Layers for XOR

Neuron 하나로는 XOR 을 만들 수 없다. 2 입력 논리 함수 16 개 중 14 개는 하나로 되고, XOR 과 XNOR 2 개만 안 된다.

### 5.1 Why One Neuron Fails

XOR 의 truth table 을 부등식으로 옮기면 서로 모순된다.

Table 5. Inequalities of XOR

| $x_1$ | $x_2$ | $y$ | Condition |
| :---: | :---: | :---: | :---: |
| 0 | 0 | 0 | $b \le 0$ |
| 0 | 1 | 1 | $w_2 + b \gt 0$ |
| 1 | 0 | 1 | $w_1 + b \gt 0$ |
| 1 | 1 | 0 | $w_1 + w_2 + b \le 0$ |

가운데 두 식을 더하면 $w_1 + w_2 + 2b \gt 0$, 즉 $w_1 + w_2 + b \gt -b$ 이다. 첫 식에서 $-b \ge 0$ 이므로 $w_1 + w_2 + b \gt 0$ 이고, 이는 마지막 식과 모순이다.

### 5.2 Solution with Two Layers

Gate 3 개를 2 층으로 연결한다. 1 층의 OR 은 00 을, NAND 는 11 을 걸러 내고, 2 층의 AND 가 둘을 합친다.

```math
x_1 \oplus x_2 = (x_1 \lor x_2) \land \lnot (x_1 \land x_2) \hspace{19em} (2)
```

Table 6. Outputs of the two layers

| $x_1$ | $x_2$ | $h_1$ = OR | $h_2$ = NAND | $y$ = AND($h_1$, $h_2$) |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 0 | 0 | 1 | 0 |
| 0 | 1 | 1 | 1 | 1 |
| 1 | 0 | 1 | 1 | 1 |
| 1 | 1 | 1 | 0 | 0 |

1 층은 입력 $(x_1, x_2)$ 를 $(h_1, h_2)$ 로 옮긴다. 01 과 10 이 같은 점 $(1, 1)$ 로 모이므로 2 층에서는 직선 하나로 나뉜다.

이 방법은 일반화된다. 출력이 1 인 행마다 1 층에 AND 를 하나씩 두고 2 층에서 OR 로 묶으면, 어떤 truth table 도 2 층으로 구현된다. 다만 1 층의 neuron 은 최대 $2^n$ 개까지 늘어난다.

## 6. Combinational Circuits

Combinational circuit 은 gate 를 앞으로만 연결해 만든다. 각 circuit 의 weight 는 [8.2](#82-circuits) 에 있다.

### 6.1 Half Adder

두 bit $a$, $b$ 를 더해 합 S 와 carry C 를 구한다.

Table 7. Expressions of the half adder

| Output | Expression |
| :---: | :---: |
| C | a AND b |
| S | a XOR b |

### 6.2 Full Adder

아래 bit 에서 올라온 carry cin 까지 세 bit 를 더한다. Carry cout 은 셋 중 둘 이상이 1 일 때 1 이다.

Table 8. Expressions of the full adder

| Output | Expression |
| :---: | :---: |
| cout | a, b, cin 중 둘 이상이 1 |
| S | a XOR b XOR cin |

n-bit adder 는 full adder n 개를 cout 에서 다음 cin 으로 이어 만든다.

### 6.3 2:1 MUX

s = 0 이면 a, s = 1 이면 b 를 내보낸다. Neuron 3 개로 된다.

Table 9. Expressions of the 2:1 MUX

| Layer | Output | Expression |
| :---: | :---: | :---: |
| 1 | p | a AND (NOT s) |
| 1 | q | b AND s |
| 2 | y | p OR q |

## 7. Sequential Circuits

출력을 다시 입력으로 돌려보내면 neuron 이 1 bit 를 기억한다. Combinational circuit 은 앞으로만 흐르므로 기억이 없다.

### 7.1 SR Latch

NOR 2 개가 서로의 출력을 입력으로 받는다. 값이 더 바뀌지 않을 때까지 두 식을 반복해 계산한다.

```math
Q = \mathrm{NOR}(R, \bar{Q}) \hspace{19em} (3)
```

```math
\bar{Q} = \mathrm{NOR}(S, Q) \hspace{19em} (4)
```

<img src="neuron-to-perceptron-ko_fig/fig3.svg" width="606" style="max-width: 100%;" alt="Fig 3">

Fig 3. Feedback connection of the SR latch

Table 10. Operation of the SR latch

| S | R | Next Q | Operation |
| :---: | :---: | :---: | :---: |
| 0 | 0 | Q | 유지 |
| 1 | 0 | 1 | 1 을 저장 |
| 0 | 1 | 0 | 0 을 저장 |
| 1 | 1 | 쓰지 않음 | $Q$ 와 $\bar{Q}$ 가 모두 0 이 됨 |

### 7.2 D Latch

EN = 1 이면 D 를 따라가고, EN = 0 이면 값을 유지한다. SR latch 앞에 gate 2 개를 두면 S 와 R 이 동시에 1 이 되지 않는다.

Table 11. Expressions of the D latch

| Signal | Expression |
| :---: | :---: |
| $S$ | D AND EN |
| $R$ | (NOT D) AND EN |
| $Q$ | NOR($R$, $\bar{Q}$) |
| $\bar{Q}$ | NOR($S$, $Q$) |

## 8. Weights Limited to 0 to 1

입력마다 반대값 $\bar{x} = 1 - x$ 를 함께 넣으면, weight 와 threshold $\theta$ 를 모두 0 에서 1 사이에 두고 모든 gate 와 circuit 을 만들 수 있다.

```math
y = \begin{cases} 1 & \mathbf{w}^\top \mathbf{x} \gt \theta \\ 0 & \mathbf{w}^\top \mathbf{x} \le \theta \end{cases} \hspace{19em} (5)
```

여기서 weight 는 $0 \le w_i \le 1$, threshold 는 $0 \le \theta \le 1$ 이다. Weight 가 0 이상이면 입력이 켜질 때 합이 줄어들지 않는다. 그래서 $x$ 만으로는 NOT, NAND, NOR 을 만들 수 없다. $\bar{x}$ 는 $x$ 가 켜질 때 꺼지므로, $\bar{x}$ 를 입력으로 쓰면 이 gate 들도 만들 수 있다.

### 8.1 Gates

Weight 는 모두 0.5 이고, $\theta$ 는 둘 다 켜져야 하면 0.75, 하나만 켜져도 되면 0.25 이다.

<img src="neuron-to-perceptron-ko_fig/fig4.svg" width="606" style="max-width: 100%;" alt="Fig 4">

Fig 4. Gates with weights from 0 to 1

XOR 은 이 gate 3 개를 2 층으로 연결한 것이다.

<img src="neuron-to-perceptron-ko_fig/fig5.svg" width="606" style="max-width: 100%;" alt="Fig 5">

Fig 5. XOR with weights from 0 to 1

### 8.2 Circuits

다음 neuron 이 반대값을 필요로 하면, 그 반대값도 neuron 으로 만든다.

Table 12. Weighted sums and neuron counts of the circuits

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

### 8.3 Code

`P` 는 0 에서 1 사이를 벗어난 값이 들어오면 멈춘다. Gate 와 circuit 에 가능한 입력을 모두 넣어 확인했고 전부 truth table 과 일치했다.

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

## 9. Limits of Weights Set by Hand

입력이 하나 늘 때마다 truth table 이 두 배로 길어지므로, 사람이 부등식을 풀어 weight 를 정하는 방법은 곧 쓸 수 없게 된다.

Table 13. Number of inequalities by number of inputs

| Number of inputs | Rows of the truth table = inequalities |
| :---: | :---: |
| 2 | 4 |
| 10 | 1,024 |
| 20 | 1,048,576 |
| 30 | 1,073,741,824 |

입력이 온도나 압력 같은 측정값이면 값이 무수히 많아 truth table 을 아예 쓸 수 없다. 그래서 weight 를 data 로 정하는 방법이 필요하다.

## 10. Transition from Neuron to Perceptron

Neuron 의 계산식은 그대로 두고, 틀릴 때마다 weight 를 고치는 규칙 하나를 더하면 perceptron 이 된다.

### 10.1 Learning Rule

틀린 입력이 나올 때마다 weight 를 고친다. $t$ 는 정답, $y$ 는 출력, $\eta$ 는 learning rate 이다.

```math
\mathbf{w} \leftarrow \mathbf{w} + \eta\,(t - y)\,\mathbf{x} \hspace{19em} (6)
```

```math
b \leftarrow b + \eta\,(t - y) \hspace{19em} (7)
```

AND 를 $\mathbf{w} = (0, 0)$, $b = 0$, $\eta = 1$ 에서 시작해 00, 01, 10, 11 순서로 학습하면 6 회째에 오류가 0 이 된다.

Table 14. Learning of AND by epoch

| Epoch | Errors | $w_1$ | $w_2$ | $b$ |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 1 | 1 | 1 | 1 |
| 2 | 3 | 2 | 1 | 0 |
| 3 | 3 | 2 | 1 | -1 |
| 4 | 2 | 2 | 2 | -1 |
| 5 | 1 | 2 | 1 | -2 |
| 6 | 0 | 2 | 1 | -2 |

직선으로 나눌 수 있는 함수이면 이 학습은 유한한 횟수 안에 반드시 끝난다. XOR 은 [꼭지 5](#5-two-layers-for-xor) 에서 보았듯이 직선 하나로 나눌 수 없으므로 끝나지 않는다.

### 10.2 Same AND from Two Methods

학습한 weight 는 사람이 정한 값과 다르지만, 네 입력에 대한 출력은 모두 같다.

<img src="neuron-to-perceptron-ko_fig/fig6.svg" width="606" style="max-width: 100%;" alt="Fig 6">

Fig 6. Boundary lines of AND set by hand and AND learned from data

Table 15. Neuron and perceptron compared on AND

| Item | Neuron (section 4) | Perceptron (section 10) |
| :---: | :---: | :---: |
| 계산식 | 가중합 + step function | 가중합 + step function |
| Weight 를 정하는 방법 | 사람이 부등식을 푼다 | Data 로 학습한다 |
| 필요한 것 | Truth table 전체 | 정답이 있는 data |
| $w_1$ | 1 | 2 |
| $w_2$ | 1 | 1 |
| $b$ | -1.5 | -2 |

사람은 경계를 두 부류의 한가운데에 두었다. 학습은 오류가 0 이 되는 순간 멈추므로 경계가 점 10 에 닿아 있다. 이 점에서는 합이 정확히 0 이어서 출력은 0 이다.

$\mathbf{w}$ 와 $b$ 를 같은 양수로 나누어도 출력은 바뀌지 않는다. 학습한 값을 2 로 나누면 $\mathbf{w} = (1, 0.5)$, $\theta = 1$ 이 되어 꼭지 8 의 0 에서 1 사이 범위에 들어온다.

## 11. Perceptron on Measured Values

온도와 압력으로 양품과 불량을 나누는 문제에는 truth table 이 없다. 정답이 있는 data 만 있으므로 perceptron 으로 weight 를 학습한다.

### 11.1 Data and Learning

아래 data 는 설명을 위해 만든 것이며 실측값이 아니다. 온도와 압력이 함께 높으면 불량이 되도록 했고, 경계에 아주 가까운 점은 뺐다. 온도 380 에서 420 °C 와 압력 2 에서 6 Torr 를 각각 0 에서 1 사이로 맞춘 뒤, [10.1](#101-learning-rule) 과 같은 규칙으로 학습했다.

<img src="neuron-to-perceptron-ko_fig/fig7.svg" width="606" style="max-width: 100%;" alt="Fig 7">

Fig 7. Example data of 40 points and the learned boundary line

Table 16. Learning result of the example data

| Item | Result |
| :---: | :---: |
| 학습 data | 40 개 (불량 18 개) |
| 1 회째 오류 수 | 9 |
| 2 회째 오류 수 | 0 |
| 학습한 $w_1$ | 1.30 |
| 학습한 $w_2$ | 0.77 |
| 학습한 $b$ | -1 |
| 0 에서 1 사이로 바꾼 $w_1$ | 1 |
| 0 에서 1 사이로 바꾼 $w_2$ | 0.59 |
| 0 에서 1 사이로 바꾼 $\theta$ | 0.77 |
| 학습에 쓰지 않은 새 data | 20 개 중 19 개 맞음 |

AND 에서는 네 입력을 모두 보고 학습했다. 이 예에서는 본 적 없는 입력에도 답을 구한다. 이것이 사람이 정한 neuron 과 학습한 perceptron 의 가장 큰 차이이다.

### 11.2 Code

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

def scale(rows):                         # map temperature and pressure to 0-1
    return [(((T-380)/40, (p-2)/4), y) for T, p, y in rows]
```

## References

<a id="ref-1"></a>[1] McCulloch, W. S., & Pitts, W. (1943). [A Logical Calculus of the Ideas Immanent in Nervous Activity](https://en.wikipedia.org/wiki/A_Logical_Calculus_of_the_Ideas_Immanent_in_Nervous_Activity). Wikipedia.<br>
<a id="ref-2"></a>[2] Rosenblatt, F. (1958). [The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain](https://homepages.math.uic.edu/~lreyzin/papers/rosenblatt58.pdf). *Psychological Review*, 65(6), 386–408.<br>
<a id="ref-3"></a>[3] Minsky, M., & Papert, S. (1969). [Perceptrons](https://en.wikipedia.org/wiki/Perceptrons_%28book%29). Wikipedia.

---

## Appendix A. Terminology

### A.1 Glossary

- **bias**: 가중합에 더하는 상수 $b$.
- **carry**: 두 bit 이상을 더한 값이 2 이상일 때 윗 bit 로 올리는 1.
- **epoch**: 학습 data 전체를 한 번 도는 단위.
- **latch**: 출력을 입력으로 되돌려 1 bit 를 유지하는 circuit.
- **learning rate**: Weight 를 고치는 양에 곱하는 양수 $\eta$.
- **neuron**: 가중합에 step function 을 적용해 0 또는 1 을 출력하는 계산 단위. 이 문서에서는 weight 를 사람이 정한 것을 가리킨다.
- **perceptron**: Neuron 과 계산식이 같고, weight 를 data 로 학습한 것.
- **step function**: 값이 0 보다 크면 1, 아니면 0 인 함수.
- **threshold**: 가중합이 넘어야 출력이 1 이 되는 값 $\theta$. $\theta = -b$ 이다.
- **truth table**: 가능한 모든 입력과 그 출력을 나열한 표.

### A.2 Abbreviations

- **EN**: Enable
- **MUX**: Multiplexer
- **SR**: Set-Reset
