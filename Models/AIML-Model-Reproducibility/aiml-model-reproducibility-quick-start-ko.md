# AI/ML Model Reproducibility Quick Start
Version 4 | Created: 2026-06-01 | Updated: 2026-12-22 11:22 CST<br>
총 174 줄 | 읽기 약 10 분 | 이해 약 0.5 시간 (이공계 학부 4학년 기준)

- [1. Purpose](#1-purpose)
- [2. Taxonomy](#2-taxonomy)
- [3. Element Order of set](#3-element-order-of-set)
- [4. Root Causes](#4-root-causes)
    - [4.1 Matrix Multiplication per CPU](#41-matrix-multiplication-per-cpu)
    - [4.2 Weight Update per CPU](#42-weight-update-per-cpu)
    - [4.3 Python and Package Version](#43-python-and-package-version)
- [5. Remedies](#5-remedies)
    - [5.1 Fix Matrix Multiplication with MKL_CBWR](#51-fix-matrix-multiplication-with-mkl_cbwr)
    - [5.2 Fix Weight Update with fused Adam](#52-fix-weight-update-with-fused-adam)
    - [5.3 Use the Deployment Docker Image](#53-use-the-deployment-docker-image)
- [6. Models and Libraries](#6-models-and-libraries)
- [Appendix A. Terminology](#appendix-a-terminology)

## 1. Purpose

**Problem Statement**:<br>
AI/ML model 재현성에 대한 quick start guide 가 없다.

**Goal**:<br>
AI/ML model 재현성의 quick start guide 를 제공한다.

**Non-Goal**:<br>
AI/ML model 재현성의 세부를 다루지 않는다.

## 2. Taxonomy

같은 data 와 같은 code 로 학습한 model 의 학습 결과가 실행마다 달라지는 원인은 아래 Fig 1 이다.

```text
Non-reproducible training result
├── Element order of set
│   └── Set to list            list(set(x))              element order changes per process
└── Root causes
    ├── 1. Matrix product      X @ W                     summation order differs per CPU       (code)
    ├── 2. Weight update       m / (sqrt(v) + eps)       computation differs per CPU           (code)
    └── 3. Version                                       Python, package version differs       (environment)
```

Fig 1. Causes of non-reproducible training result

`list(set(x))` 는 한 machine 안에서도 process 마다 결과가 달라지며, `sorted(set(x))` 로 고친다. 근본 원인 셋 가운데 1 과 2 는 code 가 도는 CPU 에, 3 은 code 가 도는 Python 과 package 의 version 에 따라 결과가 달라진다. 네 원인은 서로 독립이므로 네 조치를 모두 적용해야 학습 결과가 같아진다.

## 3. Element Order of set

`list(set(x))` 대신 `sorted(set(x))` 를 써야 재현성이 생긴다. Python 의 `set` 은 원소의 순서를 정하지 않고, `str` 원소의 hash 값은 process 를 띄울 때마다 바뀌므로 (hash randomization), `list(set(x))` 가 돌려주는 순서도 process 마다 바뀐다. 이 순서로 feature 열의 차례나 category 의 encoding 번호를 정하면, 실행마다 model 이 받는 data 의 열 순서가 달라진다.

```python
# Python
colors = ["red", "green", "blue", "yellow", "red"]

columns = list(set(colors))    # order changes with each process
columns = sorted(set(colors))  # ['blue', 'green', 'red', 'yellow'] in every process
```

아래는 hash seed 를 1, 2, 3 으로 바꾸어 같은 code 를 세 번 실행한 출력이다. 왼쪽이 `list(set(x))`, 오른쪽이 `sorted(set(x))` 이다.

```text
['red', 'green', 'yellow', 'blue'] ['blue', 'green', 'red', 'yellow']
['blue', 'green', 'yellow', 'red'] ['blue', 'green', 'red', 'yellow']
['blue', 'green', 'yellow', 'red'] ['blue', 'green', 'red', 'yellow']
```

## 4. Root Causes

근본 원인은 행렬 곱셈과 가중치 update 의 CPU 별 연산 방식 차이 (code) 와, Python·package version 차이 (environment) 의 세 가지이다. 딥러닝 model 은 학습에서 가중치 update 를 여러 번 반복하므로, 1 과 2 로 생기는 아주 작은 차이가 누적되어 최종 학습 결과가 달라진다.

### 4.1 Matrix Multiplication per CPU

행렬 곱셈은 곱한 값을 더하는 순서가 CPU 마다 다르다. 부동소수점 덧셈은 결합법칙이 성립하지 않으므로, 더하는 순서가 바뀌면 결과의 마지막 자릿수가 바뀐다.

```python
# Python
print((0.1 + 0.2) + 0.3)  # 0.6000000000000001
print(0.1 + (0.2 + 0.3))  # 0.6
```

### 4.2 Weight Update per CPU

Adam optimizer 는 학습 step $t$ 마다 가중치를 아래 식 (1) 로 update 한다. 이 식의 sqrt 와 나눗셈을 계산하는 방식이 CPU 마다 다르다.

```math
\boldsymbol{\theta}_{t} = \boldsymbol{\theta}_{t-1} - \eta \frac{\hat{\mathbf{m}}_{t}}{\sqrt{\hat{\mathbf{v}}_{t}} + \epsilon} \hspace{19em} (1)
```

- $\boldsymbol{\theta} \in R^P$: 가중치 vector. $P$ 는 model 의 가중치 개수이고, 아래첨자 $t$ 는 학습 step 이다.
- $\hat{\mathbf{m}} \in R^P$, $\hat{\mathbf{v}} \in R^P$: gradient 의 1 차, 2 차 moment 추정값을 bias 보정한 vector.
- $\eta$: learning rate.
- $\epsilon$: 0 으로 나누는 것을 막는 작은 양수.
- sqrt 와 나눗셈은 vector 의 원소마다 계산한다.

### 4.3 Python and Package Version

개발 PC 와 운영 server 의 Python, numpy, torch version 이 다르면, 같은 함수라도 안에서 쓰는 구현이 달라 결과가 달라진다.

## 5. Remedies

조치는 꼭지 4 의 근본 원인마다 하나씩이다.

### 5.1 Fix Matrix Multiplication with MKL_CBWR

환경 변수 `MKL_CBWR` 를 `COMPATIBLE` 로 두어 numpy 의 행렬 곱셈 방식을 고정한다. numpy 를 import 하기 전에 설정해야 한다.

```bash
export MKL_CBWR=COMPATIBLE
```

```python
# Python
import os
os.environ["MKL_CBWR"] = "COMPATIBLE"  # must be set before numpy is imported

import numpy as np
```

`MKL_CBWR` 는 MKL 의 환경 변수이다. `np.show_config()` 가 출력한 `blas` 의 `name` 이 MKL 이 아니면 이 설정은 행렬 곱셈에 영향을 주지 않는다.

### 5.2 Fix Weight Update with fused Adam

`torch.optim.Adam` 에 `fused=True` 를 주어 가중치 update 방식을 고정한다.

```python
# Python
import torch

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, fused=True)
```

### 5.3 Use the Deployment Docker Image

Python 과 package version 을 운영 server 의 deployment Docker image 와 같게 둔다. 개발 PC 에 version 을 하나씩 맞추는 것보다, deployment Docker image (remote image) 를 PyCharm 이나 VS Code 의 Python interpreter 로 쓰는 것이 더 좋다. 그러면 개발 PC 와 운영 server 가 같은 deployment Docker image 에서 code 를 실행한다.

- PyCharm: `Settings` → `Python Interpreter` → `Add Interpreter` → `On Docker` 에서 deployment Docker image 를 고른다.
- VS Code: Dev Containers extension 을 설치하고, 저장소에 아래 `devcontainer.json` 을 둔 뒤 `Dev Containers: Reopen in Container` 를 실행한다.

```json
// .devcontainer/devcontainer.json
{
  "name": "deployment",
  "image": "<DEPLOYMENT_DOCKER_IMAGE>"
}
```

Deployment Docker image 의 version 은 아래 명령으로 확인한다.

```bash
docker run --rm <DEPLOYMENT_DOCKER_IMAGE> python -c "import sys, importlib.metadata as m; print(sys.version, m.version('numpy'), m.version('torch'))"
```

## 6. Models and Libraries

Table 1. Libraries for each remedy

| Method                    | Model               | Library                      | Note                                                  |
| :-----------------------: | :-----------------: | :--------------------------: | :---------------------------------------------------: |
| Element order of set      | All models          | `sorted`                     | set 의 원소를 정렬해 순서를 고정                      |
| Matrix multiplication fix | All models          | `numpy.show_config`          | numpy 가 MKL 을 쓰는지 확인                           |
| Weight update fix         | Deep learning model | `torch.optim.Adam`           | `fused=True` 로 가중치 update 방식을 고정             |
| Version match             | All models          | `importlib.metadata.version` | package version 을 읽어 deployment Docker image 와 대조 |

---

## Appendix A. Terminology

- **Adam**: gradient 의 1 차, 2 차 moment 추정값으로 가중치를 update 하는 optimizer.
- **BLAS**: Basic Linear Algebra Subprograms. 행렬 곱셈 같은 선형대수 연산을 제공하는 library 의 표준 interface.
- **deployment Docker image**: 운영 server 가 code 를 실행하는 Docker image.
- **Dev Containers**: VS Code 가 docker container 안에서 code 를 실행하고 편집하게 하는 extension.
- **hash randomization**: Python 이 process 를 띄울 때마다 `str` 의 hash 값을 바꾸는 동작.
- **MKL**: Intel Math Kernel Library. BLAS 를 구현한 library 가운데 하나.
