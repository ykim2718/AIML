# CLTS (Continual Learning for Time Series)
Version 34 | Created: 2026-08-12 | Updated: 2026-12-22 11:22 CST<br>
651 lines | Reading: ~80 min | Understanding: ~4 h (senior science and engineering undergraduate)

- [1. Taxonomy](#1-taxonomy)
- [2. Learning Method: How to Learn](#2-learning-method-how-to-learn)
  - [2.1 Static architecture](#21-static-architecture)
  - [2.2 Dynamic architecture](#22-dynamic-architecture)
- [3. Model Selection: Which Model to Serve](#3-model-selection-which-model-to-serve)
  - [3.1 Delayed evaluation](#31-delayed-evaluation)
  - [3.2 Online ensemble](#32-online-ensemble)
- [4. Challenges](#4-challenges)
- [5. Deep Learning Approaches](#5-deep-learning-approaches)
- [6. Tools and Libraries](#6-tools-and-libraries)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
- [Appendix B. Taxonomy with Python Libraries](#appendix-b-taxonomy-with-python-libraries)
- [Appendix C. Python Examples: Learning Schedule](#appendix-c-python-examples-learning-schedule)
- [Appendix D. Python Examples: Learning Method](#appendix-d-python-examples-learning-method)
- [Appendix E. Python Examples: Knowledge Retention](#appendix-e-python-examples-knowledge-retention)
- [Appendix F. Python Examples: Model Selection](#appendix-f-python-examples-model-selection)

CLTS는 CL for TS, 즉 Continual Learning for Time Series의 약어이다. 시계열 데이터에 새로운 샘플이 추가될 때 전체 모델을 처음부터 다시 학습시키지 않고, 새로운 데이터만 추가로 학습시켜 예측 성능을 지속적으로 개선하는 기법을 다룬다. 이 기법은 적용 방식과 요구 사항에 따라 Recursive Retraining, Online Learning, Incremental Learning 등으로 불린다.

## 1. Taxonomy

네 가지 축 — learning schedule (언제 학습하는가), learning method (어떻게 학습하는가), knowledge retention (무엇을 보존하는가), model selection (어느 모델을 쓰는가) — 으로 나눈 하나의 통합 체계로 정리하면 Fig 1과 같다. 각 항목의 오른쪽에는 그 분류로 불리는 대표 명칭이나 기법을 표기한다.

```
CLTS (Continual Learning for Time Series)
|
+-- Learning schedule (When to learn)
|   +-- Periodic (per day / week / month) ......... Recursive / Rolling Retraining
|   +-- Continuous (per sample or mini-batch) ..... Online / Streaming Learning, Data Stream Mining
|   +-- On drift alarm ............................ Concept Drift Detection / Adaptation
|
+-- Learning method (How to learn) ................ Architecture adaptation (static / dynamic)
|   +-- Static architecture ....................... architecture fixed, parameters only
|   |   +-- Full retraining on a window
|   |   |   +-- Rolling window .................... fixed-size window, keeps the latest trend
|   |   |   +-- Expanding window .................. retrain on the full history from the start
|   |   +-- Native sequential update .............. SGD, Adaptive Filtering (Kalman filter, RLS)
|   |   +-- Fine-tuning of a pre-trained model .... Transfer Learning, warm start
|   |   +-- Learned / self-adaptation ............. Meta-Learning, Test-Time Adaptation
|   +-- Dynamic architecture ...................... architecture updated with the data
|       +-- Incremental structure growth .......... Hoeffding tree, Adaptive Random Forest
|       +-- Capacity expansion .................... Progressive Neural Network, DEN
|       +-- Structure re-selection by search ...... AutoML / NAS in the retraining pipeline
|
+-- Knowledge retention (What to preserve) ........ Incremental / Continual / Lifelong Learning
|   +-- Replay-based .............................. keep and mix past samples
|   +-- Regularization-based ...................... EWC penalty on important weights
|   +-- Architecture-based ........................ see Learning method / Dynamic architecture
|
+-- Model selection (Which model to serve)
    +-- Delayed evaluation
    |   +-- Queue ................................. hold the model until t+1 .. t+H actuals arrive
    |   +-- Score ................................. error on the horizon (MSE, MAE)
    |   +-- Replace ............................... keep the best-scoring model
    +-- Online ensemble ........................... combine top-K models instead of keeping one
```

Fig 1. Unified taxonomy of continual learning for time series

## 2. Learning Method: How to Learn

Fig 1의 Learning method 축은 architecture adaptation, 즉 새 데이터를 받을 때 모델의 architecture를 고치는지 고정하는지를 기준으로 갈린다. Architecture를 고정하고 parameter만 갱신하는 쪽이 static architecture, 데이터가 쌓이는 동안 architecture 자체를 키우거나 다시 고르는 쪽이 dynamic architecture이다. Control engineering과 signal processing 쪽에서 System identification은 같은 구별을 parameter estimation과 structure identification이라는 이름으로 쓴다.

### 2.1 Static architecture

Architecture를 고정한 채 parameter만 갱신하는 네 가지 가운데, 시계열 예측에서 실제로 가장 널리 쓰이는 세 가지를 설명한다. 네 번째 가지인 Learned / self-adaptation (Meta-Learning, Test-Time Adaptation) 은 아직 연구 단계라 제외한다.

#### Full retraining on a window

Window를 잡는 방식에 따라 두 가지로 나뉜다.

- Rolling window: 고정된 크기 (예: 최근 30일) 의 window를 유지하면서, 새로운 데이터가 들어오면 가장 오래된 데이터를 밀어내고 최신 데이터로 모델을 재학습시킨다. 데이터의 최신 trend와 계절성 변화 (concept drift) 를 가장 잘 반영한다.
- Expanding window: 시작점을 고정하고, 새로운 데이터가 들어올 때마다 증가분을 포함한 전체 이력으로 모델을 처음부터 다시 학습시킨다. 장기 패턴 보존에 유리하고 구현이 가장 단순하지만, 데이터가 커질수록 재학습 비용이 증가한다.

#### Native sequential update

Kalman filter와 state space 모델이 대표적이며, 새로운 관측값이 들어올 때마다 수학적 상태 방정식을 통해 현재 상태의 확률 분포 (평균, 분산) 를 실시간으로 업데이트하는 전통적이고 강력한 시계열 기법이다. 계산량이 적고 실시간 예측 업데이트에 매우 효율적이라는 장점이 있다. Kalman filter 외에도 recursive least squares 같은 adaptive filter가 streaming 데이터 위에서 선형 모델을 갱신하는 고전적 방법으로 함께 쓰인다.

#### Fine-tuning of a pre-trained model

기존 데이터를 기반으로 사전 학습된 (pre-trained) deep learning·machine learning 모델의 가중치를 parameter 초기화 없이 새로운 데이터로만 소량 추가 학습 (warm start) 시키는 방식이다. 전체 재학습 대비 계산 비용이 낮고, 기존 모델이 학습한 표현을 재활용할 수 있다는 장점이 있다.

### 2.2 Dynamic architecture

Architecture까지 갱신하는 세 가지이며, architecture를 고치는 주체와 시점에서 갈린다.

#### Incremental structure growth

Hoeffding tree와 Adaptive Random Forest가 대표적이고 River가 둘의 구현을 제공하며, 새 샘플이 쌓여 분기 조건의 통계적 문턱을 넘는 순간 leaf를 분기로 바꾸어 tree를 키운다. 학습을 멈추지 않고 architecture가 자라므로 재학습 없이 새로운 패턴을 받아들이지만, 끝없이 자라는 것을 막는 깊이와 memory 상한을 함께 정해야 한다.

#### Capacity expansion

Progressive Neural Network와 Dynamically Expandable Network (DEN) 처럼 새 과제가 도착할 때 column이나 unit을 더해 용량을 늘리는 방식이다. 기존 가중치를 고정한 채 새로 더한 자리에만 학습하므로 catastrophic forgetting이 일어나지 않지만, 과제가 늘어날수록 모델 크기와 추론 비용이 함께 늘어난다.

#### Structure re-selection by search

주기적 재학습 pipeline 안에서 hyperparameter 탐색이나 neural architecture search (NAS) 로 architecture를 다시 고르는 방식이며, 구현은 AutoML 도구가 맡는다. Architecture가 운영 중에 바뀌지 않고 재학습 주기마다 한 번씩 바뀌므로, 세 가지 가운데 기존의 검증과 배포 절차를 그대로 쓸 수 있는 유일한 방식이다.

## 3. Model Selection: Which Model to Serve

학습된 여러 모델 가운데 배포에 사용할 모델을 정하는 축이며, Fig 1의 두 가지를 차례로 설명한다. 구현 예시는 [Appendix F](#appendix-f-python-examples-model-selection) 에 있다.

### 3.1 Delayed evaluation

실시간 stream 환경에서는 학습 직후에 정답이 아직 없으므로 delayed evaluation (지연 평가) 구조가 필요하다. 핵심 동작은 다음 세 단계이다.

- Queue: $t$ 시점에 학습한 모델 $M_t$ 는 즉시 평가할 수 없으므로, $t+1$ 부터 $t+H$ 까지 forecast horizon $H$ 개 (예: $H=5$) 의 실제값이 수집될 때까지 대기 queue에 둔다.
- Score: $t+H$ 시점에 validation 실제값이 모두 모이면 $M_t$ 의 예측값과 실제값 간의 오차 (MSE, MAE 등) 를 계산한다.
- Replace: $M_t$ 의 validation 점수가 기존 best model보다 우수하면 best model을 $M_t$ 로 갱신한다.

주의 — data leakage: $M_t$ 의 평가에는 학습 시점 $t$ 이후에 도착한 실제값만 사용해야 한다. 학습에 쓴 구간을 평가에 다시 쓰거나 validation 구간의 실제값이 학습 데이터에 섞이면 성능이 과대평가된다.

### 3.2 Online ensemble

Best model 하나를 유지하는 대신, 여러 모델의 예측을 실시간 성능에 따라 가중 결합하는 방식이다. River의 `model_selection`·`ensemble` module이 selection과 ensemble을 모두 지원한다.

## 4. Challenges

시계열의 continual learning은 concept drift, catastrophic forgetting, delayed feedback 세 가지 어려움을 함께 받는다.

- Concept drift: 입력 변수와 목표값 사이의 관계가 시간에 따라 변한다. 정적 과거 데이터로 학습한 offline 모델은 빠르게 낡은 모델이 된다.
- Catastrophic forgetting: 새 데이터에만 맞춰 갱신하면 과거에 학습한 패턴 (예: 재발하는 계절성) 을 잊어버린다. 많은 online continual learning 방법이 forgetting을 완화하기 위해 과거 샘플을 다시 학습에 섞는 replay를 사용한다.
- Delayed feedback: 예측 시점에는 실제 미래 값을 알 수 없고, forecast horizon이 지나야 정답을 얻는다. forecast horizon만큼의 지연 동안 concept drift가 진행되면 모델이 이미 낡은 개념에 적응하는 문제가 생긴다.

## 5. Deep Learning Approaches

Deep learning 기반 online 시계열 예측에서는 concept drift와 forgetting을 동시에 다루기 위한 전용 architecture가 제안되었다. FSNet은 빠른 적응을 위한 보조 구조를 붙인 online 예측 모델이고, OneNet은 복수 모델의 online ensemble로 drift에 대응한다. Drift가 닿기 전에 모델을 미리 보정하는 proactive adaptation [[1](#ref-1)] 과 되풀이되는 drift에 모델 pool로 대응하는 continuous evolution pool [[2](#ref-2)] 도 같은 계열이다. 시계열 회귀와 예측에 대한 continual learning 연구는 분류 대비 아직 초기 단계이며, 최근에야 첫 survey [[3](#ref-3)] 와 score 기반 online 방법 [[4](#ref-4)] 이 나왔다.

## 6. Tools and Libraries

Table 1. Python tools for continual time series learning

| Tool                 | Approach                          | Note                                                                                                                                                             |
| :------------------: | :-------------------------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| River                | Online Learning                   | Creme와 scikit-multiflow가 병합된 streaming 학습 library로, 샘플 단위 회귀·분류·이상 탐지와 progressive validation, drift detection, online ensemble을 지원한다. |
| scikit-learn         | Incremental Learning / Warm Start | `partial_fit` 을 제공하는 estimator는 mini-batch 단위 갱신을 지원하고, `warm_start=True` 는 이전 학습 결과에서 이어서 학습한다.                                  |
| statsmodels          | State Space Models                | Kalman filter 기반 state space 모델로 새 관측값에 대한 상태 갱신을 지원한다.                                                                                     |
| pySmooth             | Kalman Filter / Online ARIMA      | 이산·확장·unscented Kalman filter와 online ARIMA를 제공한다.                                                                                                     |
| LightGBM             | Continued Training                | `init_model` 에 기존 booster를 전달하면 새 데이터로 tree를 추가하며 이어서 학습한다.                                                                             |
| PyTorch / TensorFlow | Fine-Tuning                       | 사전 학습 모델의 가중치를 유지한 채 새 데이터로 소량 추가 학습하는 warm start 패턴을 지원한다.                                                                   |
| Avalanche            | Continual Learning                | PyTorch 기반으로 replay·EWC·parameter isolation 등 forgetting 완화 strategy를 제공한다.                                                                          |

Table 1 도구의 구현 예시는 Fig 1의 축별로 [Appendix C](#appendix-c-python-examples-learning-schedule), [Appendix D](#appendix-d-python-examples-learning-method), [Appendix E](#appendix-e-python-examples-knowledge-retention), [Appendix F](#appendix-f-python-examples-model-selection) 에 있다.

## References

<a id="ref-1"></a>
[1] [Proactive Model Adaptation Against Concept Drift for Online Time Series Forecasting](https://arxiv.org/pdf/2412.08435)<br>
<a id="ref-2"></a>
[2] [Continuous Evolution Pool: Taming Recurring Concept Drift in Online Time Series Forecasting](https://arxiv.org/html/2506.14790)<br>
<a id="ref-3"></a>
[3] [Continual Learning for Time Series Forecasting: A First Survey](https://univ-evry.hal.science/INSA-CVL/hal-04836655v1)<br>
<a id="ref-4"></a>
[4] [Online Continual Learning for Time Series: a Natural Score-driven Approach](https://arxiv.org/html/2601.12931)<br>
<a id="ref-5"></a>
[5] [Kalman Filter for Time Series Forecasting in Python](https://forecastegy.com/posts/kalman-filter-for-time-series-forecasting-in-python/)<br>
<a id="ref-6"></a>
[6] [pySmooth: Kalman filters and online ARIMA in Python](https://github.com/kenluck2001/pySmooth)

---

## Appendix A. Terminology

- **adaptive filter**: 새 관측값이 들어올 때마다 계수를 실시간으로 갱신하는 filter이다.
- **Adaptive Random Forest**: Hoeffding tree를 base learner로 쓰는 streaming ensemble로, drift가 감지된 tree를 새로 학습한 tree로 교체한다.
- **ADWIN**: Adaptive Windowing. 값의 stream에서 분포 변화를 감지하는 drift detection 알고리즘이다.
- **architecture adaptation**: 새 데이터를 받을 때 모델의 architecture를 고칠지 고정할지를 정하는 선택이다.
- **ARIMA**: Autoregressive Integrated Moving Average. 자기회귀와 이동평균을 결합한 고전적 시계열 예측 모델이다.
- **AutoML**: 전처리, 모델, hyperparameter의 선택을 탐색으로 자동화하는 기법이다.
- **Avalanche**: PyTorch 기반의 continual learning library로, replay·regularization·architecture 계열 기법의 구현을 제공한다.
- **booster**: gradient boosting 모델에서 학습된 tree들의 집합을 담는 객체이다.
- **concept drift**: 입력 변수와 목표값 사이의 통계적 관계가 시간에 따라 변하는 현상이다.
- **continual**: 끊겼다가 되풀이되며 이어지는 것을 뜻한다. 데이터가 묶음 단위로 끊어져 도착하고 모델이 그 묶음을 차례로 이어 학습하므로 이 분야의 표준 이름이 continual learning이다.
- **continuous**: 끊김 없이 이어지는 것을 뜻한다. Fig 1의 Learning schedule 축에서 샘플마다 쉬지 않고 갱신하는 가지의 이름으로 쓰며, 학습이 끊어져 이어지는 continual과 구별한다.
- **data leakage**: 학습 시점에 알 수 없어야 할 정보가 학습이나 평가에 섞여 성능이 과대평가되는 문제다.
- **data stream mining**: 끝없이 이어지는 데이터 stream에서 실시간으로 패턴을 추출하는 분야이다.
- **delayed evaluation**: 모델을 학습 시점에 평가하지 않고, forecast horizon만큼의 실제값이 도착한 뒤에 평가하는 방식이다.
- **DEN**: Dynamically Expandable Network. 새 과제가 도착할 때 필요한 만큼 unit을 더해 용량을 늘리는 continual learning 모델이다.
- **dynamic architecture**: 데이터가 쌓이는 동안 모델의 architecture 자체를 키우거나 다시 고르는 방식이다.
- **EWC**: Elastic Weight Consolidation. 이전 과제에 중요한 가중치의 변화에 벌점을 주어 forgetting을 줄이는 regularization 기법이다.
- **expanding window**: 시작점을 고정하고 끝점만 앞으로 늘려 학습 구간을 확장하는 방식이다.
- **experience**: Avalanche에서 continual learning stream을 구성하는 학습 단위로, 한 번에 도착하는 데이터 묶음이다.
- **forecast horizon**: 예측 시점부터 예측 대상 시점까지의 시간 간격이다.
- **FSNet**: Fast and Slow learning Network. 빠른 적응용 보조 구조를 가진 online 시계열 예측 deep learning 모델이다.
- **gradient boosting**: 이전 모델의 오차를 보정하는 tree를 순차적으로 추가하는 ensemble 학습 기법이다.
- **Hoeffding tree**: Hoeffding 부등식으로 분기 시점을 판정하여 stream 위에서 점진적으로 자라는 decision tree이다.
- **lifelong learning**: 하나의 모델이 이어지는 여러 과제를 계속 학습하는 패러다임으로, continual learning과 거의 같은 뜻으로 쓰인다.
- **LightGBM**: gradient boosting 기반의 open source machine learning framework이다.
- **local level model**: 관측값을 서서히 변하는 수준 성분과 관측 노이즈로 분해하는 가장 단순한 state space 모델이다.
- **MAE**: Mean Absolute Error. 예측 오차 절대값의 평균이다.
- **meta-learning**: 새로운 과제에 빠르게 적응하는 방법 자체를 학습하는 기법이다.
- **model selection**: 학습된 여러 모델 가운데 배포에 사용할 모델을 평가 점수로 고르는 절차이다.
- **MSE**: Mean Squared Error. 예측 오차 제곱의 평균이다.
- **NAS**: Neural Architecture Search. Neural network의 architecture를 탐색으로 자동 설계하는 기법이다.
- **OneNet**: 복수 예측 모델을 online ensemble로 결합하여 concept drift에 대응하는 시계열 예측 모델이다.
- **online ensemble**: 학습된 여러 모델의 예측을 실시간 성능에 따라 가중 결합하는 기법이다.
- **parameter estimation**: 모델의 architecture를 고정한 상태에서 관측값으로 parameter 값을 구하는 절차이다.
- **parameter isolation**: 과제별로 서로 다른 parameter 부분집합을 할당하여 과제 간 간섭을 막는 continual learning 기법이다.
- **Progressive Neural Network**: 새 과제마다 column을 더하고 기존 column의 가중치를 고정하여 forgetting을 막는 continual learning 모델이다.
- **progressive validation**: 각 샘플에 대해 먼저 예측하고 그 다음 학습하여, 별도의 평가 데이터 없이 online 모델을 평가하는 방식이다.
- **PyTorch**: Meta가 주도하는 open source deep learning framework이다.
- **recursive least squares (RLS)**: 새 관측값이 들어올 때마다 최소제곱 해를 점진적으로 갱신하는 adaptive filter 알고리즘이다.
- **regularization**: 모델의 복잡도나 parameter 변화에 벌점을 주어 과적합과 forgetting을 억제하는 기법이다.
- **replay**: 과거 샘플 일부를 저장해 두었다가 새 데이터와 함께 다시 학습에 사용하는 forgetting 완화 기법이다.
- **rolling window**: 고정 길이의 학습 구간을 시간 축을 따라 밀며 최신 데이터만 유지하는 방식이다.
- **SGD**: Stochastic Gradient Descent. 샘플 (또는 mini-batch) 단위의 gradient로 parameter를 갱신하는 최적화 알고리즘이다.
- **static architecture**: 모델의 architecture를 고정하고 parameter만 갱신하는 방식이다.
- **structure identification**: 관측값으로 모델의 architecture 자체 (항의 개수, 차수 등) 를 고르는 절차이다.
- **system identification**: 관측한 입력과 출력으로 동적 system의 모델을 만드는 control engineering과 signal processing의 분야이다.
- **TensorFlow**: Google이 주도하는 open source deep learning framework이다.
- **test-time adaptation**: 배포된 모델이 예측 시점의 입력 분포 변화에 맞춰 스스로를 조정하는 기법이다.
- **transfer learning**: 한 과제에서 학습한 지식을 다른 과제의 학습에 재사용하는 기법이다.

## Appendix B. Taxonomy with Python Libraries

Fig 1의 네 축을 각 분류별 대표 Python library와 연결하면 Fig 2와 같다. Fig 2에 등장하는 library의 실행 예시는 축별로 [Appendix C](#appendix-c-python-examples-learning-schedule), [Appendix D](#appendix-d-python-examples-learning-method), [Appendix E](#appendix-e-python-examples-knowledge-retention), [Appendix F](#appendix-f-python-examples-model-selection) 에 있다.

```
Learning schedule (When to learn)
|
+-- Periodic ....................... any library, a retraining loop per step / day / week
+-- On drift alarm ................. River (drift.ADWIN, drift.PageHinkley)

Learning method (How to learn)
|
+-- Static architecture
|   +-- Full retraining on a window
|   |   +-- scikit-learn ........... refit any estimator on each window
|   |   +-- statsmodels ............ refit ARIMA / state space models per window
|   |   +-- LightGBM ............... periodic retraining of boosting models
|   |
|   +-- Native sequential update (per sample or mini-batch)
|   |   +-- River .................. predict_one / learn_one streaming pipeline
|   |   +-- scikit-learn ........... partial_fit (SGDRegressor, MLPRegressor)
|   |   +-- statsmodels ............ Kalman filter state update via append
|   |   +-- pySmooth ............... online ARIMA, Kalman filter variants
|   |
|   +-- Fine-tuning of a pre-trained model (warm start)
|       +-- scikit-learn ........... warm_start=True (GradientBoostingRegressor)
|       +-- LightGBM ............... continued training via init_model
|       +-- PyTorch / TensorFlow ... load pre-trained weights and fine-tune
|
+-- Dynamic architecture
    +-- River ...................... tree.HoeffdingTreeRegressor, forest.ARFRegressor
    +-- Avalanche .................. parameter isolation strategies
    +-- scikit-learn ............... GridSearchCV re-run in each retraining cycle

Knowledge retention (What to preserve)
|
+-- Replay-based ................... Avalanche (replay plugin), custom replay buffer
+-- Regularization-based ........... Avalanche (EWC plugin)
+-- Architecture-based ............. see Learning method / Dynamic architecture

Model selection (Which model to serve)
|
+-- Delayed evaluation ............. collections.deque + NumPy, with any model library
+-- Online ensemble ................ River (ensemble, model_selection modules)
```

Fig 2. Classifications of Fig 1 extended with representative Python libraries

## Appendix C. Python Examples: Learning Schedule

Fig 1의 Learning schedule 축에 해당하는 예시이다. Appendix C–F의 모든 예시는 난수 데이터를 사용한 최소 실행 예시이며, 실제 적용 시 데이터 준비와 hyperparameter만 바꾸면 된다. Periodic 가지는 [Appendix D](#appendix-d-python-examples-learning-method) 의 rolling·expanding window 예시가 매 시점 재학습하는 loop 구조로, Continuous 가지는 같은 appendix의 partial_fit·River 예시가 샘플 단위 갱신으로 구현한다.

#### Drift-triggered retraining with River ADWIN

River의 ADWIN detector가 예측 오차 stream의 분포 변화를 감지하면, 그때만 최근 window로 모델을 재학습한다. 주기적 재학습과 달리 drift가 없으면 재학습 비용이 들지 않는다.

```python
import numpy as np
from river import drift
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)

# concept drift: the target relation flips halfway through the stream
X = rng.random((200, 3))
y = np.where(np.arange(200) < 100, 2 * X[:, 0], -2 * X[:, 0]) + 0.1 * rng.normal(size=200)

TRAIN = 30
model = LinearRegression().fit(X[:TRAIN], y[:TRAIN])
detector = drift.ADWIN()
retrained_at = []

for t in range(TRAIN, len(y)):
    error = abs(y[t] - model.predict(X[t:t + 1])[0])
    detector.update(error)
    if detector.drift_detected:
        # retrain on the recent window only when the alarm fires
        model = LinearRegression().fit(X[t - TRAIN:t + 1], y[t - TRAIN:t + 1])
        retrained_at.append(t)
```

## Appendix D. Python Examples: Learning Method

Fig 1의 Learning method 축 가운데 Static architecture 가지에 해당하는 예시이다. Fig 2의 분류 순서 (Full retraining on a window, Native sequential update, Fine-tuning of a pre-trained model) 를 따른다.

#### Rolling window retraining

새 시점마다 최근 `WINDOW` 개의 샘플로만 모델을 다시 학습시켜 concept drift에 대응한다. 재학습 주기를 매 시점 대신 매주·매월로 늘리면 계산 비용을 줄일 수 있다.

```python
import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
X, y = rng.random((120, 3)), rng.random(120)

WINDOW = 30
preds = []
for t in range(WINDOW, len(X)):
    # keep only the latest WINDOW samples and retrain
    model = LinearRegression().fit(X[t - WINDOW:t], y[t - WINDOW:t])
    preds.append(model.predict(X[t:t + 1])[0])
```

#### Expanding window retraining

새 데이터가 들어올 때마다 증가분을 포함한 전체 이력으로 모델을 처음부터 다시 학습시킨다. 구현이 가장 단순한 대신 재학습 비용이 데이터 크기에 비례해 늘어난다.

```python
import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
X, y = rng.random((120, 3)), rng.random(120)

START = 30
preds = []
for t in range(START, len(X)):
    # retrain from scratch on the full history seen so far
    model = LinearRegression().fit(X[:t], y[:t])
    preds.append(model.predict(X[t:t + 1])[0])
```

#### Incremental learning with scikit-learn partial_fit

`partial_fit` 을 제공하는 estimator (SGDRegressor, SGDClassifier, MLPRegressor 등) 는 새 샘플이 도착할 때마다 parameter 초기화 없이 모델을 갱신한다.

```python
import numpy as np
from sklearn.linear_model import SGDRegressor

rng = np.random.default_rng(0)
model = SGDRegressor(learning_rate="constant", eta0=0.01, random_state=0)

# initial fit on the first batch
X_init, y_init = rng.random((100, 3)), rng.random(100)
model.partial_fit(X_init, y_init)

# update the model one sample at a time as new data arrives
X_stream, y_stream = rng.random((50, 3)), rng.random(50)
for i in range(len(X_stream)):
    model.partial_fit(X_stream[i:i + 1], y_stream[i:i + 1])
```

#### Kalman filter update with statsmodels

statsmodels의 UnobservedComponents로 local level model을 적합한 뒤, `append` 로 새 관측값을 Kalman filter 상태에 반영한다. Parameter를 다시 추정하지 않으므로 갱신 비용이 매우 낮다 [[5](#ref-5)].

```python
import numpy as np
import statsmodels.api as sm

rng = np.random.default_rng(0)
y_old = rng.normal(0, 0.5, 100).cumsum()
y_new = y_old[-1] + rng.normal(0, 0.5, 10).cumsum()

model = sm.tsa.UnobservedComponents(y_old, level="local level")
res = model.fit(disp=False)

# update the Kalman filter state with new observations, keeping the fitted parameters
res = res.append(y_new)
forecast = res.forecast(5)
```

#### Online learning with River

River는 샘플을 dict 형태로 받아 `predict_one` 과 `learn_one` 으로 한 건씩 처리한다. 각 샘플에 대해 예측을 먼저 하고 같은 샘플로 학습하면, 별도의 평가 데이터 없이 online 성능을 측정하는 progressive validation이 된다.

```python
import numpy as np
from river import linear_model, metrics, preprocessing

rng = np.random.default_rng(0)
model = preprocessing.StandardScaler() | linear_model.LinearRegression()
metric = metrics.MAE()

for _ in range(200):
    x = {"x1": rng.random(), "x2": rng.random()}
    y = 2 * x["x1"] - x["x2"]

    # predict first, then learn from the same sample (progressive validation)
    y_pred = model.predict_one(x)
    metric.update(y, y_pred)
    model.learn_one(x, y)
```

#### Online ARIMA with pySmooth

pySmooth [[6](#ref-6)] 는 pip package가 아니므로 저장소를 clone 한 뒤 `ML` folder를 모듈 경로에 추가해 사용하고, NumPy 2.0에서 제거된 `np.mat` 을 사용하므로 NumPy 1.x 환경이 필요하다. RecursiveARIMA는 새 관측값이 올 때마다 `update` 로 내부 상태를 갱신한다.

```python
# clone first: git clone https://github.com/kenluck2001/pySmooth
import sys

import numpy as np

sys.path.insert(0, "pySmooth/ML")
from RecursiveARIMA import RecursiveARIMA

np.random.seed(0)
X = np.random.rand(30, 3)

model = RecursiveARIMA(p=2, d=0, q=2)
model.init(X)

# update the internal state with each new observation, then forecast
for _ in range(5):
    model.update(np.random.rand(1, 3))
forecast = model.predict()
```

#### Warm start with scikit-learn GradientBoostingRegressor

`warm_start=True` 는 이미 학습된 tree를 유지한 채, 늘어난 `n_estimators` 만큼의 tree만 추가로 학습한다.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

rng = np.random.default_rng(0)
X_old, y_old = rng.random((200, 3)), rng.random(200)
X_new, y_new = rng.random((30, 3)), rng.random(30)

model = GradientBoostingRegressor(n_estimators=100, warm_start=True, random_state=0)
model.fit(X_old, y_old)

# grow 20 more trees on the combined data; existing trees are kept
model.n_estimators += 20
model.fit(np.vstack([X_old, X_new]), np.concatenate([y_old, y_new]))
```

#### Continued training with LightGBM init_model

`lgb.train` 의 `init_model` 에 기존 booster를 전달하면, 기존 tree를 그대로 둔 채 새 데이터에 대한 tree를 이어서 학습한다.

```python
import lightgbm as lgb
import numpy as np

rng = np.random.default_rng(0)
X_old, y_old = rng.random((200, 3)), rng.random(200)
X_new, y_new = rng.random((30, 3)), rng.random(30)
params = {
  "objective": "regression",
  "verbosity": -1,
}

booster = lgb.train(params, lgb.Dataset(X_old, y_old), num_boost_round=100)

# continue training from the existing booster with new data only
booster = lgb.train(
    params,
    lgb.Dataset(X_new, y_new),
    num_boost_round=20,
    init_model=booster,
)
```

#### Fine-tuning with PyTorch

사전 학습된 neural network의 가중치를 초기화하지 않고, 새 데이터에 대해서만 더 작은 learning rate로 소량 추가 학습한다. TensorFlow에서도 같은 warm start 패턴을 사용한다.

```python
import numpy as np
import torch
from torch import nn

rng = np.random.default_rng(0)
torch.manual_seed(0)
X_old = torch.tensor(rng.random((200, 3)), dtype=torch.float32)
y_old = torch.tensor(rng.random((200, 1)), dtype=torch.float32)
X_new = torch.tensor(rng.random((30, 3)), dtype=torch.float32)
y_new = torch.tensor(rng.random((30, 1)), dtype=torch.float32)

model = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 1))
loss_fn = nn.MSELoss()

# pre-train on the old data
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for _ in range(200):
    opt.zero_grad()
    loss_fn(model(X_old), y_old).backward()
    opt.step()

# fine-tune on the new data only, with a smaller learning rate (warm start)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for _ in range(50):
    opt.zero_grad()
    loss_fn(model(X_new), y_new).backward()
    opt.step()
```

## Appendix E. Python Examples: Knowledge Retention

Fig 1의 Knowledge retention 축에 해당하는 예시이다.

#### Continual learning with Avalanche EWC

Avalanche는 데이터를 experience 단위의 stream으로 나누고, strategy가 experience를 차례로 학습한다. EWC strategy는 이전 experience에 중요했던 가중치의 변화에 벌점을 주어 forgetting을 줄인다. 아래는 class 2개씩 두 experience로 나눈 최소 분류 예시이다.

```python
import torch
from avalanche.benchmarks import nc_benchmark
from avalanche.models import SimpleMLP
from avalanche.training.supervised import EWC
from torch.utils.data import TensorDataset

torch.manual_seed(0)

# two experiences: classes 0-1 arrive first, classes 2-3 arrive later
X = torch.randn(400, 8)
y = torch.randint(0, 4, (400,))
train_ds = TensorDataset(X, y)
test_ds = TensorDataset(torch.randn(100, 8), torch.randint(0, 4, (100,)))
train_ds.targets = y.tolist()
test_ds.targets = test_ds.tensors[1].tolist()

benchmark = nc_benchmark(train_ds, test_ds, n_experiences=2, task_labels=False)

model = SimpleMLP(num_classes=4, input_size=8, hidden_size=32)
strategy = EWC(
    model=model,
    optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
    criterion=torch.nn.CrossEntropyLoss(),
    ewc_lambda=0.4,
    train_mb_size=32,
    train_epochs=1,
    eval_mb_size=32,
)

# train on each experience in order; EWC penalizes drifting from old weights
for experience in benchmark.train_stream:
    strategy.train(experience)
    strategy.eval(benchmark.test_stream)
```

## Appendix F. Python Examples: Model Selection

Fig 1의 Model selection 축에 해당하는 예시이다.

#### Delayed evaluation pipeline

3.1의 delayed evaluation 구조를 구현한 pipeline이다. 매 시점 expanding window로 재학습한 모델을 `collections.deque` 대기 queue에 넣고, forecast horizon (여기서는 5) 만큼의 실제값이 도착하면 MSE로 평가해 best model을 갱신한다. 평가에는 학습 시점 이후에 도착한 실제값만 사용하므로 data leakage가 없다. `fit_model` 의 LinearRegression 자리에 어떤 모델 library를 넣어도 같은 구조가 동작한다.

```python
from collections import deque

import numpy as np
from sklearn.linear_model import LinearRegression


class ExpandingWindowEvaluator:
    def __init__(self, val_horizon=5, min_train=10):
        self.val_horizon = val_horizon
        self.min_train = min_train
        self.history_x = []
        self.history_y = []
        self.pending_models = deque()  # models waiting for delayed evaluation
        self.best_model = None
        self.best_score = float("inf")  # lower is better (MSE)

    def fit_model(self, X_train, y_train):
        # plug in any model library here (scikit-learn, XGBoost, ...)
        return LinearRegression().fit(X_train, y_train)

    def process_new_data(self, new_x, new_y):
        self.history_x.append(new_x)
        self.history_y.append(new_y)
        current_step = len(self.history_y) - 1

        # 1. every queued model predicts the sample that just arrived
        for item in self.pending_models:
            pred = item["model"].predict(np.array([new_x]))[0]
            item["preds"].append(float(pred))

        # 2. score models whose val_horizon actuals are complete; keep the best
        while (self.pending_models
               and len(self.pending_models[0]["preds"]) == self.val_horizon):
            done = self.pending_models.popleft()
            t = done["train_step"]
            # only actuals that arrived after the training step, no data leakage
            actual = self.history_y[t + 1 : t + 1 + self.val_horizon]
            score = float(np.mean((np.array(actual) - np.array(done["preds"])) ** 2))
            if score < self.best_score:
                self.best_score = score
                self.best_model = done["model"]

        # 3. expanding window: retrain from scratch on the full history
        if len(self.history_y) < self.min_train:
            return
        model = self.fit_model(np.array(self.history_x), np.array(self.history_y))

        # 4. queue the new model for its own delayed evaluation
        self.pending_models.append(
            {"train_step": current_step, "model": model, "preds": []}
        )


rng = np.random.default_rng(0)
evaluator = ExpandingWindowEvaluator(val_horizon=5)
for _ in range(100):
    x = rng.random(3)
    y = 2 * x[0] - x[1] + 0.1 * rng.normal()
    evaluator.process_new_data(x, y)
```

#### Online ensemble with River EWARegressor

Fig 1의 Online ensemble 가지에 해당한다. Best 하나를 고르는 delayed evaluation과 달리, EWARegressor는 base 모델 전체를 유지하면서 각 모델의 손실에 따라 가중치를 실시간으로 조정해 예측을 결합한다.

```python
import numpy as np
from river import ensemble, linear_model, metrics, preprocessing

rng = np.random.default_rng(0)

# three base learners with different learning rates, combined by online weights
models = [
    preprocessing.StandardScaler() | linear_model.LinearRegression(intercept_lr=lr)
    for lr in (0.001, 0.01, 0.1)
]
model = ensemble.EWARegressor(models, learning_rate=0.5)
metric = metrics.MAE()

for _ in range(300):
    x = {"x1": rng.random(), "x2": rng.random()}
    y = 2 * x["x1"] - x["x2"]

    # predict first, then learn; the ensemble reweights models by their loss
    y_pred = model.predict_one(x)
    metric.update(y, y_pred)
    model.learn_one(x, y)
```
