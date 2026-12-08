# Model Validation Considerations
Version 85 | Created: 2026-12-06 | Updated: 2026-12-08 16:07 CST

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Notation](#3-notation)
- [4. Taxonomy and its Hierarchy](#4-taxonomy-and-its-hierarchy)
    - [4.1 Comparison](#41-comparison)
- [5. Evaluation Gap](#5-evaluation-gap)
    - [5.1 Data Leakage](#51-data-leakage)
    - [5.2 Sampling and Split Design](#52-sampling-and-split-design)
    - [5.3 Time-Series Checks](#53-time-series-checks)
- [6. Train-Validation Gap](#6-train-validation-gap)
    - [6.1 Overfitting and Underfitting](#61-overfitting-and-underfitting)
- [7. Adaptivity Gap](#7-adaptivity-gap)
    - [7.1 Model Selection Bias and Test Set Reuse](#71-model-selection-bias-and-test-set-reuse)
- [8. Statistical Significance](#8-statistical-significance)
    - [8.1 Model Stability](#81-model-stability)
- [9. Baseline Comparison](#9-baseline-comparison)
    - [9.1 Baseline Comparison](#91-baseline-comparison)
- [10. Generalization Gap](#10-generalization-gap)
    - [10.1 Performance Uncertainty](#101-performance-uncertainty)
- [11. Performance Reliability](#11-performance-reliability)
    - [11.1 Subgroup Performance](#111-subgroup-performance)
    - [11.2 Residual Analysis](#112-residual-analysis)
    - [11.3 Predictive Uncertainty and Calibration](#113-predictive-uncertainty-and-calibration)
- [12. Distribution Gap](#12-distribution-gap)
    - [12.1 Extrapolation Capability](#121-extrapolation-capability)
    - [12.2 Distribution Shift](#122-distribution-shift)
    - [12.3 Robustness](#123-robustness)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
- [Appendix B. Experimental Results in the Literature](#appendix-b-experimental-results-in-the-literature)
- [Appendix C. Q&A](#appendix-c-qa)
    - [C.1 Why separate the loss of one row from the average loss over all rows?](#c1-why-separate-the-loss-of-one-row-from-the-average-loss-over-all-rows)
    - [C.2 Why use the average loss instead of the total loss?](#c2-why-use-the-average-loss-instead-of-the-total-loss)
    - [C.3 Is MAPE an average loss?](#c3-is-mape-an-average-loss)
    - [C.4 Why is RMSE not an average loss?](#c4-why-is-rmse-not-an-average-loss)
    - [C.5 Which of the three validations does this document cover?](#c5-which-of-the-three-validations-does-this-document-cover)

## 1. Purpose

**Problem Statement**:<br>
Model development 뒤 deploy 전에 model 을 검증하는 항목과 절차가 체계적으로 정해져 있지 않다.

**Goal**:

1. Development 를 마친 model 을 deploy 전에 검증하는 validation guideline 을 제시한다.
2. Model validation 의 전체 검증 영역을 수학적 항등식으로 정의하여, 검증 항목을 추가·확장·개선할 수 있는 수학적 framework 를 구축한다.
3. Guideline 의 검증 항목마다 What, How, Interpretation 을 적어, 읽은 사람이 문서만 보고 같은 확인을 되풀이할 수 있게 한다.
    - 시계열 data 에만 해당하는 check (stationarity, look-ahead bias 의 세부 절차) 도 같은 형식으로 다룬다.

**Non-Goal**:

- Model family 별 algorithm 선택과 hyperparameter 값은 다루지 않는다.
- 평가 지표가 과제에 맞는지 (metric suitability) 는 다루지 않는다.
- 예측값이 물리 제약을 지키는지 (physical consistency) 는 다루지 않는다.
- Check 에서 문제가 드러난 뒤의 retraining 절차는 다루지 않는다.
- Validation report 는 다루지 않는다.

## 2. Summary

1. Deploy 전 validation guideline 은 evaluation gap, train-validation gap, adaptivity gap, statistical significance, baseline comparison, generalization gap, performance reliability, distribution gap 의 여덟 범주, 열네 항목으로 이루어진다.
2. Model validation 의 전체 검증 영역은 training 에서 deploy 까지의 loss 차이를 train-to-test gap 과 test-to-deploy gap 으로 나눈 두 수학적 항등식으로 정의되며, 두 항등식은 어떤 값에서도 성립하므로 항을 더하거나 고쳐 검증 항목을 추가·확장·개선할 수 있다.
3. 열네 항목은 모두 What, How, Interpretation 의 세 칸으로 적어, 읽은 사람이 문서만 보고 같은 확인을 되풀이할 수 있다.
    - 시계열 data 의 look-ahead bias 와 stationarity 도 같은 형식으로 확인한다.

## 3. Notation

> **Definition: Loss**<br>
> Loss 는 행 하나에서 model 이 feature $X$ 로 구한 예측값이 target $Y$ 와 얼마나 다른지를 0 이상의 값 하나로 잰 것이며, 예측값이 $Y$ 에 가까울수록 작다. 회귀에서는 예측값과 $Y$ 의 차이를 제곱한 squared error 를, 분류에서는 $Y$ 의 class 에 model 이 준 예측 확률에 log 를 취해 부호를 바꾼 log loss 를 흔히 쓴다.

> **Definition: Average loss**<br>
> 평균 loss (average loss) $L_A$ 는 행마다 하나씩 잰 loss 를 data $A$ 의 모든 행에 걸쳐 평균한 값 하나이다. $A$ 의 열은 feature $X$ 와 target $Y$ 이며, 행마다 $X$ 로 구한 예측값을 $Y$ 와 견주어 loss 를 잰다. $A$ 가 분포이면 그 분포에서 뽑은 행의 loss 기댓값이다. 평균 loss 는 값 하나이므로, 행마다 다른 loss 는 드러나지 않는다.

행 하나의 loss 와 data 하나의 평균 loss 를 나누어 쓰는 까닭은 [Appendix C](#appendix-c-qa) 에 있다.

이 문서에서 쓰는 기호와 그 뜻은 아래 Table 1 이다.

Table 1. Notation

| Symbol                                         | Meaning                                                                                                                             |
| :--------------------------------------------: | :---------------------------------------------------------------------------------------------------------------------------------: |
| $A$                                            | 평균 loss 를 구하는 data 나 분포                                                                                                    |
| $X$                                            | feature                                                                                                                             |
| $Y$                                            | target                                                                                                                              |
| $L_A$                                          | $A$ 의 행마다 잰 loss 의 평균, $A$ 가 분포이면 loss 의 기댓값                                                                       |
| $S_{\mathrm{train}}$                           | training data                                                                                                                       |
| $S_{\mathrm{valid}}$                           | model 을 고르고 점수를 낸 validation data                                                                                           |
| $S_{\mathrm{test}}$                            | model, hyperparameter, threshold 의 선택이 끝난 뒤 성능 보고에만 쓰는 test data                                                     |
| $S'$                                           | deploy 뒤 data                                                                                                                      |
| $D$                                            | development 에 쓴 data 의 분포                                                                                                      |
| $D'$                                           | deploy 뒤 data 의 분포                                                                                                              |
| $L_{\mathrm{train}}$                           | $L_{S_{\mathrm{train}}}$, training data 의 평균 loss                                                                                |
| $L_{\mathrm{deploy}}$                          | $L_{S'}$, deploy 뒤 data 의 평균 loss                                                                                               |
| $L_{\mathrm{test}}$                            | $L_{S_{\mathrm{test}}}$, test data 의 평균 loss                                                                                     |
| $\Delta L$                                     | $L_{\mathrm{deploy}}$ 에서 $L_{\mathrm{train}}$ 을 뺀 값                                                                            |
| $G_k$                                          | train-to-test gap 을 나눈 k 번째 항                                                                                                 |
| $H_k$                                          | test-to-deploy gap 을 나눈 k 번째 항                                                                                                |
| $L_{S_{\mathrm{valid}}}^{(k)}(\mathrm{model})$ | evaluation gap 의 항목 1 부터 k 까지에 걸리지 않는 평가 절차로 잰 $S_{\mathrm{valid}}$ 의 평균 loss, $k = 0$ 은 실제로 쓴 평가 절차 |
| $L_{S_{\mathrm{valid}}}(\mathrm{baseline})$    | model 과 같은 $S_{\mathrm{valid}}$ 에서 잰 baseline model 의 평균 loss                                                              |
| $g$                                            | $S'$ 의 행을 subgroup, feature 값, 예측값, 측정 순서, 예측 확률 구간 가운데 하나로 나눈 행 묶음의 번호                              |
| $M$                                            | 행 묶음의 수                                                                                                                        |
| $L_{S',g}$                                     | $S'$ 에서 행 묶음 $g$ 에 든 행의 평균 loss                                                                                          |
| $w_g$                                          | $S'$ 의 행 가운데 행 묶음 $g$ 에 든 행의 비율                                                                                       |
| $r$                                            | split 과 random seed 를 바꾼 반복의 번호                                                                                            |
| $R$                                            | 반복의 수                                                                                                                           |
| $L_{S_{\mathrm{valid}},r}$                     | $r$ 번째 반복에서 잰 $S_{\mathrm{valid}}$ 의 평균 loss                                                                              |
| $n$                                            | training data 의 행 수                                                                                                              |
| $E_{\mathrm{train}}(n)$                        | 행 $n$ 개로 학습한 model 을 training data 에서 잰 오차                                                                              |
| $E_{\mathrm{val}}(n)$                          | 같은 model 을 training 에 쓰지 않은 validation data 에서 잰 오차                                                                    |
| $E_{\mathrm{gap}}(n)$                          | validation 오차에서 training 오차를 뺀 값                                                                                           |
| $J$                                            | 예측 확률 구간의 수                                                                                                                 |
| $B_{j}$                                        | 예측 확률이 j 번째 구간에 든 표본의 집합                                                                                            |
| $N$                                            | 전체 표본 수                                                                                                                        |
| $\mathrm{acc}(B_{j})$                          | $B_{j}$ 의 정확도                                                                                                                   |
| $\mathrm{conf}(B_{j})$                         | $B_{j}$ 의 평균 예측 확률                                                                                                           |
| $n_{\mathrm{cal}}$                             | calibration set 의 행 수                                                                                                            |
| $y_{i}$                                        | i 번째 행의 target 값                                                                                                               |
| $\hat{y}_{i}$                                  | i 번째 행의 예측값                                                                                                                  |
| $s_{i}$                                        | calibration set 의 i 번째 행의 nonconformity score                                                                                  |
| $\alpha$                                       | interval 이 실제 값을 놓쳐도 되는 비율                                                                                              |
| $\hat{q}$                                      | nonconformity score 의 분위수, 예측값에 빼고 더해 prediction interval 을 만듦                                                       |
| $\mathbf{x}$                                   | 새 행의 feature vector, 원소 수는 feature 수                                                                                        |
| $d_{\min}(\mathbf{x})$                         | $\mathbf{x}$ 에서 가장 가까운 training 행까지의 거리                                                                                |
| $\bar{d}_{\mathrm{train}}$                     | training 행 두 개씩의 거리를 모두 평균한 값                                                                                         |
| $\mathrm{DI}(\mathbf{x})$                      | $\mathbf{x}$ 의 dissimilarity index                                                                                                 |

## 4. Taxonomy and its Hierarchy

Validation 에서 고려할 항목은 evaluation gap, train-validation gap, adaptivity gap, statistical significance, baseline comparison, generalization gap, performance reliability, distribution gap 의 여덟 범주로 나뉜다. 이 문서는 training data 의 평균 loss 와 deploy 뒤 data 의 평균 loss 의 차이를 test data 의 평균 loss 에서 둘로 나누어, training data 와 test data 사이의 train-to-test gap 과 test data 와 deploy 뒤 data 사이의 test-to-deploy gap 을 따로 다룬다.

Gap 은 두 평균 loss 의 차이이다. Deploy 뒤 data 의 평균 loss $L_{\mathrm{deploy}}$ 에서 training data 의 평균 loss $L_{\mathrm{train}}$ 을 뺀 $\Delta L$ 은, test data 의 평균 loss $L_{\mathrm{test}}$ 를 사이에 두면 두 gap 의 합이다.

```math
\Delta L = L_{\mathrm{deploy}} - L_{\mathrm{train}} = (L_{\mathrm{test}} - L_{\mathrm{train}}) + (L_{\mathrm{deploy}} - L_{\mathrm{test}}) \hspace{19em} (1)
```

식 (1) 에서 $L_{\mathrm{deploy}}$ 는 $L_{S'}$, $L_{\mathrm{train}}$ 은 $L_{S_{\mathrm{train}}}$, $L_{\mathrm{test}}$ 는 $L_{S_{\mathrm{test}}}$ 이다. $S_{\mathrm{test}}$ 는 model, hyperparameter, threshold 의 선택이 모두 끝난 뒤 성능을 보고하는 데만 쓰는 test data 이다. 첫 괄호의 train-to-test gap 은 deploy 전에 development data 만으로 잴 수 있고, 둘째 괄호의 test-to-deploy gap 은 deploy 전에 보고한 test 점수가 deploy 뒤 loss 와 얼마나 다른지를 준다.

분포, data, 평균 loss 의 관계는 아래 [Fig 1](#fig-1) 이다.

<img src="model-validation-considerations-ko_fig/fig1-data-loss-relation.svg" width="700" style="max-width: 100%;" alt="Fig 1">

<a id="fig-1"></a>
Fig 1. Relationship between distributions, data sets and average losses

$D$ 에서 뽑은 $S_{\mathrm{train}}$, $S_{\mathrm{valid}}$, $S_{\mathrm{test}}$ 와 $D'$ 에서 뽑은 $S'$ 마다 평균 loss 하나를 구하며, $L_{\mathrm{train}}$ 과 $L_{\mathrm{test}}$ 의 차이가 train-to-test gap, $L_{\mathrm{test}}$ 와 $L_{\mathrm{deploy}}$ 의 차이가 test-to-deploy gap 이다.

범주와 범주마다의 항목은 아래 [Fig 2](#fig-2) 이다.

<img src="model-validation-considerations-ko_fig/fig2-categories.svg" width="700" style="max-width: 100%;" alt="Fig 2">

<a id="fig-2"></a>
Fig 2. Train-to-Test and Test-to-Deploy Gap Taxonomy

Train-to-test gap 은 다섯 항 $G_k$ 의 합이다.

```math
L_{\mathrm{test}} - L_{\mathrm{train}} = \sum_{k=1}^{5} G_k \hspace{19em} (2)
```

다섯 $G_k$ 는 아래 식 (3) 의 오른쪽 다섯 항이다.

```math
\mathrm{TTG} = \mathrm{EG} + \mathrm{TVG} + \mathrm{AG} + \mathrm{SS} + \mathrm{BC} \hspace{19em} (3)
```

식 (3) 의 각 항의 식과 의미는 아래이다.

- **TTG (Train-to-Test Gap)**: $L_{S_{\mathrm{test}}} - L_{S_{\mathrm{train}}}$. Test data 에서 잰 loss 에서 training data 에서 잰 loss 를 뺀 값.
- **EG (Evaluation Gap)**: $\sum_{k=1}^{3} (L_{S_{\mathrm{valid}}}^{(k)}(\mathrm{model}) - L_{S_{\mathrm{valid}}}^{(k-1)}(\mathrm{model}))$. 항목 k 하나가 만든 평균 loss 의 차이를 evaluation gap 의 세 항목에 걸쳐 더한 값.
- **TVG (Train-Validation Gap)**: $L_{S_{\mathrm{valid}}}^{(0)}(\mathrm{model}) - L_{S_{\mathrm{train}}}$. 학습에 쓴 행과 쓰지 않은 행 사이에서 구한 평균 loss 의 차이.
- **AG (Adaptivity Gap)**: $L_{S_{\mathrm{test}}} - L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model})$. Validation data 와 test data 사이에서 구한 평균 loss 의 차이로, model 을 validation data 에 맞추어 고른 탓에 validation loss 가 선택에 쓰지 않은 test data 의 loss 보다 작게 나온 정도.
- **SS (Statistical Significance)**: $\sum_{r=1}^{R} \frac{1}{R} (L_{S_{\mathrm{valid}},r} - L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model}))$. 합은 0 이지만 반복마다의 차이는 0 이 아닐 수 있는, split 과 random seed 에 따른 validation loss 의 퍼짐. 평균 loss 의 차이가 이 퍼짐보다 큰지를 확인.
- **BC (Baseline Comparison)**: $\frac{1}{2} (L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model}) - L_{S_{\mathrm{valid}}}(\mathrm{baseline})) + \frac{1}{2} (L_{S_{\mathrm{valid}}}(\mathrm{baseline}) - L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model}))$. 합은 0 이지만 두 부분은 각각 같은 split 에서 model 과 baseline model 의 두 평균 loss 차이의 절반인, model 이 baseline model 보다 나은 정도.

위 식의 기호는 Table 1 이다. Statistical significance 에서 $L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model})$ 는 $R$ 개의 $L_{S_{\mathrm{valid}},r}$ 를 평균한 값이다. Evaluation gap 의 항목은 $L_{S_{\mathrm{valid}}}^{(0)}(\mathrm{model})$ 이 $L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model})$ 과 다른지를 확인한다. 실제로 쓴 평가 절차가 점수를 틀리게 잰 크기는 evaluation gap 이고, adaptivity gap 은 validation data 에 맞춘 선택에서 생긴 차이만 가리킨다. BC 의 $L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model}) - L_{S_{\mathrm{valid}}}(\mathrm{baseline})$ 는 Baseline Comparison 이, SS 의 반복마다의 퍼짐은 Model Stability 가 확인한다.

Test-to-deploy gap 은 세 항 $H_k$ 의 합이다.

```math
L_{\mathrm{deploy}} - L_{\mathrm{test}} = \sum_{k=1}^{3} H_k \hspace{19em} (4)
```

세 $H_k$ 는 아래 식 (5) 의 오른쪽 세 항이다.

```math
\mathrm{TDG} = \mathrm{GG} + \mathrm{PR} + \mathrm{DG} \hspace{19em} (5)
```

식 (5) 의 각 항의 식과 의미는 아래이다.

- **TDG (Test-to-Deploy Gap)**: $L_{S'} - L_{S_{\mathrm{test}}}$. Deploy 뒤 data 의 loss 에서 test data 에서 잰 loss 를 뺀 값.
- **GG (Generalization Gap)**: $(L_D - L_{S_{\mathrm{test}}}) + (L_{S'} - L_{D'})$. 유한 표본과 그 분포 사이에서 구한 평균 loss 의 차이를 test data 와 deploy 뒤 data 에서 각각 구해 더한 값으로, 두 유한 표본에서 잰 loss 가 각자를 뽑은 분포의 population loss 에서 벗어난 정도의 합.
- **PR (Performance Reliability)**: $\sum_{g=1}^{M} w_g (L_{S',g} - L_{S'})$. 합은 0 이지만 행 묶음마다의 차이는 0 이 아닐 수 있는, 평균 loss 하나에 드러나지 않는 loss.
- **DG (Distribution Gap)**: $L_{D'} - L_D$. Development data 의 분포와 deploy 뒤 data 의 분포 사이에서 구한 평균 loss 의 차이.

$S_{\mathrm{test}}$ 의 행이 $D$ 에서 뽑혔고 선택에 쓰이지 않았으면 $L_{S_{\mathrm{test}}}$ 의 기댓값은 $L_D$ 이므로, GG 의 첫 괄호는 기댓값이 0 이고 test data 가 유한해서 생기는 퍼짐만 남는다. Test 점수를 보고 feature, model, threshold 를 바꾸면 $S_{\mathrm{test}}$ 도 선택에 쓰인 data 가 되어, GG 의 첫 괄호에 test loss 가 population loss 보다 작게 나온 정도가 더해진다. 그러므로 test data 를 선택에 쓰지 않았는지는 adaptivity gap 의 항목에서 함께 확인한다. Generalization gap 은 표본이 유한해서 생기므로, 유한 표본의 점수가 population loss 에서 벗어나는 크기를 신뢰구간으로 재는 Performance Uncertainty 가 맡는다. Performance reliability 는 평균 loss 하나에 드러나지 않는, subgroup, feature 값, 예측 확률마다 달라지는 loss 를 확인한다. 전체 표본에서 $L_{D'}$ 를 정확하게 추정해도 subgroup 하나의 loss 는 클 수 있으며, GG 와 DG 어디에도 이 경우는 드러나지 않고, 합이 0 인 performance reliability 의 행 묶음마다의 차이에서 드러난다.

식 (3) 의 AG 와 식 (5) 의 GG, DG 의 이름은 Recht 등이 ImageNet 의 새 test set 에서 정확도가 떨어진 원인을 나눌 때 쓴 분해에서 왔다 [[1](#ref-1)]. Recht 등의 정의로 adaptivity gap 은 model 을 test set 에 맞추어 고른 탓에 test 오차가 population loss 보다 작게 나온 정도, distribution gap 은 두 분포에서 population loss 의 차이, generalization gap 은 유한 표본 $S'$ 의 loss 가 population loss 에서 벗어난 정도이다 [[1](#ref-1)]. 이 문서는 test data 를 선택에 쓰지 않는다는 전제를 두므로, Recht 등의 adaptivity gap $L_D - L_{S_{\mathrm{test}}}$ 는 기댓값이 0 인 유한 표본의 퍼짐이 되어 GG 의 첫 괄호에 들고, adaptivity gap 이라는 이름은 validation data 에 맞춘 선택에서 생긴 $L_{S_{\mathrm{test}}} - L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model})$ 에 쓴다. 이 generalization gap 은 흔히 같은 이름으로 부르는 training 오차와 validation 오차의 차이와 다른 양이며, 이 문서는 그 차이를 train-validation gap 이라 부른다.

아래 여덟 가지는 이 문서의 자체 제안이며, 문헌 근거는 없다.

- $L_{\mathrm{deploy}} - L_{\mathrm{train}}$ 을 $L_{\mathrm{test}}$ 에서 둘로 나누고, 두 부분에 train-to-test gap 과 test-to-deploy gap 이라는 이름을 붙였다.
- TVG 항에 train-validation gap, EG 항에 evaluation gap 이라는 이름을 붙였다.
- 평가 절차가 점수를 틀리게 잰 크기를 evaluation gap 으로 adaptivity gap 에서 떼어 식 (3) 에 더했다.
- Adaptivity gap 을 Recht 등의 $L_D - L_{S_{\mathrm{test}}}$ 대신 validation data 에 맞춘 선택에서 생긴 $L_{S_{\mathrm{test}}} - L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model})$ 로 정의했다.
- Generalization gap 을 test data 와 deploy 뒤 data 의 두 유한 표본에서 생긴 차이의 합으로 정의했다.
- Statistical significance 와 baseline comparison 을 합이 0 인 항으로 식 (3) 에 더했다.
- Performance reliability 를 합이 0 인 항으로 식 (5) 에 더했다.
- 열네 항목을 여덟 범주에 나누어 맡겼다.

식 (3) 의 EG, TVG, AG 세 항과 식 (5) 의 GG, DG 두 항은 이웃한 두 양의 차이여서, 오른쪽을 더하면 가운데 양이 모두 지워지고 왼쪽만 남는다. 그러므로 식 (1) 에서 식 (5) 까지의 등식은 어떤 값에서도 성립하고, train-to-test gap 과 test-to-deploy gap 은 모두 그 항 가운데 하나에 들며, 한 차이가 두 항에 함께 들지 않는다. 이 성질은 차이를 빠짐없이 나눈다는 것을 보장할 뿐, 사이에 둔 $L_{S_{\mathrm{valid}}}^{(0)}(\mathrm{model})$ 부터 $L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model})$ 까지, $L_D$, $L_{D'}$ 이 유일하게 의미 있는 나눔이라는 것을 보장하지 않는다. Train-to-test gap 이 크면 development 단계의 어느 항이 큰지를 식 (3) 으로, test-to-deploy gap 이 크면 보고한 test 점수를 deploy 뒤에 믿을 수 없는 까닭을 식 (5) 로 확인한다.

Evaluation gap 의 항목이 어긋나면 $L_{S_{\mathrm{valid}}}^{(0)}(\mathrm{model})$ 가 $L_D$ 의 추정값이 아니므로, 나머지 일곱 범주의 항목은 evaluation gap 의 항목을 통과한 split 과 점수 위에서 확인한다. Fig 2 와 아래 꼭지는 범주를 train-to-test gap 과 test-to-deploy gap 으로 나누고, 그 안에서 범주와 항목을 modeling framework 의 흐름 순서, 곧 항목마다 What 에 적은 확인 단계의 차례로 놓는다. Evaluation gap 은 preprocessing, feature engineering, data split 단계, train-validation gap 은 training 단계, adaptivity gap, statistical significance 는 model selection 단계, baseline comparison, generalization gap, performance reliability, distribution gap 은 evaluation 단계에서 확인한다. 항목마다 What 에는 확인 대상과 그 전제와 확인하는 단계를, How 에는 설정값과 절차를, Interpretation 에는 판정과 결과를 믿을 수 없게 되는 조건을 적는다.

### 4.1 Comparison

열네 항목을 막는 실패와 확인 방법으로 견주면 아래 Table 2 이다.

Table 2. Failure mode and validation method of each consideration

| #   | Consideration                               | Failure Mode                                                  | Validation Method                               |
| :-: | :-----------------------------------------: | :-----------------------------------------------------------: | :---------------------------------------------: |
| 1   | 5.1 Data Leakage                            | 예측 시점에 쓸 수 없는 정보가 training 에 들어감              | fold 안에서만 fit 하는지, feature 의 조회 시점  |
| 2   | 5.2 Sampling and Split Design               | split 이 i.i.d. 가정과 맞지 않음                              | split 과 i.i.d. 가정 대조                       |
| 3   | 5.3 Time-Series Checks                      | 예측 시점 뒤의 값을 씀, series 가 stationary 하지 않음        | feature 계산 시점 확인, ADF test 와 KPSS test   |
| 4   | 6.1 Overfitting and Underfitting            | 두 오차가 어긋나거나 둘 다 큼                                 | validation curve, learning curve                |
| 5   | 7.1 Model Selection Bias and Test Set Reuse | 성능을 보고하는 data 가 model 선택에 쓰임                     | nested CV, test set 사용 기록                   |
| 6   | 8.1 Model Stability                         | seed 하나의 점수를 성능으로 봄                                | seed 와 split 을 바꾼 반복                      |
| 7   | 9.1 Baseline Comparison                     | feature 를 쓰지 않는 규칙보다 나은지 모름                     | 같은 split 에서 baseline model 점수와 견줌      |
| 8   | 10.1 Performance Uncertainty                | 점수가 유한 표본의 우연에 따라 달라짐                         | 신뢰구간, 통계 검정                             |
| 9   | 11.1 Subgroup Performance                   | 평균 점수가 subgroup 의 실패를 가림                           | subgroup 별 지표                                |
| 10  | 11.2 Residual Analysis                      | 지표 하나가 model 가정의 어긋남을 가림                        | feature, 예측값, 측정 순서에 대한 residual 그림 |
| 11  | 11.3 Predictive Uncertainty and Calibration | 예측 확률이 실제 빈도와 다르거나 예측 하나의 오차 범위를 모름 | reliability diagram, ECE, coverage              |
| 12  | 12.1 Extrapolation Capability               | training 범위 밖 행의 오차를 모름                             | feature-space block CV, AOA                     |
| 13  | 12.2 Distribution Shift                     | deploy 뒤 joint distribution 이 바뀜                          | shift 종류별 검정                               |
| 14  | 12.3 Robustness                             | noise 와 결측이 든 data 에서 성능 저하                        | corruption 정도별 평가                          |

## 5. Evaluation Gap

이 꼭지의 세 항목은 식 (3) 의 evaluation gap $\sum_{k=1}^{3} (L_{S_{\mathrm{valid}}}^{(k)}(\mathrm{model}) - L_{S_{\mathrm{valid}}}^{(k-1)}(\mathrm{model}))$ 를 확인한다. 꼭지 5.1, 5.2, 5.3 의 항목이 차례로 k = 1, 2, 3 이다.

### 5.1 Data Leakage

#### What

예측 시점에 쓸 수 없는 정보가 학습에 들어갔는지 확인한다. Kaufman 등은 leakage 를 예측 시점에 정당하게 쓸 수 없는 target 정보가 학습에 들어가는 것으로 정의했다 [[2](#ref-2)]. Kapoor 와 Narayanan 은 범위를 넓혀 leakage 를 세 갈래로 나누었다 [[3](#ref-3)].

1. Training set 과 test set 이 깨끗하게 나뉘지 않음: test set 없음, training 과 test 를 합친 data 로 한 preprocessing 과 feature selection, 양쪽에 든 중복 행.
2. Model 이 정당하지 않은 feature 를 씀: target 에서 만든 feature, 예측 시점에 아직 없는 값.
3. Test set 이 관심 대상 분포에서 뽑히지 않음: 시간 순서를 어긴 split, training 과 test 사이의 비독립, test set 의 sampling bias.

셋째 갈래는 split 이 data 의 group 과 시간 구조를 따르지 않을 때 생기며, 꼭지 5.2 의 split 으로 막는다. 이 확인은 예측 시점에 model 이 받는 feature 를 training 에 쓴 feature 와 같은 시점, 같은 경로로 얻는다는 전제에서 하며, preprocessing 과 feature engineering 단계에서 한다.

#### How

Scaler, imputer, PCA, feature selection 을 모두 `Pipeline` 의 단계로 두고, 그 `Pipeline` 을 `cross_val_score` 나 `GridSearchCV` 에 넣는다 [[4](#ref-4)]. Oversampling 은 fold 마다 training fold 에만 적용한다. Leakage 를 찾는 절차는 셋이다.

1. Feature importance 를 계산해, importance 순위가 높은 feature 부터 차례로 예측 시점에 얻을 수 있는 값인지 확인한다.
2. Training set 과 test set 사이의 중복 행과, 같은 개체 (환자, wafer, 장비) 에서 나온 행이 양쪽에 함께 있는지 확인한다.
3. Feature 마다 값이 조회 가능해지는 시점과 model 이 호출되는 시점을 견준다.

#### Interpretation

세 절차 가운데 하나라도 걸리면 그 split 의 점수는 오차를 실제보다 낮게 추정한 값이다. Feature selection 과 oversampling 을 cross-validation 밖에서 해도 오차를 실제보다 낮게 추정하며 [[5](#ref-5)] [[6](#ref-6)], leakage 를 고치면 발표된 결론이 뒤집힌 사례가 있다 [[3](#ref-3)] ([Appendix B](#appendix-b-experimental-results-in-the-literature)). 전체 data 로 fit 한 변환, target 에서 만든 feature, training 과 test 에 함께 든 중복 행, 예측 시점에 아직 없는 값이 있으면 점수를 믿을 수 없다.

### 5.2 Sampling and Split Design

#### What

Split 이 i.i.d. 가정에 맞는지 확인한다. Random split 은 행이 독립이고 같은 분포에서 나왔다는 i.i.d. 가정을 두며, 행이 group 이나 시간으로 묶이면 이 가정이 깨진다 [[4](#ref-4)]. 이 확인은 data split 단계에서 한다.

#### How

Data 구조에 따라 아래 Table 3 의 split 을 쓴다.

Table 3. Split method for each data structure

| Data structure                         | Split                                | Reason                                    |
| :------------------------------------: | :----------------------------------: | :---------------------------------------: |
| 행이 독립이고 같은 분포에서 나옴       | `KFold`                              | 행을 무작위로 fold 에 나눔                |
| 드문 class 가 있는 분류                | `StratifiedKFold`                    | fold 마다 전체 data 의 class 비율을 유지  |
| 같은 group 의 행이 여럿                | `GroupKFold`                         | 한 group 의 행을 한 fold 에만 둠          |
| group 과 드문 class 가 함께            | `StratifiedGroupKFold`               | group 을 유지하면서 class 비율을 맞춤     |
| group 이 몇 개뿐임                     | `LeaveOneGroupOut`                   | group 하나를 통째로 hold out              |
| 시간 순서가 있음                       | `TimeSeriesSplit`                    | 과거로 학습하고 미래를 예측               |
| 공간, 계층 구조가 있음                 | block cross-validation               | block 을 통째로 hold out                  |
| deploy 뒤 행이 training 범위 밖에 있음 | feature-space block cross-validation | feature space 의 block 을 통째로 hold out |

`KFold`, `StratifiedKFold`, `GroupKFold`, `StratifiedGroupKFold`, `LeaveOneGroupOut`, `TimeSeriesSplit` 은 scikit-learn 이 주는 split 이다 [[4](#ref-4)]. 한 data 에 구조가 여럿이면 Table 3 의 행을 함께 따른다.

#### Interpretation

Roberts 등은 시간, 공간, 계층, 계통 구조가 있는 data 에서 random cross-validation 이 예측 오차를 낮게 추정하며, residual 에 상관이 보이지 않아도 의존 구조가 있으면 block cross-validation 을 쓰라고 권했다 [[7](#ref-7)]. 같은 논문은 block 으로 나누면 evaluation fold 에 training 범위 밖 행이 늘어, deploy 뒤 data 가 training 범위 안에 있을 때는 오차를 실제보다 높게 추정할 수 있다고 보았다 [[7](#ref-7)]. 그러므로 split 은 deploy 뒤 data 가 training data 와 어떤 관계인지에 맞추어 고른다.

시간 순서가 있는 data 에도 K-fold 를 쓸 수 있는 경우가 하나 있다. Bergmeir 등은 순수한 autoregressive model 의 error 가 서로 상관이 없으면 K-fold cross-validation 이 유효하다고 보였다 [[8](#ref-8)]. Error 의 상관 여부는 residual 의 autocorrelation 으로 확인한다.

드문 class 가 어느 fold 에 하나도 없거나, 한 group 의 행이 training fold 와 evaluation fold 에 나뉘거나, 미래 행으로 학습하고 과거 행을 예측하면 점수를 믿을 수 없다.

### 5.3 Time-Series Checks

#### What

시계열 data 에서 look-ahead bias 가 없는지와 series 가 stationary 한지 확인한다. Look-ahead bias 는 예측 시점 뒤의 값이 training 이나 feature 계산에 들어가 생기는 bias 이며, 꼭지 5.1 의 data leakage 가운데 시간에 관한 것이다. scikit-learn 은 시간 순서가 있는 data 에 다른 cross-validation 을 쓰면 미래 data 로 학습하고 과거 data 로 평가하게 된다고 보고 `TimeSeriesSplit` 을 준다 [[9](#ref-9)]. 이 확인은 행마다 시점이 있고 예측 시점에 쓸 수 있는 data 의 범위를 시점으로 정할 수 있다는 전제에서 하며, feature engineering 과 data split 단계에서 한다.

#### How

`TimeSeriesSplit` 의 `gap` 은 training set 끝과 test set 사이에서 뺄 행의 수이며 [[9](#ref-9)], label 이 확정되기까지 걸리는 행 수와 feature 계산 window 의 길이 가운데 큰 값으로 둔다. Stationarity 검정은 statsmodels 의 `adfuller` 와 `kpss` 로 하고 [[10](#ref-10)], 유의수준은 과제에서 정한다. Look-ahead bias 를 찾는 절차는 셋이다.

1. Feature 마다 시점 t 의 값을 시점 t 까지의 data 로만 계산하는지 확인한다. 가운데 정렬 rolling window 와 뒤의 값으로 채우는 결측 보간은 시점 t 뒤의 값을 쓴다.
2. Scaler, imputer 같은 변환을 fold 마다 training fold 의 과거 행으로만 fit 한다.
3. `TimeSeriesSplit` 으로 과거 행으로 학습하고 그 뒤 행으로 평가하며, `gap` 으로 label 확정 기간만큼의 행을 뺀다. `TimeSeriesSplit` 의 training set 은 앞 fold 의 training set 을 모두 포함한다 [[9](#ref-9)].

#### Interpretation

Augmented Dickey-Fuller (ADF) test 의 귀무가설은 series 에 unit root 가 있다는 것이고, Kwiatkowski-Phillips-Schmidt-Shin (KPSS) test 의 귀무가설은 series 가 level 또는 trend 주위에서 stationary 하다는 것이다 [[10](#ref-10)] [[11](#ref-11)]. 두 귀무가설이 반대이므로, ADF test 가 unit root 를 기각하고 KPSS test 가 stationarity 를 기각하지 않을 때 stationary 로 판정하고, 두 p 값을 함께 보고한다. Series 가 stationary 하지 않으면 과거 fold 의 점수가 deploy 뒤 기간의 점수와 다를 수 있으므로, `TimeSeriesSplit` 의 fold 점수를 시간 순서로 나열해 추세가 있는지 함께 본다. 가운데 정렬 rolling window, 전체 series 로 fit 한 scaler 나 결측 보간, 나중에 수정된 값을 예측 시점의 값으로 쓴 경우, trend 나 level 변화가 있는 series 에서는 점수를 믿을 수 없다.

## 6. Train-Validation Gap

이 꼭지의 항목은 식 (3) 의 train-validation gap $L_{S_{\mathrm{valid}}}^{(0)}(\mathrm{model}) - L_{S_{\mathrm{train}}}$ 를 확인한다.

### 6.1 Overfitting and Underfitting

#### What

Training 오차와 validation 오차를 함께 보아 overfitting 과 underfitting 을 확인한다. Training data 의 행 수가 $n$ 일 때 validation 오차에서 training 오차를 뺀 값이 $E_{\mathrm{gap}}(n)$ 이며, $E_{\mathrm{gap}}(n)$ 은 식 (3) 의 train-validation gap 을 training data 의 행 수에 따라 잰 값이다.

```math
E_{\mathrm{gap}}(n) = E_{\mathrm{val}}(n) - E_{\mathrm{train}}(n) \hspace{19em} (6)
```

식 (6) 에서 $E_{\mathrm{train}}(n)$ 은 행 $n$ 개로 학습한 model 을 training data 에서 잰 오차이고, $E_{\mathrm{val}}(n)$ 은 같은 model 을 training 에 쓰지 않은 validation data 에서 잰 오차이다. 이 확인은 training 과 model selection 단계에서 한다.

#### How

Validation curve 는 hyperparameter 하나의 후보 값마다, learning curve 는 training data 의 크기를 여러 단계로 나누어 (scikit-learn `learning_curve` 의 `train_sizes`) 두 오차를 cross-validation 으로 잰다. 진단과 성능 추정에 쓰는 방법과 그 목적은 아래 Table 4 이다.

Table 4. Method and purpose for overfitting and underfitting

| Method              | Purpose                                                   |
| :-----------------: | :-------------------------------------------------------: |
| Learning curve      | training data 크기에 따른 일반화 성능 진단                |
| Validation curve    | hyperparameter 값에 따른 overfitting 과 underfitting 진단 |
| Nested CV           | model selection bias 를 뺀 성능 추정                      |
| Independent holdout | 최종 model 의 일반화 성능 추정                            |

Validation curve 는 hyperparameter 하나의 값에 따라 두 점수를 그리며, 어느 값에서 underfitting 이나 overfitting 이 되는지 보인다. Learning curve 는 training data 의 크기에 따라 두 오차를 그린다. Learning curve 의 두 꼴은 아래 [Fig 3](#fig-3) 이다.

<img src="model-validation-considerations-ko_fig/fig3-learning-curves.svg" width="700" style="max-width: 100%;" alt="Fig 3">

<a id="fig-3"></a>
Fig 3. Learning curves of an overfitted and an underfitted model

- (a) Overfitting: training 오차가 작고, validation 오차와의 차이 $E_{\mathrm{gap}}(n)$ 이 크다.
- (b) Underfitting: 두 오차가 모두 크고, $E_{\mathrm{gap}}(n)$ 이 작다.

Fig 3 은 곡선의 꼴만 보인 schematic 이며, 축의 값은 없다. x 축이 training data 의 크기일 때 두 곡선의 꼴은 scikit-learn 의 learning curve 설명을 따른다 [[12](#ref-12)].

#### Interpretation

scikit-learn 의 기준으로, 두 점수가 모두 낮으면 underfitting 이고 training 점수가 높고 validation 점수가 낮으면 overfitting 이다 [[12](#ref-12)]. 오차로 적으면 두 오차가 모두 크면 underfitting, training 오차는 작고 validation 오차가 크면 overfitting 이다. $E_{\mathrm{gap}}(n)$ 이 커지는 원인은 overfitting 말고도 여럿이며, 원인과 확인 방법은 아래 Table 5 이다.

Table 5. Cause of a large difference between validation and training error and its check

| Cause                               | Check                                                                             |
| :---------------------------------: | :-------------------------------------------------------------------------------: |
| Overfitting                         | validation curve 에서 hyperparameter 에 따라 $E_{\mathrm{gap}}(n)$ 이 커지는지 봄 |
| Training 과 validation 의 분포 차이 | 두 data feature 의 two-sample test                                                |
| Sampling bias                       | split 방법을 바꾸어 점수를 견줌                                                   |
| 부족한 training data                | learning curve 에서 $n$ 이 늘 때 $E_{\mathrm{gap}}(n)$ 이 줄어드는지 봄           |

$E_{\mathrm{gap}}(n)$ 이 크다는 것만으로 overfitting 이라 판정하지 않으며, $E_{\mathrm{train}}(n)$ 의 크기와 Table 5 의 다른 원인을 함께 본다. scikit-learn 의 예에서 두 점수가 data 를 늘려도 낮은 값으로 모이면 data 를 더 모아도 얻을 것이 적고, data 가 적을 때 training 점수가 validation 점수보다 훨씬 높으면 data 를 더하면 일반화가 좋아질 가능성이 크다 [[12](#ref-12)]. 두 곡선으로는 overfitting 과 underfitting 의 가능성을 진단하며, 보고할 성능 추정값은 model 선택에 쓰지 않은 data 로 재는 nested cross-validation 이나 독립 holdout set 에서 얻는다. Training 과 validation 의 feature 분포가 다르거나 split 이 i.i.d. 가정과 맞지 않으면 $E_{\mathrm{gap}}(n)$ 을 믿을 수 없다.

## 7. Adaptivity Gap

이 꼭지의 항목은 식 (3) 의 adaptivity gap $L_{S_{\mathrm{test}}} - L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model})$ 와, 그 값을 재는 test data 가 선택에 쓰이지 않았는지를 확인한다.

### 7.1 Model Selection Bias and Test Set Reuse

#### What

성능으로 보고하는 점수가 model 선택에 쓰지 않은 data 에서 나왔는지 확인한다. Hyperparameter, model, threshold 를 고르는 데 쓴 data 의 점수는 그 선택에 맞추어진 점수여서, 선택에 쓰지 않은 data 의 점수보다 높게 나온다. 이 확인은 성능을 보고하는 data 를 hyperparameter, model, threshold 의 선택에 쓰지 않는다는 전제에서 하며, model selection 과 최종 평가 단계에서 한다.

#### How

선택과 성능 추정을 모두 cross-validation 으로 하면 nested cross-validation 을 쓴다. Inner loop 의 K-fold 로 hyperparameter 를 고르고, outer loop 의 K-fold 로 그 선택 과정 전체의 성능을 추정하며, scikit-learn 에서는 `GridSearchCV` 를 `cross_val_score` 에 넣어 구현한다. Test set 은 선택이 모두 끝난 뒤 한 번 쓰고, 쓴 횟수와 그 뒤에 바꾼 내용을 기록한다.

#### Interpretation

Cross-validation 으로 tuning 과 오차 추정을 함께 하면 오차를 낮게 추정하고, nested cross-validation 은 독립 test set 에서 얻은 오차에 가까운 추정값을 준다 [[13](#ref-13)] [[14](#ref-14)] ([Appendix B](#appendix-b-experimental-results-in-the-literature)). Selection 의 bias 는 validation 점수 자체에 들어 있어 training 오차와 validation 오차의 차이로는 드러나지 않는다. Nested cross-validation 은 selection 의 bias 를 뺀 성능 추정값을 줄 뿐, model parameter 의 overfitting 자체를 막지는 않는다. 같은 cross-validation 점수로 hyperparameter 를 고르고 그 점수를 성능으로 보고하거나, test 점수를 보고 feature, model, threshold 를 바꾸거나, 후보 model 수가 많고 data 가 적으면 점수를 믿을 수 없다.

## 8. Statistical Significance

이 꼭지의 항목은 식 (3) 의 SS 로, data 분할과 random seed 에 따른 $L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model})$ 의 퍼짐을 확인한다. Bouthillier 등은 benchmark 의 variance 를 고려해 model 의 개선을 검출하는 비교 방법의 오류율을 연구했다 [[15](#ref-15)].

반복마다의 validation 평균 loss 와 그 평균은 아래 [Fig 4](#fig-4) 이다.

<img src="model-validation-considerations-ko_fig/fig4-repeated-loss.svg" width="700" style="max-width: 100%;" alt="Fig 4">

<a id="fig-4"></a>
Fig 4. Validation losses of repeated runs and their mean

막대는 반복 $r$ 마다의 $L_{S_{\mathrm{valid}},r}$, 점선은 $R$ 개를 평균한 $L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model})$ 이며, SS 의 한 항은 막대 하나와 점선의 차이를 $R$ 로 나눈 값이다.

### 8.1 Model Stability

#### What

Data split, parameter 초기값, hyperparameter 탐색의 random seed 에 따른 점수의 퍼짐을 확인한다. Bouthillier 등은 data sampling, parameter initialization, hyperparameter 선택에서 생기는 variance 가 benchmark 결과를 뚜렷하게 바꾼다고 보고했다 [[15](#ref-15)]. 이 확인은 학습 과정에 random 요소가 있다는 전제에서 하며, model selection 단계에서 한다.

#### How

Randomize 할 variation source 와 반복 횟수는 계산 예산으로 정한다. 반복 횟수가 같으면 seed 하나만 바꾸지 않고 split, 초기값, hyperparameter 탐색의 seed 를 함께 바꾼다. 반복마다 seed 를 기록하고, 점수의 평균과 표준편차를 함께 보고한다.

#### Interpretation

여러 variation source 를 함께 randomize 한 추정은 source 하나만 바꾼 추정보다 이상적인 추정에 더 가깝다 [[15](#ref-15)] ([Appendix B](#appendix-b-experimental-results-in-the-literature)). Seed 하나로 얻은 점수로 두 model 을 견주거나, split 을 고정한 채 초기값만 바꾸면 점수의 퍼짐을 믿을 수 없다.

## 9. Baseline Comparison

이 꼭지의 항목은 식 (3) 의 BC 로, 같은 split 에서 model 과 baseline model 의 validation 평균 loss 차이 $L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model}) - L_{S_{\mathrm{valid}}}(\mathrm{baseline})$ 를 확인한다.

### 9.1 Baseline Comparison

#### What

Model 과 같은 split, 같은 지표로 feature 를 쓰지 않는 규칙의 점수를 구해, model 의 점수가 그보다 나은지 확인한다. scikit-learn 은 이 규칙을 dummy estimator 로 주며, dummy estimator 의 `predict` 는 feature 를 쓰지 않는다 [[16](#ref-16)]. 이 확인은 baseline model 과 model 을 같은 split, 같은 지표로 평가한다는 전제에서 하며, evaluation 단계에서 한다.

#### How

분류는 `DummyClassifier` 의 `most_frequent` 나 `prior`, 회귀는 `DummyRegressor` 의 `mean` 이나 `median` 을 쓴다 [[16](#ref-16)]. 현장에서 지금 쓰는 판정 방법이나 기존 model 이 있으면 그것도 baseline model 로 둔다.

#### Interpretation

Model 의 점수는 baseline model 점수와의 차이로 보고하며, 그 차이가 data 분할에서 생긴 우연인지는 점수 차이의 신뢰구간으로 판정한다. 드문 class 가 있는 분류에서 accuracy 만 보고하면 비교를 믿을 수 없다. `most_frequent` 는 다수 class 만 예측하므로 accuracy 는 다수 class 의 비율과 같으며, scikit-learn 은 positive class 가 드물 때의 F1 을 dummy estimator 를 둔 주된 동기로 들었다 [[16](#ref-16)].

## 10. Generalization Gap

이 꼭지의 항목은 식 (5) 의 generalization gap $(L_D - L_{S_{\mathrm{test}}}) + (L_{S'} - L_{D'})$ 의 크기를 확인한다.

### 10.1 Performance Uncertainty

#### What

유한 표본에서 잰 점수가 population loss 에서 얼마나 벗어날 수 있는지를 점수의 신뢰구간으로 확인하고, 두 model 의 점수 차이가 data 분할에서 생긴 우연인지 통계 검정으로 확인한다. 이 항목은 점수 하나의 퍼짐을 다루며, 예측 하나의 퍼짐은 predictive uncertainty 로 따로 확인한다. 이 확인은 같은 split 에서 두 model 을 학습하고 평가한다는 전제에서 하며, evaluation 단계에서 한다.

#### How

신뢰구간은 Bates 등의 nested cross-validation 으로 cross-validation 추정값의 mean squared error 를 추정해 구한다 [[17](#ref-17)]. 두 classifier 를 견줄 때는 2-fold cross-validation 을 다섯 번 반복하는 5×2 cv paired t test 를 쓰며, 이 test 의 Type I error 는 허용 범위 안이다 [[18](#ref-18)] ([Appendix B](#appendix-b-experimental-results-in-the-literature)). Nested cross-validation 은 목적에 따라 추정하는 양이 다르며, 두 목적은 아래 Table 6 이다.

Table 6. Purpose of nested cross-validation and the quantity it estimates

| Purpose                    | Estimated quantity                          |
| :------------------------: | :-----------------------------------------: |
| Model selection evaluation | hyperparameter 선택 절차 전체의 일반화 성능 |
| Variance estimation        | 성능 추정값의 variance 와 신뢰구간          |

#### Interpretation

Cross-validation 은 지금 가진 data 로 학습한 model 의 오차가 아니라 같은 모집단의 다른 training set 으로 학습한 model 의 평균 오차를 추정한다 [[17](#ref-17)]. Fold 점수는 training data 를 서로 공유해 독립이 아니므로, fold 점수를 독립 표본으로 보고 구한 흔한 신뢰구간은 variance 를 작게 추정해 coverage 가 목표보다 낮다. Bates 등의 nested cross-validation 은 신뢰구간의 폭을 넓히고 목표에 가까운 coverage 를 준다 [[17](#ref-17)]. 꼭지 7.1 의 tuning 용 nested cross-validation 은 선택 절차의 성능 추정값 하나를 주며, 그 추정값의 신뢰구간은 주지 않는다.

## 11. Performance Reliability

이 꼭지의 세 항목은 식 (5) 의 PR 로, 평균 loss 하나에 드러나지 않는, subgroup, feature 값, 예측 확률마다 다른 loss 를 확인한다.

행 묶음마다의 평균 loss 와 행의 비율은 아래 [Fig 5](#fig-5) 이다.

<img src="model-validation-considerations-ko_fig/fig5-group-loss.svg" width="700" style="max-width: 100%;" alt="Fig 5">

<a id="fig-5"></a>
Fig 5. Average loss of each row group in the deploy data

$S'$ 의 행을 $M$ 개 묶음으로 나누면 묶음 $g$ 마다 평균 loss $L_{S',g}$ 와 행의 비율 $w_g$ 가 있고, $L_{S'}$ 는 $w_g$ 로 가중한 $L_{S',g}$ 의 합이며, PR 의 한 항은 $L_{S',g}$ 와 $L_{S'}$ 의 차이에 $w_g$ 를 곱한 값이다.

### 11.1 Subgroup Performance

#### What

지표를 subgroup 마다 나누어 계산해, 전체 평균 점수가 표본이 적은 subgroup 의 실패를 가리는지 확인한다. Label 이 구별하지 않는 subset 에서 model 이 실패하는 현상을 hidden stratification 이라 한다 [[19](#ref-19)] ([Appendix B](#appendix-b-experimental-results-in-the-literature)). 이 확인은 subgroup 을 가르는 열 (장비, 공정 단계, 제품, 인구 집단) 을 evaluation data 에 남긴다는 전제에서 하며, evaluation 단계에서 한다.

#### How

Subgroup 열마다 같은 지표를 계산하고, subgroup 의 표본 수를 함께 보고한다. Mitchell 등은 model card 에서 평가 결과를 집단, 영역 조건, 그 교차 조합으로 나누어 보고하게 했다 [[20](#ref-20)].

#### Interpretation

Subgroup 마다의 지표를 전체 지표와 견주어, 전체 평균이 가린 subgroup 을 찾는다. Label 이 subgroup 을 구별하지 않거나 subgroup 의 표본 수가 적으면 subgroup 의 지표를 믿을 수 없다.

### 11.2 Residual Analysis

#### What

Evaluation data 의 residual 을 feature, 예측값, 측정 순서에 대해 그려 model 의 가정이 맞는지 확인한다. NIST/SEMATECH e-Handbook 은 graphical residual analysis 를 process modeling 에서 model validation 의 주된 도구로 두며, 높은 $R^2$ 가 model 이 data 에 맞는다는 것을 보장하지 않는다고 본다 [[21](#ref-21)]. Residual 은 i 번째 행의 측정값 $y_i$ 에서 예측값 $\hat{y}_i$ 를 뺀 값 $e_i$ 이다. 이 확인은 regression model 의 residual 을 training 에 쓰지 않은 data 에서 계산한다는 전제에서 하며, evaluation 단계에서 한다.

#### How

아래 Table 7 의 그림을 모두 그린다.

Table 7. Residual plot and the model assumption it checks

| Plot                                 | Assumption checked              |
| :----------------------------------: | :-----------------------------: |
| Residual vs feature                  | 함수 꼴에 빠진 항이 없음        |
| Residual vs predicted value          | residual 의 분산이 일정함       |
| Residual vs run order                | process 에 drift 가 없음        |
| Lag plot of residuals                | random error 가 서로 독립임     |
| Histogram of residuals               | random error 가 정규분포를 따름 |
| Normal probability plot of residuals | random error 가 정규분포를 따름 |

#### Interpretation

Table 7 의 그림에서 residual 이 0 주위에 무작위로 흩어지지 않고 곡선, 깔때기 꼴, 시간에 따른 추세를 보이면 그 가정이 어긋난 것이다. NIST 는 lack-of-fit test 같은 numerical method 를 그림의 판정을 뒷받침하는 데 쓴다 [[21](#ref-21)]. 추정할 parameter 수가 data 크기에 가깝거나 binary data 의 logistic regression 이면, NIST 는 residual 그림을 읽기 어렵다고 본다 [[21](#ref-21)].

### 11.3 Predictive Uncertainty and Calibration

#### What

Model 이 내놓은 확률이나 분위수가 실제 빈도와 같은지 (calibration) 보고, 예측마다 둔 prediction interval 이 목표 비율로 실제 값을 담는지 (coverage) 확인한다. 이 확인은 예측 확률, 예측 분포, prediction interval 을 threshold 판정, 위험 계산, 공정 조치에 그대로 쓰고, calibration 에 쓴 data 와 deploy 뒤 data 가 exchangeable 하다는 전제에서 하며, evaluation 단계와 deploy 뒤 예측마다 한다.

#### How

Calibration map 과 interval 의 폭은 training 에 쓰지 않은 data 로 정한다. 분류의 calibration 은 reliability diagram 과 expected calibration error (ECE) 로 보며, scikit-learn 의 `CalibratedClassifierCV` 가 calibration map 을 cross-validation 으로 fit 한다. ECE 는 예측 확률을 같은 폭의 구간 $J$ 개로 나누고, 구간마다 정확도와 평균 확률의 차이의 절댓값을 구간에 든 표본 수로 가중해 더한 값이다 [[22](#ref-22)].

```math
\mathrm{ECE} = \sum_{j=1}^{J} \frac{|B_{j}|}{N} \left| \mathrm{acc}(B_{j}) - \mathrm{conf}(B_{j}) \right| \hspace{19em} (7)
```

식 (7) 에서 $B_{j}$ 는 예측 확률이 j 번째 구간에 든 표본의 집합, $|B_{j}|$ 는 그 표본 수, $N$ 은 전체 표본 수, $\mathrm{acc}(B_{j})$ 는 $B_{j}$ 의 정확도, $\mathrm{conf}(B_{j})$ 는 $B_{j}$ 의 평균 예측 확률이다. 절댓값이 없으면 확률이 실제보다 높은 구간과 낮은 구간의 차이가 서로 상쇄된다.

Regression 에서는 예측 분포의 분위수로 calibration 을 본다. Kuleshov 등은 regression model 이 내놓은 p 분위수 아래에 실제 값이 드는 비율이 모든 p 에서 p 와 같을 때 calibration 이 맞는다고 보고, Platt scaling 을 본떠 training 에 쓰지 않은 data 로 isotonic regression 을 fit 해 분위수를 다시 맞추는 절차를 제안했다 [[23](#ref-23)]. 그 절차의 동기가 된 실험 결과는 [Appendix B](#appendix-b-experimental-results-in-the-literature) 에 있다.

Predictive uncertainty 는 예측마다 prediction interval 을 두고 coverage 를 잰다. Split conformal prediction 은 training 에 쓰지 않은 calibration set 의 행 $n_{\mathrm{cal}}$ 개에서 nonconformity score 를 구하고, 그 분위수로 interval 의 폭을 정한다 [[24](#ref-24)].

```math
\hat{q} = \mathrm{Quantile}\left(s_{1}, \ldots, s_{n_{\mathrm{cal}}};\ \frac{\lceil (n_{\mathrm{cal}}+1)(1-\alpha) \rceil}{n_{\mathrm{cal}}}\right) \hspace{19em} (8)
```

식 (8) 에서 $s_{i} = |y_{i} - \hat{y}_{i}|$ 는 calibration set 의 i 번째 행의 nonconformity score 이고, 새 행의 prediction interval 은 예측값에 $\hat{q}$ 를 빼고 더한 구간이다. Interval 이 실제 값을 놓쳐도 되는 비율 $\alpha$ 는 과제 요구사항으로 정하고, coverage 와 interval 의 평균 폭을 함께 보고한다.

#### Interpretation

분류에서는 ECE 가 0 에 가까울수록, regression 에서는 p 분위수 아래에 실제 값이 드는 비율이 p 에 가까울수록 calibration 이 맞는다. Prediction interval 은 evaluation data 에서 coverage 가 목표 $1 - \alpha$ 에 닿는지로 판정한다. Calibration set 과 새 행이 exchangeable 하면 이 interval 의 coverage 는 $1 - \alpha$ 이상이지만, 이 coverage 는 모든 행에 대한 평균 (marginal coverage) 이며 행 하나하나에서 $1 - \alpha$ 를 보장하지 않는다 [[24](#ref-24)]. 그러므로 coverage 를 subgroup 마다 따로 계산해, 어느 subgroup 에서 coverage 가 목표에 못 미치는지 확인한다. 깊은 neural network, boosting, SVM 처럼 확률이 한쪽으로 치우치는 model 이거나, distribution shift 가 있거나, 시간 순서가 있는 data 에서 과거 행으로만 calibration 에 쓸 data 를 만들면 calibration 과 coverage 를 믿을 수 없다.

## 12. Distribution Gap

이 꼭지의 세 항목은 식 (5) 의 distribution gap $L_{D'} - L_D$ 를 확인한다.

### 12.1 Extrapolation Capability

#### What

Training data 의 feature 범위 밖에 있는 행에서 오차를 재고, 새 행이 training data 에서 얼마나 떨어져 있는지를 예측마다 잰다. Training 범위 밖의 행은 세 경우로 나뉜다.

1. Predictor 하나의 값이 training data 의 최솟값과 최댓값 밖에 있음.
2. Predictor 마다는 범위 안이지만 그 값의 조합이 training data 에 없음.
3. 범위와 조합은 training data 안에 있지만 주변에 training 행이 드묾.

세 경우는 아래 [Fig 6](#fig-6) 이다.

<img src="model-validation-considerations-ko_fig/fig6-input-regions.svg" width="700" style="max-width: 100%;" alt="Fig 6">

<a id="fig-6"></a>
Fig 6. Three cases of a row outside the training data

세 panel 의 가로축 $x_1$ 과 세로축 $x_2$ 는 두 feature 이다. 점선 상자는 feature 마다의 training 범위이고, 회색 점은 training data, 빨간 점은 새 행이다.

- (a) Range: 새 행의 $x_1$ 이 training data 의 $x_1$ 범위 밖에 있다.
- (b) Combination: $x_1$ 과 $x_2$ 는 각각 범위 안이지만, 두 값의 조합이 training data 가 차지하는 영역 밖에 있다.
- (c) Density: 범위와 조합은 training data 안에 있지만, 새 행 주변에 training 행이 없다.

점선 상자만 보면 (b) 와 (c) 의 새 행은 범위 안에 있다. 이 확인은 deploy 뒤 행이 training data 의 area of applicability (AOA), 곧 cross-validation 오차가 성립한다고 추정하는 feature space 의 영역 안에 있으면 cross-validation 오차가 그 행에도 성립한다는 전제에서 하며, evaluation 단계와 deploy 뒤 예측마다 한다.

#### How

Random split 의 evaluation fold 에도 세 경우의 행이 들 수 있지만, 그 비율은 deploy 뒤 data 에서의 비율과 관계가 없다. 그래서 범위 밖 오차는 feature space 에서 block 을 나누어 잰다. Roberts 등은 extrapolation 이 목적이면 feature space 에서 block 을 나눈 cross-validation 이 더 나은 오차 추정값을 준다고 보고했다 [[7](#ref-7)]. 절차는 셋이다.

1. Predictor 를 표준화한 뒤 clustering 으로 행을 block 으로 묶는다.
2. Block 번호를 `groups` 로 두고 `GroupKFold` 로 block 을 통째로 hold out 한다.
3. Evaluation 행을 AOA 안과 밖으로 나누어 오차를 따로 계산한다.

새 행이 AOA 안에 있는지는 dissimilarity index (DI) 로 판정한다. Meyer 와 Pebesma 의 DI 는 새 행에서 가장 가까운 training 행까지의 거리를 training 행 사이 거리의 평균으로 나눈 값이다 [[25](#ref-25)].

```math
\mathrm{DI}(\mathbf{x}) = \frac{d_{\min}(\mathbf{x})}{\bar{d}_{\mathrm{train}}} \hspace{19em} (9)
```

식 (9) 에서 $\mathbf{x}$ 는 새 행의 feature vector, $d_{\min}(\mathbf{x})$ 는 $\mathbf{x}$ 에서 가장 가까운 training 행까지의 거리, $\bar{d}_{\mathrm{train}}$ 은 training 행 두 개씩의 거리를 모두 평균한 값이다. 두 거리는 feature 를 표준화하고 feature 마다 model 의 importance 로 가중한 feature space 에서 잰다 [[25](#ref-25)]. AOA 의 문턱값은 cross-validation 방식으로 계산한 training data 의 DI 분포에서 정하며, 어느 분위수를 쓸지는 과제에서 정한다. 이 방법은 R package CAST 에 있다.

#### Interpretation

범위 밖 성능은 3 단계에서 얻은 AOA 밖 오차로 판정한다. Block 점수와 random K-fold 점수의 차이에는 행 사이의 의존과 extrapolation 이 함께 들어 있으므로, 그 차이를 범위 밖 성능 저하로 읽지 않는다. AOA 안이라는 판정은 cross-validation 오차가 그 행에도 성립하리라는 추정이며, 그 행의 예측 오차를 보장하지 않는다. 문턱값에 따른 AOA 안과 밖의 오차는 [Appendix B](#appendix-b-experimental-results-in-the-literature) 에 있다. 새 공정 조건, 새 장비, training 에 없던 값의 조합으로 AOA 밖 행이 들어오면, 그 행에서는 cross-validation 오차를 믿을 수 없다.

### 12.2 Distribution Shift

#### What

Feature $X$ 와 target $Y$ 의 joint distribution 이 deploy 뒤에 바뀌었는지 확인한다. Moreno-Torres 등은 dataset shift 를 training 과 test 의 joint distribution 이 다른 경우로 두고, 바뀌는 부분에 따라 아래 Table 8 의 세 갈래로 나누었다 [[26](#ref-26)].

Table 8. Type of dataset shift and its check

| Shift type      | Changes       | Unchanged        | Check                                                                        |
| :-------------: | :-----------: | :--------------: | :--------------------------------------------------------------------------: |
| Covariate shift | $P(X)$        | $P(Y \mid X)$    | feature 의 two-sample test (feature 별 KS test, MMD test, domain classifier) |
| Label shift     | $P(Y)$        | $P(X \mid Y)$    | 예측값 분포로 한 BBSE test                                                   |
| Concept shift   | $P(Y \mid X)$ | 따로 가정해야 함 | feature 만으로 검정할 수 없음                                                |

Concept shift 는 $P(Y \mid X)$ 가 바뀌는 것만 정하고 다른 분포가 그대로인지는 정하지 않으므로, 어느 분포가 그대로인지는 과제에서 따로 가정한다. 이 확인은 production data 의 feature 를 label 없이 모을 수 있다는 전제에서 하며, evaluation 단계에서 한다.

#### How

Shift 검출 방법마다 확인하는 대상은 아래 Table 9 이다.

Table 9. Shift detection method and its target

| Method            | Target of the check                                                 |
| :---------------: | :-----------------------------------------------------------------: |
| KS test           | feature 하나의 marginal distribution                                |
| MMD test          | 여러 feature 를 함께 본 feature 분포                                |
| Domain classifier | training data 와 production data 의 feature joint distribution 차이 |

검정의 유의수준은 과제에서 정하고, feature 별 Kolmogorov-Smirnov (KS) test 는 feature 수로 Bonferroni 보정을 한다. Feature 별 KS test 는 feature 하나의 marginal distribution 만 검정하므로, marginal 은 그대로이고 feature 사이의 상관만 바뀐 shift 는 MMD test 나 domain classifier 로 찾는다. Lipton 등의 black box shift estimation (BBSE) 은 임의의 model 에서 confusion matrix 가 invertible 하면 그 model 의 예측값 분포로 test data 의 $P(Y)$ 를 추정하고, 그 추정값으로 label shift 를 검정한다 [[27](#ref-27)]. Shift 검출 방법을 견준 실험 결과는 [Appendix B](#appendix-b-experimental-results-in-the-literature) 에 있다.

#### Interpretation

Covariate shift 와 label shift 는 $X$ 나 model 의 예측값만으로 검정할 수 있으므로, 검정이 귀무가설을 기각하면 그 shift 가 있다고 판정한다. $P(X)$ 가 그대로인 concept shift 는 feature 만으로 드러나지 않으므로, 검정이 기각하지 않았다고 concept shift 가 없다고 판정하지 않는다. 공정 변경, 장비 교체, 계측 방법 변경, 시장 변화가 있으면 evaluation 점수를 믿을 수 없다.

### 12.3 Robustness

#### What

Feature 값에 corruption 과 perturbation 을 정도별로 주고, 정도에 따른 성능 저하를 확인한다. 이 평가는 최악의 경우를 찾는 adversarial perturbation 이 아니라 흔히 생기는 corruption 을 대상으로 한다 [[28](#ref-28)]. 이 확인은 deploy 뒤 feature 값에 들어올 noise, 결측, offset 의 종류를 미리 정할 수 있다는 전제에서 하며, evaluation 단계에서 한다.

#### How

Corruption 의 종류와 정도별 크기는 계측 system 의 noise 와 현장의 결측 이력으로 과제에서 정한다. 정도마다 같은 지표를 계산해 정도에 따른 저하를 보고한다.

#### Interpretation

Clean data 의 오차가 줄어도 corruption 에서 늘어나는 오차는 거의 줄지 않았다 [[28](#ref-28)] ([Appendix B](#appendix-b-experimental-results-in-the-literature)). 그러므로 robustness 는 clean data 점수로 짐작하지 않고, corruption 을 준 data 의 점수로 판정한다. Evaluation data 가 깨끗한 계측값만 담아 현장 data 에 있는 noise 와 결측이 빠지면 점수를 믿을 수 없다.

## References

<a id="ref-1"></a>
[1] Recht, B., Roelofs, R., Schmidt, L., & Shankar, V. (2019). [Do ImageNet classifiers generalize to ImageNet?](https://arxiv.org/abs/1902.10811) *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97, 5389–5400.<br>
<a id="ref-2"></a>
[2] Kaufman, S., Rosset, S., & Perlich, C. (2011). [Leakage in data mining: Formulation, detection, and avoidance](https://doi.org/10.1145/2020408.2020496). *Proceedings of the 17th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 556–563.<br>
<a id="ref-3"></a>
[3] Kapoor, S., & Narayanan, A. (2023). [Leakage and the reproducibility crisis in machine-learning-based science](https://doi.org/10.1016/j.patter.2023.100804). *Patterns*, 4, 100804.<br>
<a id="ref-4"></a>
[4] scikit-learn developers. [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html) and [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html). *scikit-learn User Guide*.<br>
<a id="ref-5"></a>
[5] Hastie, T., Tibshirani, R., & Friedman, J. (2009). [The Elements of Statistical Learning](https://doi.org/10.1007/978-0-387-84858-7) (2nd ed.), Section 7.10.2. Springer.<br>
<a id="ref-6"></a>
[6] Blagus, R., & Lusa, L. (2015). [Joint use of over- and under-sampling techniques and cross-validation for the development and assessment of prediction models](https://doi.org/10.1186/s12859-015-0784-9). *BMC Bioinformatics*, 16.<br>
<a id="ref-7"></a>
[7] Roberts, D. R., et al. (2017). [Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure](https://doi.org/10.1111/ecog.02881). *Ecography*, 40(8), 913–929.<br>
<a id="ref-8"></a>
[8] Bergmeir, C., Hyndman, R. J., & Koo, B. (2018). [A note on the validity of cross-validation for evaluating autoregressive time series prediction](https://doi.org/10.1016/j.csda.2017.11.003). *Computational Statistics & Data Analysis*, 120, 70–83.<br>
<a id="ref-9"></a>
[9] scikit-learn developers. [sklearn.model_selection.TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html). *scikit-learn API Reference*.<br>
<a id="ref-10"></a>
[10] statsmodels developers. [statsmodels.tsa.stattools: adfuller and kpss](https://raw.githubusercontent.com/statsmodels/statsmodels/main/statsmodels/tsa/stattools/_stattools.py). *statsmodels source code*.<br>
<a id="ref-11"></a>
[11] Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). [Testing the null hypothesis of stationarity against the alternative of a unit root](https://doi.org/10.1016/0304-4076(92)90104-Y). *Journal of Econometrics*, 54, 159–178.<br>
<a id="ref-12"></a>
[12] scikit-learn developers. [Validation curves: plotting scores to evaluate models](https://scikit-learn.org/stable/modules/learning_curve.html). *scikit-learn User Guide*.<br>
<a id="ref-13"></a>
[13] Varma, S., & Simon, R. (2006). [Bias in error estimation when using cross-validation for model selection](https://doi.org/10.1186/1471-2105-7-91). *BMC Bioinformatics*, 7, 91.<br>
<a id="ref-14"></a>
[14] Cawley, G. C., & Talbot, N. L. C. (2010). [On over-fitting in model selection and subsequent selection bias in performance evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). *Journal of Machine Learning Research*, 11, 2079–2107.<br>
<a id="ref-15"></a>
[15] Bouthillier, X., et al. (2021). [Accounting for variance in machine learning benchmarks](https://arxiv.org/abs/2103.03098). *Proceedings of Machine Learning and Systems*, 3.<br>
<a id="ref-16"></a>
[16] scikit-learn developers. [Metrics and scoring: quantifying the quality of predictions, Dummy estimators](https://scikit-learn.org/stable/modules/model_evaluation.html). *scikit-learn User Guide*.<br>
<a id="ref-17"></a>
[17] Bates, S., Hastie, T., & Tibshirani, R. (2024). [Cross-validation: What does it estimate and how well does it do it?](https://doi.org/10.1080/01621459.2023.2197686) *Journal of the American Statistical Association*, 119(546), 1434–1445.<br>
<a id="ref-18"></a>
[18] Dietterich, T. G. (1998). [Approximate statistical tests for comparing supervised classification learning algorithms](https://doi.org/10.1162/089976698300017197). *Neural Computation*, 10(7), 1895–1923.<br>
<a id="ref-19"></a>
[19] Oakden-Rayner, L., Dunnmon, J., Carneiro, G., & Ré, C. (2020). [Hidden stratification causes clinically meaningful failures in machine learning for medical imaging](https://doi.org/10.1145/3368555.3384468). *Proceedings of the ACM Conference on Health, Inference, and Learning*.<br>
<a id="ref-20"></a>
[20] Mitchell, M., et al. (2019). [Model cards for model reporting](https://doi.org/10.1145/3287560.3287596). *Proceedings of the Conference on Fairness, Accountability, and Transparency*.<br>
<a id="ref-21"></a>
[21] NIST/SEMATECH. [e-Handbook of Statistical Methods, Section 4.4.4: How can I tell if a model fits my data?](https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd44.htm). National Institute of Standards and Technology.<br>
<a id="ref-22"></a>
[22] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). [On calibration of modern neural networks](https://arxiv.org/abs/1706.04599). *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70.<br>
<a id="ref-23"></a>
[23] Kuleshov, V., Fenner, N., & Ermon, S. (2018). [Accurate uncertainties for deep learning using calibrated regression](https://arxiv.org/abs/1807.00263). *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80.<br>
<a id="ref-24"></a>
[24] Angelopoulos, A. N., & Bates, S. (2021). [A gentle introduction to conformal prediction and distribution-free uncertainty quantification](https://arxiv.org/abs/2107.07511). *arXiv:2107.07511*.<br>
<a id="ref-25"></a>
[25] Meyer, H., & Pebesma, E. (2021). [Predicting into unknown space? Estimating the area of applicability of spatial prediction models](https://doi.org/10.1111/2041-210X.13650). *Methods in Ecology and Evolution*, 12, 1620–1633.<br>
<a id="ref-26"></a>
[26] Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., & Herrera, F. (2012). [A unifying view on dataset shift in classification](https://doi.org/10.1016/j.patcog.2011.06.019). *Pattern Recognition*, 45(1), 521–530.<br>
<a id="ref-27"></a>
[27] Lipton, Z. C., Wang, Y.-X., & Smola, A. J. (2018). [Detecting and correcting for label shift with black box predictors](https://arxiv.org/abs/1802.03916). *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80.<br>
<a id="ref-28"></a>
[28] Hendrycks, D., & Dietterich, T. (2019). [Benchmarking neural network robustness to common corruptions and perturbations](https://arxiv.org/abs/1903.12261). *International Conference on Learning Representations*.<br>
<a id="ref-29"></a>
[29] Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). [Failing loudly: An empirical study of methods for detecting dataset shift](https://arxiv.org/abs/1810.11953). *Advances in Neural Information Processing Systems*, 32.

---

## Appendix A. Terminology

- **adaptivity gap**: 이 문서에서, model 을 validation data 에 맞추어 고른 탓에 validation loss 가 선택에 쓰지 않은 test data 의 loss 보다 작게 나온 정도. Recht 등은 test set 에 맞추어 고른 탓에 test 오차가 population loss 보다 작게 나온 정도로 정의했다.
- **area of applicability (AOA)**: Model 의 cross-validation 오차가 성립한다고 추정하는 feature space 의 영역.
- **augmented Dickey-Fuller (ADF) test**: Series 에 unit root 가 있다는 귀무가설을 검정하는 방법.
- **average loss (평균 loss)**: data 의 행마다 잰 loss 의 평균. 분포이면 그 분포에서 뽑은 행의 loss 기댓값.
- **baseline comparison**: 이 문서에서, 같은 split 에서 model 과 baseline model 의 validation 평균 loss 차이를 확인하는 범주.
- **baseline model**: feature 를 쓰지 않거나 지금 쓰는 방법으로, model 과 같은 split, 같은 지표로 점수를 구해 model 과 견주는 기준 model.
- **black box shift estimation (BBSE)**: Predictor 의 confusion matrix 와 예측값 분포로 test data 의 class 비율을 추정하는 방법.
- **block cross-validation**: 서로 의존하는 행을 block 으로 묶고 block 을 통째로 hold out 하는 cross-validation.
- **Bonferroni 보정**: 검정을 m 번 할 때 유의수준을 m 으로 나누어 쓰는 보정.
- **concept shift**: feature 가 주어졌을 때 target 의 조건부 분포 $P(Y \mid X)$ 가 바뀌는 현상.
- **conformal prediction**: Calibration set 의 nonconformity score 분위수로 정한 폭의 prediction interval 을 주는 방법.
- **corruption**: feature 값에 더해진 noise, 흐림, 결측 같은 일상적인 손상.
- **covariate shift**: feature 와 target 의 관계 $P(Y \mid X)$ 는 그대로인 채 feature 분포 $P(X)$ 만 바뀌는 현상.
- **coverage**: Prediction interval 이 실제 값을 담은 행의 비율.
- **data leakage**: 예측 시점에 정당하게 쓸 수 없는 정보가 학습에 들어가는 것.
- **dataset shift**: Training data 와 test data 의 feature 와 target 의 joint distribution 이 다른 현상.
- **dissimilarity index (DI)**: 새 행에서 가장 가까운 training 행까지의 거리를 training 행 사이 거리의 평균으로 나눈 값. 거리는 표준화하고 importance 로 가중한 feature space 에서 잰다.
- **distribution gap**: Recht 등의 정의로, 두 분포에서 population loss 의 차이.
- **domain classifier**: Training data 와 production data 를 가르도록 학습한 classifier.
- **dummy estimator**: feature 를 쓰지 않고 training target 의 통계량이나 정한 값을 예측하는 estimator.
- **evaluation gap**: 이 문서에서, data leakage, sampling and split design, time-series check 의 세 항목이 하나씩 만든 validation 평균 loss 의 차이를 더한 값.
- **expected calibration error (ECE)**: 예측 확률 구간마다 정확도와 평균 확률의 차이의 절댓값을 표본 수로 가중해 더한 값.
- **extrapolation**: Training data 의 feature 범위 밖에 있는 행에 대한 예측.
- **generalization gap**: 이 문서에서, test data 와 deploy 뒤 data 의 두 유한 표본에서 잰 loss 가 각자를 뽑은 분포의 population loss 에서 벗어난 정도의 합. Recht 등은 유한 표본 하나에 대해 정의했다.
- **hidden stratification**: Label 이 구별하지 않는 subset 에서 model 의 성능이 낮은 현상.
- **i.i.d.**: 모든 행이 서로 독립이고 같은 분포에서 나왔다는 가정.
- **isotonic regression**: 예측 점수를 단조 증가 함수로 확률에 대응시키는 calibration 방법.
- **KPSS test**: Series 가 level 또는 trend 주위에서 stationary 하다는 귀무가설을 검정하는 방법.
- **label shift**: 각 class 안의 feature 분포 $P(X \mid Y)$ 는 그대로인 채 class 비율 $P(Y)$ 만 바뀌는 현상. Prior probability shift 라고도 한다.
- **learning curve**: Training data 크기에 따른 training 점수와 validation 점수의 곡선.
- **look-ahead bias**: 예측 시점 뒤의 값이 training 이나 feature 계산에 들어가 생기는 bias.
- **loss**: 행 하나에서 model 이 feature 로 구한 예측값이 target 과 얼마나 다른지를 잰 0 이상의 값. 예측값이 target 에 가까울수록 작다.
- **maximum mean discrepancy (MMD)**: 두 표본의 kernel 평균 사이 거리로 두 분포가 같은지 검정하는 multivariate two-sample test.
- **model card**: 학습한 model 의 용도와 평가 절차와 subgroup 별 성능을 적은 문서.
- **model selection bias**: Model 선택에 쓴 data 의 점수를 성능으로 보고할 때 생기는, 실제 성능보다 높은 쪽의 bias.
- **nested cross-validation**: Inner loop 에서 hyperparameter 를 고르고 outer loop 에서 그 선택 과정 전체의 성능을 추정하는 cross-validation.
- **nonconformity score**: 실제 값이 예측값에서 얼마나 벗어났는지를 재는 점수. 이 문서에서는 residual 의 절댓값.
- **overfitting**: Training 점수는 높고 validation 점수는 낮은 상태.
- **performance reliability**: 이 문서에서, 평균 loss 하나에 드러나지 않는, subgroup, feature 값, 예측 확률마다 다른 loss.
- **perturbation**: feature 값에 준 작은 변화.
- **Platt scaling**: 예측 점수에 logistic regression 을 fit 하여 확률로 바꾸는 calibration 방법.
- **prediction interval**: 새 행 하나의 실제 값이 정한 확률로 들어 있을 구간.
- **reliability diagram**: 예측 확률 구간마다 평균 확률과 실제 빈도를 견준 그림.
- **residual**: 측정값에서 예측값을 뺀 값.
- **stationary**: 평균, 분산, autocorrelation 이 시간에 따라 바뀌지 않는 series 의 성질.
- **statistical significance**: 이 문서에서, 평균 loss 의 차이가 split 과 random seed 에 따른 점수의 퍼짐보다 큰지를 확인하는 범주.
- **test-to-deploy gap**: 이 문서에서, test data 에서 잰 loss 와 deploy 뒤 data 의 loss 사이의 차이.
- **train-to-test gap**: 이 문서에서, training data 에서 잰 loss 와 test data 에서 잰 loss 사이의 차이.
- **train-validation gap**: 이 문서에서, training data 에서 잰 loss 와 validation data 에서 잰 loss 의 차이.
- **two-sample test**: 두 표본이 같은 분포에서 나왔는지 검정하는 방법.
- **underfitting**: Training 점수와 validation 점수가 모두 낮은 상태.
- **unit root**: Autoregressive model 의 특성방정식이 1 을 근으로 갖는 것. 이 근이 있으면 series 는 stationary 하지 않다.
- **validation curve**: Hyperparameter 하나의 값에 따른 training 점수와 validation 점수의 곡선.

## Appendix B. Experimental Results in the Literature

본문의 항목이 근거로 든 문헌의 실험 결과는 아래이다.

- Data Leakage: Kapoor 와 Narayanan 은 17 개 분야 294 편의 논문에서 leakage 를 찾았고, leakage 를 고친 뒤 civil war 예측에서 복잡한 ML model 이 logistic regression 보다 낫다는 결과가 사라졌다고 보고했다 [[3](#ref-3)].
- Data Leakage: Hastie 등의 예에서는 class 와 무관한 feature 5000 개 가운데 class 와 상관이 큰 100 개를 전체 data 로 고른 뒤 그 100 개로만 cross-validation 을 하면, 참 오차가 50 % 인 classifier 에서 50 % 보다 낮은 오차 추정값이 나온다 [[5](#ref-5)].
- Data Leakage: Blagus 와 Lusa 는 SMOTE 와 random oversampling 을 cross-validation 전에 적용하면 예측 정확도를 과대 추정할 위험이 undersampling 보다 크다고 보고했다 [[6](#ref-6)].
- Model Selection Bias and Test Set Reuse: Cawley 와 Talbot 은 model selection 기준의 variance 가 크면 selection 이 그 기준에 overfit 하며, 그로 인한 성능 손실이 learning algorithm 사이의 차이만큼 클 수 있다고 보고했다 [[14](#ref-14)].
- Model Selection Bias and Test Set Reuse: Varma 와 Simon 은 cross-validation 으로 tuning 과 오차 추정을 함께 하면 오차를 낮게 추정하고, nested cross-validation 은 독립 test set 에서 얻은 오차에 가까운 추정값을 준다고 보고했다 [[13](#ref-13)].
- Extrapolation Capability: Meyer 와 Pebesma 의 simulation 에서는 training data 의 DI 분포의 0.95 quantile 을 AOA 의 문턱값으로 두었을 때 AOA 안의 예측 오차가 cross-validation RMSE 와 비슷했고, AOA 밖에서는 cross-validation 오차가 성립하지 않았다 [[25](#ref-25)].
- Distribution Shift: Rabanser 등은 shift 검출 방법을 견주어, 사전 학습한 classifier 의 softmax 출력으로 차원을 줄이고 출력마다 KS test 를 한 뒤 Bonferroni 보정으로 합치는 방법이 가장 나았고, 여러 차원을 함께 보는 maximum mean discrepancy (MMD) test 와 training data 와 production data 를 가르는 domain classifier 도 시험했다 [[29](#ref-29)].
- Robustness: Hendrycks 와 Dietterich 는 image classifier 의 robustness 를 일상적인 corruption 을 준 ImageNet-C 와 perturbation 을 준 ImageNet-P 로 평가했고, AlexNet 에서 ResNet 까지 clean data 의 오차에 견준 corruption 오차의 증가분 (relative corruption robustness) 이 거의 바뀌지 않았다고 보고했다 [[28](#ref-28)].
- Performance Uncertainty: Dietterich 는 5×2 cv test 의 Type I error 가 허용 범위 안이고, 몇 번만 돌릴 수 있는 algorithm 에서는 McNemar test 보다 검정력이 조금 높다고 보고했다 [[18](#ref-18)].
- Subgroup Performance: Oakden-Rayner 등은 임상에서 중요한 subset 에서 20 % 넘는 성능 차이를 보고했다 [[19](#ref-19)].
- Predictive Uncertainty and Calibration: Kuleshov 등은 Bayesian model 의 90 % credible interval 이 실제 값을 90 % 담지 못하는 경우를 분위수 recalibration 의 동기로 들었다 [[23](#ref-23)].
- Model Stability: Bouthillier 등은 variation source 를 하나만 바꾸는 추정보다 여러 source 를 함께 randomize 한 추정이 이상적인 추정에 더 가깝고, 그 계산 비용은 51 배 적다고 보였다 [[15](#ref-15)].

## Appendix C. Q&A

### C.1 Why separate the loss of one row from the average loss over all rows?

이 문서의 gap 은 모두 서로 다른 data 의 평균 loss 의 차이이므로, 행 하나의 loss 와 data 하나의 모든 행에 걸친 평균 loss 를 나누어 쓴다.

- 예측한 모든 행의 loss 를 하나로 평균하면 $S_{\mathrm{train}}$, $S_{\mathrm{test}}$, $S'$ 의 행이 한 값에 섞인다. 그러면 식 (1) 의 $L_{\mathrm{train}}$, $L_{\mathrm{test}}$, $L_{\mathrm{deploy}}$ 를 따로 구할 수 없고, train-to-test gap 과 test-to-deploy gap 도 구할 수 없다.
- Performance reliability 는 $S'$ 의 행 묶음 $g$ 하나에 든 행의 평균 loss $L_{S',g}$ 를 쓴다. [Fig 5](#fig-5) 처럼 $L_{S'}$ 하나에는 행 묶음 하나의 큰 loss 가 드러나지 않으므로, 평균을 구하는 행의 범위를 data 마다, 행 묶음마다 정해야 한다.

### C.2 Why use the average loss instead of the total loss?

이 문서는 행 수가 서로 다른 data 의 loss 를 견주므로, 행마다의 loss 를 모두 더한 total loss 대신 평균 loss 를 쓴다.

- Total loss 는 행 수에 평균 loss 를 곱한 값이다. $S_{\mathrm{train}}$, $S_{\mathrm{test}}$, $S'$ 의 행 수가 다르면 식 (1) 의 차이를 total loss 로 구할 때 행 수의 차이가 loss 의 차이에 섞인다.
- $L_D$ 와 $L_{D'}$ 은 분포에서 뽑은 행의 loss 기댓값이어서 행 수가 없으므로, total loss 를 정할 수 없다.
- Data 하나로 model 을 학습할 때는 행 수가 고정되므로, total loss 를 가장 작게 하는 model 과 평균 loss 를 가장 작게 하는 model 이 같다.

### C.3 Is MAPE an average loss?

MAPE (mean absolute percentage error) 는 행 하나의 loss 를 $Y$ 에 대한 예측값의 오차 비율로 잡은 평균 loss 이다. Data $A$ 의 행 수를 $|A|$, $i$ 번째 행의 측정값을 $y_i$, 예측값을 $\hat{y}_i$ 라 하면 MAPE 의 정의는 아래이다.

```math
\mathrm{MAPE} := \frac{1}{|A|} \sum_{i \in A} 100 \frac{|y_i - \hat{y}_i|}{|y_i|} \hspace{19em} (10)
```

- 식 (10) 의 합 안의 $100 |y_i - \hat{y}_i| / |y_i|$ 가 행 하나의 loss 이며, 0 이상이고 $\hat{y}_i$ 가 $y_i$ 에 가까울수록 작으므로 [꼭지 3](#3-notation) 의 loss 정의를 만족한다.
- MAPE 는 그 loss 를 $A$ 의 모든 행에 걸쳐 평균한 값이므로 평균 loss $L_A$ 이다.
- $y_i = 0$ 인 행에서는 0 으로 나누게 되어 그 행의 loss 를 구할 수 없다.

### C.4 Why is RMSE not an average loss?

RMSE (root mean squared error) 는 평균 loss 인 MSE (mean squared error) 에 제곱근을 취한 값이어서, 행마다의 loss 를 평균한 값이 아니다. MSE, RMSE, MAE (mean absolute error) 의 정의는 아래이다.

```math
\mathrm{MSE} := \frac{1}{|A|} \sum_{i \in A} (y_i - \hat{y}_i)^2 \hspace{19em} (11)
```

```math
\mathrm{RMSE} := \sqrt{\mathrm{MSE}} \hspace{19em} (12)
```

```math
\mathrm{MAE} := \frac{1}{|A|} \sum_{i \in A} |y_i - \hat{y}_i| \hspace{19em} (13)
```

- 식 (11) 의 MSE 는 행 하나의 loss 를 squared error 로 잡은 평균 loss 이다.
- 식 (13) 의 MAE 는 행 하나의 loss 를 오차의 절댓값으로 잡은 평균 loss 이다.
- 식 (12) 의 제곱근은 평균의 바깥에 있으므로, 행 하나의 loss 를 어떻게 잡아도 그 평균이 모든 data 에서 RMSE 와 같지 않다. 두 행의 오차가 0 과 2 이면 MSE 는 2, RMSE 는 $\sqrt{2} \approx 1.414$ 이고, MAE 는 1 이다.
- 그러므로 $L_{S'}$ 를 $w_g$ 로 가중한 $L_{S',g}$ 의 합으로 나누는 performance reliability 의 식은 RMSE 로는 성립하지 않는다. 위의 두 행을 행 묶음 하나씩으로 나누면 두 묶음의 RMSE 는 0 과 2, $w_g$ 는 0.5 씩이어서 가중합은 1 이지만, 전체 RMSE 는 1.414 이다.

### C.5 Which of the three validations does this document cover?

이 문서는 validation data 의 확인, train-to-test gap, test-to-deploy gap 의 세 가지를 모두 다루며, validation data 의 확인은 train-to-test gap 에 든다. 제목의 validation 은 Goal 1 에 적은 대로 development 를 마친 model 을 deploy 전에 검증하는 일이고, $S_{\mathrm{valid}}$ 는 그 검증에 쓰는 data 가운데 하나이다. 세 가지가 속하는 gap 과 항은 아래 Table 10 이다.

Table 10. Three validations and the gap each belongs to

| Validation         | Compared Data                                                   | Belongs To         | Terms               | Sections      |
| :----------------: | :-------------------------------------------------------------: | :----------------: | :-----------------: | :-----------: |
| Validation data    | $S_{\mathrm{train}}$, $S_{\mathrm{valid}}$, $S_{\mathrm{test}}$ | train-to-test gap  | EG, TVG, AG, SS, BC | 5, 6, 7, 8, 9 |
| Train-to-test gap  | $S_{\mathrm{train}}$, $S_{\mathrm{test}}$                       | train-to-test gap  | EG, TVG, AG, SS, BC | 5, 6, 7, 8, 9 |
| Test-to-deploy gap | $S_{\mathrm{test}}$, $S'$                                       | test-to-deploy gap | GG, PR, DG          | 10, 11, 12    |

식 (3) 의 다섯 항은 모두 $S_{\mathrm{valid}}$ 의 평균 loss 를 쓴다. EG, SS, BC 는 $S_{\mathrm{valid}}$ 에서 점수를 재고, TVG 는 $S_{\mathrm{valid}}$ 를 $S_{\mathrm{train}}$ 과, AG 는 $S_{\mathrm{valid}}$ 를 $S_{\mathrm{test}}$ 와 견준다. 그러므로 validation data 의 확인은 train-to-test gap 과 같은 다섯 항으로 이루어지고, test-to-deploy gap 의 세 항 GG, PR, DG 는 $S_{\mathrm{valid}}$ 를 쓰지 않는다.
