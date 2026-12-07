# Model Validation Considerations
Version 1 | Created: 2026-12-06 | Updated: 2026-12-06 21:56 CST

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Taxonomy and its Hierarchy](#3-taxonomy-and-its-hierarchy)
    - [3.1 Comparison](#31-comparison)
- [4. Data Leakage](#4-data-leakage)
- [5. Sampling](#5-sampling)
- [6. Overfitting](#6-overfitting)
- [7. Extrapolation Capability](#7-extrapolation-capability)
- [8. Additional Considerations](#8-additional-considerations)
    - [8.1 Distribution Shift](#81-distribution-shift)
    - [8.2 Calibration](#82-calibration)
    - [8.3 Subgroup Performance](#83-subgroup-performance)
    - [8.4 Uncertainty of the Estimate](#84-uncertainty-of-the-estimate)
    - [8.5 Test Set Reuse](#85-test-set-reuse)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)

## 1. Purpose

**Problem Statement**:<br>
Validation 점수가 deploy 뒤 성능보다 높게 나오거나, 점수 하나로는 deploy 뒤에 model 이 실패할 입력을 미리 가릴 수 없다.

**Goal**:

1. Validation 점수를 부풀리거나 대표성을 잃게 하는 원인을 Data Leakage, Sampling, Overfitting, Extrapolation Capability 의 네 가지로 나누고, 원인마다 확인 절차와 설정값을 정한다.
2. 점 예측 오차 밖에서 확인할 항목으로 distribution shift, calibration, subgroup 성능, 성능 추정값의 불확실성, test set 재사용을 더하고, 항목마다 확인 절차를 정한다.

**Non-Goal**:

- 시계열 data 에만 해당하는 check (stationarity, look-ahead bias 의 세부 절차) 는 다루지 않는다.
- Model family 별 algorithm 선택과 hyperparameter 값은 다루지 않는다.
- Check 에서 문제가 드러난 뒤의 retraining 절차는 다루지 않는다.

## 2. Summary

- Validation 점수는 evaluation data 가 학습에 쓰지 않은 정보이고, deploy 뒤 입력과 같은 분포에서 나오며, model 을 고르는 데 쓰이지 않았을 때만 deploy 뒤 성능의 추정값이다.
- Data Leakage 와 Sampling 은 split 과 preprocessing 에서 이 조건을 깨며, data 를 쓰는 모든 단계를 training fold 로만 fit 하고 split 을 data 의 class, group, 시간 구조에 맞추어 막는다.
- Overfitting 은 model parameter 와 model selection 의 두 층에서 일어나며, nested cross-validation 으로 hyperparameter tuning 과 성능 추정을 서로 다른 data 에서 하여 확인한다.
- Extrapolation Capability 는 training 입력 범위 밖에서의 오차이며, predictor space 에서 묶은 block 을 통째로 hold out 하는 split 과 area of applicability (AOA) 로 확인한다.
- 점 예측 오차 밖에서는 distribution shift, calibration, subgroup 별 성능, 성능 추정값의 불확실성, test set 재사용을 더 확인한다.

## 3. Taxonomy and its Hierarchy

Validation 에서 고려할 것은 서로 독립인 두 축으로 갈린다. 첫째 축은 training data 와 evaluation data 의 관계가 어떻게 어긋나 점수를 부풀리는가이고, 둘째 축은 점 예측 오차 밖에서 무엇을 더 재는가이다. 두 축과 축마다의 값은 아래 [Fig 1](#fig-1) 이다.

```text
Model Validation Considerations
|
+-- Axis 1: How the train-evaluation relation inflates the score
|     +-- Information flow ....... Data Leakage
|     +-- Split structure ........ Sampling
|     +-- Selection pressure ..... Overfitting (parameters, model selection)
|     +-- Input coverage ......... Extrapolation Capability
|
+-- Axis 2: What is measured beyond the point error
      +-- Input distribution over time ...... Distribution Shift
      +-- Quality of predicted probability .. Calibration
      +-- Error per subgroup ................ Subgroup Performance
      +-- Spread of the score ............... Uncertainty of the Estimate
      +-- Freshness of the test set ......... Test Set Reuse
```

<a id="fig-1"></a>
Fig 1. Two independent axes of model validation considerations

Axis 1 의 네 값은 점수가 deploy 뒤 성능보다 높게 나오는 경로이고, Axis 2 의 다섯 값은 점수 하나에 들어 있지 않은 정보이다.

Split 방법은 가정을 하나씩 버리며 아래로 내려가는 계층을 이룬다. 그 계층은 아래 [Fig 2](#fig-2) 이다.

```text
Random K-Fold ....................... assumes i.i.d. rows and test inputs inside the training range
  |  drops: independence between rows
  v
Stratified / Group K-Fold ........... keeps the class ratio, keeps each group inside one fold
  |  drops: exchangeability along time or space
  v
Time-Series Split / Block CV ........ trains on past or other blocks, predicts the held-out block
  |  drops: test inputs inside the training range
  v
Predictor-Space Block CV + AOA ...... holds out regions of predictor space, flags inputs outside the AOA
  |  drops: same input distribution after deployment
  v
Shift Monitoring .................... tests production inputs against training inputs
```

<a id="fig-2"></a>
Fig 2. Hierarchy of split methods by the assumption each level drops

한 단계 내려갈 때마다 split 이 확인하는 범위는 넓어지고, 오차 추정값은 interpolation 오차보다 커진다. Roberts 등은 공간, 시간, group 으로 block 을 나누면 extrapolation 이 섞여 interpolation 오차를 실제보다 높게 추정한다고 보고했다 [[1](#ref-1)]. 그러므로 단계는 deploy 뒤 입력이 training 입력과 어떤 관계인지에 맞추어 고른다.

### 3.1 Comparison

아홉 항목을 막는 실패와 확인 방법으로 견주면 아래 Table 1 이다.

Table 1. Failure, check, and setting of each consideration

| Consideration                   | Failure it prevents                            | Check                                             | Setting                                                  |
| :-----------------------------: | :--------------------------------------------: | :-----------------------------------------------: | :------------------------------------------------------: |
| 4. Data Leakage                 | evaluation 정보가 training 에 들어감           | 모든 data 의존 단계를 fold 안에서 fit             | `Pipeline` 을 `cross_val_score` 에 넣음                  |
| 5. Sampling                     | split 이 data 구조와 어긋남                    | class, group, 시간 구조에 맞춘 split              | `StratifiedKFold`,<br>`GroupKFold`,<br>`TimeSeriesSplit` |
| 6. Overfitting                  | parameter 와 model selection 이 data 에 맞춰짐 | training 과 validation 오차의 차이, nested CV     | inner loop 에서 tuning, outer loop 에서 추정             |
| 7. Extrapolation Capability     | training 범위 밖 입력의 오차를 모름            | predictor-space block CV, AOA                     | training DI 의 0.95 quantile 을 문턱값으로 씀            |
| 8.1 Distribution Shift          | deploy 뒤 입력 분포가 바뀜                     | training 입력과 production 입력의 two-sample test | feature 별 KS test 와 Bonferroni 보정                    |
| 8.2 Calibration                 | 예측 확률이 실제 빈도와 다름                   | reliability diagram, ECE                          | temperature scaling, Platt scaling, isotonic regression  |
| 8.3 Subgroup Performance        | 평균 점수가 subgroup 의 실패를 가림            | subgroup 별 지표                                  | subgroup 열을 정해 지표를 나누어 계산                    |
| 8.4 Uncertainty of the Estimate | 점수 차이가 우연인지 모름                      | 신뢰구간, 통계 검정                               | nested CV 신뢰구간, 5×2 cv test                          |
| 8.5 Test Set Reuse              | test set 이 선택에 쓰여 점수가 낙관적          | test set 은 마지막에 한 번만 씀                   | 새로 모은 test set 으로 다시 확인                        |

Data Leakage 와 Sampling 이 Table 1 의 맨 위에 있다. 두 항목이 어긋난 채 얻은 점수는 그 아래 항목을 모두 통과해도 deploy 뒤에 재현되지 않는다.

## 4. Data Leakage

Data leakage 는 예측 시점에 정당하게 쓸 수 없는 target 정보가 학습에 들어가는 것이며 [[2](#ref-2)], 확인은 data 를 쓰는 모든 단계를 training fold 로만 fit 하는지 보는 것이다. Kapoor 와 Narayanan 은 17 개 분야 294 편의 논문에서 leakage 를 찾았고, leakage 를 고친 뒤 civil war 예측에서 복잡한 ML model 이 logistic regression 보다 낫다는 결과가 사라졌다고 보고했다 [[3](#ref-3)].

- **가정**: 예측 시점에 model 이 받는 입력은 training 에 쓴 feature 와 같은 시점, 같은 경로로 얻는다.
- **설정값**: Scaler, imputer, PCA, feature selection 을 모두 `Pipeline` 의 단계로 두고, 그 `Pipeline` 을 `cross_val_score` 나 `GridSearchCV` 에 넣는다 [[4](#ref-4)]. Oversampling 은 fold 마다 training fold 에만 적용한다.
- **깨지는 조건**: 전체 data 로 fit 한 변환, target 에서 만든 feature, training 과 test 에 함께 든 중복 행, 예측 시점에 아직 없는 값.
- **만나는 자리**: Preprocessing 과 feature engineering 단계.

Feature selection 을 cross-validation 밖에서 하면 오차를 실제보다 낮게 추정한다. Hastie 등의 예에서는 class 와 무관한 predictor 5000 개 가운데 class 와 상관이 큰 100 개를 전체 data 로 고른 뒤 그 100 개로만 cross-validation 을 하면, 참 오차가 50 % 인 classifier 에서 50 % 보다 낮은 오차 추정값이 나온다 [[5](#ref-5)]. Oversampling 도 같다. Blagus 와 Lusa 는 SMOTE 와 random oversampling 을 cross-validation 전에 적용하면 예측 정확도를 과대 추정할 위험이 undersampling 보다 크다고 보고했다 [[6](#ref-6)].

Leakage 를 찾는 절차는 셋이다.

1. Feature importance 를 계산해, importance 순위가 높은 feature 부터 차례로 예측 시점에 얻을 수 있는 값인지 확인한다.
2. Training set 과 test set 사이의 중복 행과, 같은 개체 (환자, wafer, 장비) 에서 나온 행이 양쪽에 함께 있는지 확인한다.
3. Feature 마다 값이 조회 가능해지는 시점과 model 이 호출되는 시점을 견준다.

Kapoor 와 Narayanan 은 이 확인을 model info sheet 라는 양식으로 문서에 남기게 했다 [[3](#ref-3)].

## 5. Sampling

Sampling 의 확인은 split 이 data 의 생성 구조와 맞는지 보는 것이다. Random split 은 행이 독립이고 같은 분포에서 나왔다는 i.i.d. 가정을 두며, 행이 group 이나 시간으로 묶이면 이 가정이 깨진다 [[4](#ref-4)].

- **가정**: 각 fold 의 evaluation data 는 deploy 뒤 model 이 받을 입력과 같은 구조로 뽑힌다.
- **설정값**: 구조에 따라 아래 Table 2 의 split 을 쓴다.
- **깨지는 조건**: 드문 class 가 어느 fold 에 하나도 없음, 한 group 의 행이 training fold 와 evaluation fold 에 나뉨, 미래 행으로 학습하고 과거 행을 예측함.
- **만나는 자리**: Data split 단계.

Table 2. Split method for each data structure

| Data structure              | Split                  | Reason                                   |
| :-------------------------: | :--------------------: | :--------------------------------------: |
| 드문 class 가 있는 분류     | `StratifiedKFold`      | fold 마다 전체 data 의 class 비율을 유지 |
| 같은 group 의 행이 여럿     | `GroupKFold`           | 한 group 의 행을 한 fold 에만 둠         |
| group 과 드문 class 가 함께 | `StratifiedGroupKFold` | group 을 유지하면서 class 비율을 맞춤    |
| group 이 몇 개뿐임          | `LeaveOneGroupOut`     | group 하나를 통째로 hold out             |
| 시간 순서가 있음            | `TimeSeriesSplit`      | 과거로 학습하고 미래를 예측              |
| 공간, 계층 구조가 있음      | block cross-validation | block 을 통째로 hold out                 |

`StratifiedKFold`, `GroupKFold`, `StratifiedGroupKFold`, `LeaveOneGroupOut`, `TimeSeriesSplit` 은 scikit-learn 이 주는 split 이다 [[4](#ref-4)]. Kohavi 는 C4.5 와 Naive Bayes 를 실제 data set 에 50 만 회 넘게 돌려, 시험한 data set 에서 model selection 에는 stratified 10-fold cross-validation 이 가장 낫다고 보고했다 [[7](#ref-7)]. Roberts 등은 시간, 공간, 계층, 계통 구조가 있는 data 에서 random cross-validation 이 예측 오차를 낮게 추정하며, residual 에 상관이 보이지 않아도 의존 구조가 있으면 block cross-validation 을 쓰라고 권했다 [[1](#ref-1)].

시간 순서가 있는 data 에도 K-fold 를 쓸 수 있는 경우가 하나 있다. Bergmeir 등은 순수한 autoregressive model 의 error 가 서로 상관이 없으면 K-fold cross-validation 이 유효하다고 보였다 [[8](#ref-8)]. Error 의 상관 여부는 residual 의 autocorrelation 으로 확인한다.

## 6. Overfitting

Overfitting 의 확인은 model parameter 와 model selection 의 두 층에서 따로 한다. Parameter 층의 overfitting 은 training 오차와 validation 오차의 차이로 드러나고, model selection 층의 overfitting 은 validation 점수 자체에 들어 있어 그 차이로 드러나지 않는다.

- **가정**: Hyperparameter 를 고르는 data 와 성능을 추정하는 data 가 서로 다르다.
- **설정값**: Nested cross-validation 을 쓴다. Inner loop 의 K-fold 로 hyperparameter 를 고르고, outer loop 의 K-fold 로 그 선택 과정 전체의 성능을 추정한다. scikit-learn 에서는 `GridSearchCV` 를 `cross_val_score` 에 넣어 구현한다.
- **깨지는 조건**: 같은 cross-validation 점수로 hyperparameter 를 고르고 그 점수를 성능으로 보고함, 후보 model 수가 많고 data 가 적음.
- **만나는 자리**: Training 과 model selection 단계.

Cawley 와 Talbot 은 model selection 기준의 variance 가 크면 selection 이 그 기준에 overfit 하며, 그로 인한 성능 손실이 learning algorithm 사이의 차이만큼 클 수 있다고 보고했다 [[9](#ref-9)]. Varma 와 Simon 은 cross-validation 으로 tuning 과 오차 추정을 함께 하면 오차를 낮게 추정하고, nested cross-validation 은 독립 test set 에서 얻은 오차에 가까운 추정값을 준다고 보고했다 [[10](#ref-10)].

Parameter 층의 확인은 learning curve 로 한다. Training data 의 크기를 늘려 가며 training 오차와 validation 오차를 함께 그리고, 두 곡선의 차이가 data 가 늘어도 줄지 않으면 parameter 층의 overfitting 이다.

## 7. Extrapolation Capability

Extrapolation capability 의 확인은 training 입력 범위 밖의 입력에서 오차를 재고, 새 입력이 그 범위 안에 있는지를 예측마다 판정하는 것이다. Random split 의 evaluation data 는 training data 와 같은 범위에서 뽑히므로, 그 점수는 interpolation 오차일 뿐 범위 밖 오차가 아니다.

- **가정**: Deploy 뒤 입력이 training 입력의 범위 안에 있으면 cross-validation 오차가 그 입력에도 성립한다.
- **설정값**: Area of applicability (AOA) 의 문턱값을 training data 의 dissimilarity index (DI) 의 0.95 quantile 로 둔다 [[11](#ref-11)].
- **깨지는 조건**: 새 공정 조건, 새 장비, training 에 없던 값의 조합.
- **만나는 자리**: Evaluation 단계와 deploy 뒤 예측마다.

범위 밖 오차는 predictor space 에서 block 을 나누어 잰다. Roberts 등은 extrapolation 이 목적이면 predictor space 에서 block 을 나눈 cross-validation 이 더 나은 오차 추정값을 준다고 보고했다 [[1](#ref-1)]. 절차는 셋이다.

1. Predictor 를 표준화한 뒤 clustering 으로 행을 block 으로 묶는다.
2. Block 번호를 `groups` 로 두고 `GroupKFold` 로 block 을 통째로 hold out 한다.
3. 이 점수를 random K-fold 점수와 견주어, 두 점수의 차이를 범위 밖 입력에서의 성능 저하로 읽는다.

새 입력이 범위 안에 있는지는 AOA 로 판정한다. Meyer 와 Pebesma 의 DI 는 새 입력에서 가장 가까운 training 행까지의 거리를 predictor space 에서 잰 값이며, predictor 마다 model 의 importance 로 가중한다 [[11](#ref-11)]. 문턱값은 cross-validation 방식대로 계산한 training data 의 DI 로 정하며, 0.95 quantile 을 문턱값으로 두었을 때 AOA 안의 예측 오차가 cross-validation RMSE 와 비슷했고 AOA 밖에서는 cross-validation 오차가 성립하지 않았다 [[11](#ref-11)]. 이 방법은 R package CAST 에 있다.

Tree 기반 regression model 은 leaf 의 예측값이 그 leaf 에 든 training target 의 평균이므로, 예측값이 training target 의 최솟값과 최댓값 사이를 벗어나지 않는다. Target 이 training 범위 밖으로 갈 입력에서는 tree 기반 model 의 오차가 커지므로, 이 경우에는 predictor-space block cross-validation 에서 linear model 과 오차를 견준다.

## 8. Additional Considerations

Axis 2 의 다섯 항목은 점 예측 오차 하나에 들어 있지 않은 정보를 확인한다. 각 항목은 deploy 뒤 입력 분포, 예측 확률, subgroup, 점수의 퍼짐, test set 의 사용 이력을 본다.

### 8.1 Distribution Shift

Distribution shift 의 확인은 deploy 뒤 입력 분포가 training 입력 분포와 같은지를 two-sample test 로 검정하는 것이다. Dataset shift 는 training 과 test 의 joint distribution 이 다른 경우이며, 입력 분포만 바뀌는 covariate shift 와 class 비율만 바뀌는 prior probability shift 가 그 갈래이다 [[12](#ref-12)].

- **가정**: Production 입력을 label 없이 모을 수 있다.
- **설정값**: Feature 마다 Kolmogorov-Smirnov (KS) test 를 하고, feature 수로 Bonferroni 보정을 한다.
- **깨지는 조건**: 공정 변경, 장비 교체, 계측 방법 변경, 시장 변화.
- **만나는 자리**: Deploy 뒤 monitoring 단계.

Rabanser 등은 shift 검출 방법을 견주어, 사전 학습한 classifier 의 softmax 출력으로 차원을 줄이고 출력마다 KS test 를 한 뒤 Bonferroni 보정으로 합치는 방법이 가장 나았고, training data 와 production data 를 가르는 domain classifier 는 shift 의 성격을 파악하는 데 쓸모가 있다고 보고했다 [[13](#ref-13)].

### 8.2 Calibration

Calibration 의 확인은 model 이 내놓은 확률이 실제 빈도와 같은지를 reliability diagram 과 expected calibration error (ECE) 로 보는 것이다. ECE 는 예측 확률을 M 개의 같은 폭 구간으로 나누고, 구간마다 정확도와 평균 확률의 차이를 구간에 든 표본 수로 가중해 더한 값이다 [[14](#ref-14)].

- **가정**: 예측 확률을 threshold 판정, 위험 계산, ensemble weight 에 그대로 쓴다.
- **설정값**: Calibration map 은 training 에 쓰지 않은 data 로 fit 한다. scikit-learn 의 `CalibratedClassifierCV` 가 cross-validation 으로 이를 구현한다.
- **깨지는 조건**: 깊은 neural network, boosting, SVM 처럼 확률이 한쪽으로 치우치는 model.
- **만나는 자리**: Evaluation 단계.

Guo 등은 최근 neural network 가 10 년 전 network 보다 calibration 이 나쁘고, parameter 하나인 temperature scaling 이 대부분의 data set 에서 이를 바로잡는다고 보고했다 [[14](#ref-14)]. Niculescu-Mizil 과 Caruana 는 열 가지 learning method 의 확률을 Platt scaling 과 isotonic regression 으로 보정해 견주었다 [[15](#ref-15)].

### 8.3 Subgroup Performance

Subgroup 성능의 확인은 지표를 subgroup 마다 나누어 계산하는 것이다. 전체 평균 점수는 표본이 적은 subgroup 의 실패를 가린다.

- **가정**: Subgroup 을 가르는 열 (장비, 공정 단계, 제품, 인구 집단) 을 evaluation data 에 남긴다.
- **설정값**: Subgroup 열마다 같은 지표를 계산하고, subgroup 의 표본 수를 함께 보고한다.
- **깨지는 조건**: Label 이 subgroup 을 구별하지 않음, subgroup 표본 수가 적음.
- **만나는 자리**: Evaluation 단계와 보고서.

Oakden-Rayner 등은 label 이 구별하지 않는 subset 에서 model 이 실패하는 현상을 hidden stratification 이라 부르고, 임상에서 중요한 subset 에서 20 % 넘는 성능 차이를 보고했다 [[16](#ref-16)]. Mitchell 등은 model card 에서 평가 결과를 집단, 영역 조건, 그 교차 조합으로 나누어 보고하게 했다 [[17](#ref-17)].

### 8.4 Uncertainty of the Estimate

성능 추정값의 불확실성 확인은 점수에 신뢰구간을 두고, 두 model 의 점수 차이를 통계 검정으로 가리는 것이다. 점수 하나만 보면 두 model 의 차이가 data 분할에서 생긴 우연인지 가릴 수 없다.

- **가정**: 같은 split 에서 두 model 을 학습하고 평가한다.
- **설정값**: 신뢰구간은 nested cross-validation 으로 구한다. 두 classifier 를 견줄 때는 2-fold cross-validation 을 다섯 번 반복하는 5×2 cv paired t test 를 쓴다.
- **깨지는 조건**: Fold 의 점수를 독립 표본으로 보고 표준오차를 계산함.
- **만나는 자리**: Model selection 과 보고서.

Bates 등은 cross-validation 이 지금 가진 data 로 학습한 model 의 오차가 아니라 같은 모집단의 다른 training set 으로 학습한 model 의 평균 오차를 추정하며, 흔히 쓰는 신뢰구간은 variance 를 작게 추정해 coverage 가 목표보다 낮고 nested cross-validation 이 목표에 가까운 coverage 를 준다고 보였다 [[18](#ref-18)]. Dietterich 는 5×2 cv test 의 Type I error 가 허용 범위 안이고, 몇 번만 돌릴 수 있는 algorithm 에서는 McNemar test 보다 검정력이 조금 높다고 보고했다 [[19](#ref-19)].

### 8.5 Test Set Reuse

Test set 재사용의 확인은 test set 을 model 을 고르는 데 쓰지 않았는지와, 같은 과정으로 새로 모은 test set 에서도 점수가 유지되는지를 보는 것이다. Test set 점수를 보고 model 을 고치면 test set 이 validation set 이 되어 점수가 낙관적이 된다.

- **가정**: Test set 은 model 과 hyperparameter 를 모두 정한 뒤에 한 번만 쓴다.
- **설정값**: Test set 을 쓴 횟수와 그 뒤에 바꾼 내용을 기록한다. Deploy 전에 새로 모은 data 로 다시 평가한다.
- **깨지는 조건**: Test 점수를 보고 feature, model, threshold 를 바꿈.
- **만나는 자리**: 최종 평가 단계.

Recht 등은 CIFAR-10 과 ImageNet 의 test set 을 원래 수집 과정대로 다시 만들어, ImageNet 에서 정확도가 11 % 에서 14 % 떨어지고 model 의 순위는 유지되었다고 보고했다 [[20](#ref-20)]. 그들은 이 하락의 원인을 test set 에 대한 adaptive overfitting 보다 새 test set 의 조금 더 어려운 image 에서 model 이 일반화하지 못한 것으로 보았다. 그러므로 새로 모은 test set 의 점수 하락은 test set 재사용과 분포 차이를 함께 확인해야 원인을 가릴 수 있다.

## References

<a id="ref-1"></a>
[1] Roberts, D. R., et al. (2017). [Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure](https://doi.org/10.1111/ecog.02881). *Ecography*, 40(8), 913–929.<br>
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
[7] Kohavi, R. (1995). [A study of cross-validation and bootstrap for accuracy estimation and model selection](https://www.ijcai.org/Proceedings/95-2/Papers/016.pdf). *Proceedings of the 14th International Joint Conference on Artificial Intelligence*, 1137–1144.<br>
<a id="ref-8"></a>
[8] Bergmeir, C., Hyndman, R. J., & Koo, B. (2018). [A note on the validity of cross-validation for evaluating autoregressive time series prediction](https://doi.org/10.1016/j.csda.2017.11.003). *Computational Statistics & Data Analysis*, 120, 70–83.<br>
<a id="ref-9"></a>
[9] Cawley, G. C., & Talbot, N. L. C. (2010). [On over-fitting in model selection and subsequent selection bias in performance evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). *Journal of Machine Learning Research*, 11, 2079–2107.<br>
<a id="ref-10"></a>
[10] Varma, S., & Simon, R. (2006). [Bias in error estimation when using cross-validation for model selection](https://doi.org/10.1186/1471-2105-7-91). *BMC Bioinformatics*, 7, 91.<br>
<a id="ref-11"></a>
[11] Meyer, H., & Pebesma, E. (2021). [Predicting into unknown space? Estimating the area of applicability of spatial prediction models](https://doi.org/10.1111/2041-210X.13650). *Methods in Ecology and Evolution*, 12, 1620–1633.<br>
<a id="ref-12"></a>
[12] Quiñonero-Candela, J., Sugiyama, M., Schwaighofer, A., & Lawrence, N. D. (Eds.). (2009). [Dataset Shift in Machine Learning](https://mitpress.mit.edu/9780262170055/dataset-shift-in-machine-learning/). MIT Press. ISBN 978-0-262-17005-5.<br>
<a id="ref-13"></a>
[13] Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). [Failing loudly: An empirical study of methods for detecting dataset shift](https://arxiv.org/abs/1810.11953). *Advances in Neural Information Processing Systems*, 32.<br>
<a id="ref-14"></a>
[14] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). [On calibration of modern neural networks](https://arxiv.org/abs/1706.04599). *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70.<br>
<a id="ref-15"></a>
[15] Niculescu-Mizil, A., & Caruana, R. (2005). [Predicting good probabilities with supervised learning](https://doi.org/10.1145/1102351.1102430). *Proceedings of the 22nd International Conference on Machine Learning*, 625–632.<br>
<a id="ref-16"></a>
[16] Oakden-Rayner, L., Dunnmon, J., Carneiro, G., & Ré, C. (2020). [Hidden stratification causes clinically meaningful failures in machine learning for medical imaging](https://doi.org/10.1145/3368555.3384468). *Proceedings of the ACM Conference on Health, Inference, and Learning*.<br>
<a id="ref-17"></a>
[17] Mitchell, M., et al. (2019). [Model cards for model reporting](https://doi.org/10.1145/3287560.3287596). *Proceedings of the Conference on Fairness, Accountability, and Transparency*.<br>
<a id="ref-18"></a>
[18] Bates, S., Hastie, T., & Tibshirani, R. (2024). [Cross-validation: What does it estimate and how well does it do it?](https://doi.org/10.1080/01621459.2023.2197686) *Journal of the American Statistical Association*, 119(546), 1434–1445.<br>
<a id="ref-19"></a>
[19] Dietterich, T. G. (1998). [Approximate statistical tests for comparing supervised classification learning algorithms](https://doi.org/10.1162/089976698300017197). *Neural Computation*, 10(7), 1895–1923.<br>
<a id="ref-20"></a>
[20] Recht, B., Roelofs, R., Schmidt, L., & Shankar, V. (2019). [Do ImageNet classifiers generalize to ImageNet?](https://arxiv.org/abs/1902.10811) *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97, 5389–5400.

---

## Appendix A. Terminology

- **area of applicability (AOA)**: Model 의 cross-validation 오차가 성립하는 predictor space 의 영역.
- **block cross-validation**: 서로 의존하는 행을 block 으로 묶고 block 을 통째로 hold out 하는 cross-validation.
- **Bonferroni 보정**: 검정을 m 번 할 때 유의수준을 m 으로 나누어 쓰는 보정.
- **covariate shift**: 입력과 target 의 관계는 그대로인 채 입력 분포만 바뀌는 현상.
- **data leakage**: 예측 시점에 정당하게 쓸 수 없는 target 정보가 학습에 들어가는 것.
- **dataset shift**: Training data 와 test data 의 입력과 target 의 joint distribution 이 다른 현상.
- **dissimilarity index (DI)**: 새 입력에서 가장 가까운 training 행까지의 거리를, predictor 마다 importance 로 가중한 predictor space 에서 잰 값.
- **expected calibration error (ECE)**: 예측 확률 구간마다 정확도와 평균 확률의 차이를 표본 수로 가중해 더한 값.
- **extrapolation**: Training 입력 범위 밖의 입력에 대한 예측.
- **hidden stratification**: Label 이 구별하지 않는 subset 에서 model 의 성능이 낮은 현상.
- **i.i.d.**: 모든 행이 서로 독립이고 같은 분포에서 나왔다는 가정.
- **interpolation**: Training 입력 범위 안의 입력에 대한 예측.
- **isotonic regression**: 예측 점수를 단조 증가 함수로 확률에 대응시키는 calibration 방법.
- **learning curve**: Training data 크기에 따른 training 오차와 validation 오차의 곡선.
- **model card**: 학습한 model 의 용도와 평가 절차와 subgroup 별 성능을 적은 문서.
- **nested cross-validation**: Inner loop 에서 hyperparameter 를 고르고 outer loop 에서 그 선택 과정 전체의 성능을 추정하는 cross-validation.
- **Platt scaling**: 예측 점수에 logistic regression 을 fit 하여 확률로 바꾸는 calibration 방법.
- **prior probability shift**: 각 class 안의 입력 분포는 그대로인 채 class 비율만 바뀌는 현상.
- **reliability diagram**: 예측 확률 구간마다 평균 확률과 실제 빈도를 견준 그림.
- **temperature scaling**: Softmax 앞의 logit 을 scalar 하나로 나누어 확률을 보정하는 방법.
- **two-sample test**: 두 표본이 같은 분포에서 나왔는지 검정하는 방법.
