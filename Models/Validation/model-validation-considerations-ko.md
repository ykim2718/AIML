# Model Validation Considerations
Version 10 | Created: 2026-12-06 | Updated: 2026-12-07 06:12 CST

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Taxonomy and its Hierarchy](#3-taxonomy-and-its-hierarchy)
    - [3.1 Comparison](#31-comparison)
- [4. Evaluation Integrity](#4-evaluation-integrity)
    - [4.1 Data Leakage](#41-data-leakage)
    - [4.2 Sampling and Split Design](#42-sampling-and-split-design)
    - [4.3 Model Selection Bias and Test Set Reuse](#43-model-selection-bias-and-test-set-reuse)
    - [4.4 Baseline Comparison](#44-baseline-comparison)
    - [4.5 Time-Series Checks](#45-time-series-checks)
- [5. Generalization Capability](#5-generalization-capability)
    - [5.1 Overfitting and Underfitting](#51-overfitting-and-underfitting)
    - [5.2 Extrapolation Capability](#52-extrapolation-capability)
    - [5.3 Distribution Shift](#53-distribution-shift)
    - [5.4 Robustness](#54-robustness)
- [6. Performance Reliability](#6-performance-reliability)
    - [6.1 Subgroup Performance](#61-subgroup-performance)
    - [6.2 Residual Analysis](#62-residual-analysis)
    - [6.3 Model Stability](#63-model-stability)
    - [6.4 Performance Uncertainty](#64-performance-uncertainty)
    - [6.5 Predictive Uncertainty and Calibration](#65-predictive-uncertainty-and-calibration)
- [7. Validation Checklist](#7-validation-checklist)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
- [Appendix B. Manufacturing Application](#appendix-b-manufacturing-application)

## 1. Purpose

**Problem Statement**:<br>
Model 개발 뒤 deploy 전에 model 을 검증하는 항목과 절차가 체계적으로 정해져 있지 않다.

**Goal**:

1. 개발을 마친 model 을 deploy 전에 확인할 검증 항목을 평가 절차 (Evaluation Integrity), 관측하지 않은 data 에서의 예측 (Generalization Capability), 점수와 예측의 신뢰도 (Performance Reliability) 의 세 범주로 나누어 정한다.
2. 항목마다 가정, 설정값, 깨지는 조건, 만나는 자리를 같은 형식으로 적어, 확인 절차를 그대로 따라 할 수 있게 한다.
    - 시계열 data 에만 해당하는 check (stationarity, look-ahead bias 의 세부 절차) 도 같은 형식으로 다룬다.
3. 항목마다 합격 기준을 평가 전에 정하고 측정값과 판정을 기록하는 checklist 양식을 정해, deploy 여부를 그 기록으로 판정하게 한다.

**Non-Goal**:

- Model family 별 algorithm 선택과 hyperparameter 값은 다루지 않는다.
- 평가 지표가 과제에 맞는지 (metric suitability) 는 다루지 않는다.
- 예측값이 물리 제약을 지키는지 (physical consistency) 는 다루지 않는다.
- 합격 기준의 값은 과제마다 다르므로 정하지 않는다.
- Check 에서 문제가 드러난 뒤의 retraining 절차는 다루지 않는다.

## 2. Summary

- Validation 점수는 evaluation data 가 학습과 model 선택에 쓰이지 않았고 split 이 data 의 class, group, 시간 구조를 따를 때 deploy 뒤 성능의 추정값이 되며, 이 조건은 data leakage, sampling and split design, model selection bias and test set reuse, baseline comparison, time-series checks 의 다섯 항목으로 확인한다.
- Generalization Capability 는 learning curve 와 validation curve, predictor-space block cross-validation 과 area of applicability (AOA), shift 종류별 검정, corruption 을 준 입력의 평가로 확인한다.
- Performance Reliability 는 subgroup 별 지표, residual 분석, random seed 와 split 을 바꾼 반복, 성능 추정값의 신뢰구간, calibration 과 prediction interval 의 coverage 로 확인한다.
- Performance uncertainty 는 점수 하나의 퍼짐이고 predictive uncertainty 는 예측 하나의 퍼짐이어서, 앞의 것은 신뢰구간과 통계 검정으로, 뒤의 것은 prediction interval 과 coverage 로 확인한다.
- 항목마다 합격 기준은 과제 요구사항으로 평가 전에 정하고, Validation Checklist 에 측정값과 판정을 기록한다.

## 3. Taxonomy and its Hierarchy

Validation 에서 고려할 항목은 Evaluation Integrity, Generalization Capability, Performance Reliability 의 세 범주로 나뉜다. 범주와 범주마다의 항목은 아래 [Fig 1](#fig-1) 이다.

<img src="model-validation-considerations-ko_fig/fig1-categories.svg" width="700" style="max-width: 100%;" alt="Fig 1">

<a id="fig-1"></a>
Fig 1. Categories and items of model validation considerations

범주마다 답하는 핵심 질문은 아래 Table 1 이다.

Table 1. Key question of each category

| Category                  | Key question                             |
| :-----------------------: | :--------------------------------------: |
| Evaluation Integrity      | 평가 절차가 올바른가?                    |
| Generalization Capability | 관측하지 않은 data 에서도 예측이 되는가? |
| Performance Reliability   | 예측 성능을 믿을 수 있는가?              |

Evaluation Integrity 의 다섯 항목이 어긋나면 점수 자체가 deploy 뒤 성능의 추정값이 아니므로, Generalization Capability 와 Performance Reliability 의 항목은 Evaluation Integrity 를 통과한 split 과 점수 위에서 확인한다.

Validation split 은 data 구조와 deploy 뒤 입력에 따라 아래 [Fig 2](#fig-2) 처럼 고른다.

<img src="model-validation-considerations-ko_fig/fig2-split-design.svg" width="700" style="max-width: 100%;" alt="Fig 2">

<a id="fig-2"></a>
Fig 2. Selection of the validation split by data structure

왼쪽은 data 구조나 deploy 뒤 입력의 조건이고, 오른쪽은 그 조건에서 쓰는 split 이다. 조건이 여럿이면 split 을 함께 쓰며, group 과 class imbalance 가 함께 있으면 `StratifiedGroupKFold` 를 쓰는 것이 그 예이다.

### 3.1 Comparison

열네 항목을 막는 실패와 확인 방법으로 견주면 아래 Table 2 이다.

Table 2. Failure mode, validation method, and validation configuration of each consideration

| Consideration                               | Failure Mode                                                  | Validation Method                                 | Validation Configuration                                             |
| :-----------------------------------------: | :-----------------------------------------------------------: | :-----------------------------------------------: | :------------------------------------------------------------------: |
| 4.1 Data Leakage                            | 예측 시점에 쓸 수 없는 정보가 training 에 들어감              | fold 안에서만 fit 하는지, feature 의 조회 시점    | `Pipeline` 을 `cross_val_score` 에 넣음                              |
| 4.2 Sampling and Split Design               | split 이 data 구조와 어긋남                                   | class, group, 시간 구조에 맞춘 split              | `StratifiedKFold`,<br>`GroupKFold`,<br>`TimeSeriesSplit`             |
| 4.3 Model Selection Bias and Test Set Reuse | 성능을 보고하는 data 가 model 선택에 쓰임                     | nested CV, test set 사용 기록                     | inner loop 에서 tuning, test set 은 선택 뒤 한 번                    |
| 4.4 Baseline Comparison                     | 입력을 쓰지 않는 규칙보다 나은지 모름                         | 같은 split 에서 baseline 점수와 견줌              | `DummyClassifier`,<br>`DummyRegressor`                               |
| 4.5 Time-Series Checks                      | 예측 시점 뒤의 값을 씀, series 가 stationary 하지 않음        | feature 계산 시점 확인, ADF test 와 KPSS test     | `TimeSeriesSplit` 의 `gap`, 유의수준을 과제에서 정함                 |
| 5.1 Overfitting and Underfitting            | 두 오차가 어긋나거나 둘 다 큼                                 | validation curve, learning curve                  | hyperparameter 후보 값, `train_sizes`                                |
| 5.2 Extrapolation Capability                | training 범위 밖 입력의 오차를 모름                           | predictor-space block CV, AOA                     | AOA 문턱값의 분위수를 과제에서 정함                                  |
| 5.3 Distribution Shift                      | deploy 뒤 joint distribution 이 바뀜                          | shift 종류별 검정, residual 과 성능 추적          | KS test 와 Bonferroni 보정, MMD, BBSE                                |
| 5.4 Robustness                              | noise 와 결측이 든 입력에서 성능 저하                         | corruption 정도별 평가                            | corruption 종류와 크기를 과제에서 정함                               |
| 6.1 Subgroup Performance                    | 평균 점수가 subgroup 의 실패를 가림                           | subgroup 별 지표                                  | subgroup 열을 정해 표본 수와 함께 보고                               |
| 6.2 Residual Analysis                       | 지표 하나가 model 가정의 어긋남을 가림                        | predictor, 예측값, 측정 순서에 대한 residual 그림 | evaluation data 의 residual                                          |
| 6.3 Model Stability                         | seed 하나의 점수를 성능으로 봄                                | seed 와 split 을 바꾼 반복                        | split, 초기값, 탐색 seed 를 함께 바꿈                                |
| 6.4 Performance Uncertainty                 | 점수 차이가 우연인지 모름                                     | 신뢰구간, 통계 검정                               | Bates 의 nested CV, 5×2 cv test                                      |
| 6.5 Predictive Uncertainty and Calibration  | 예측 확률이 실제 빈도와 다르거나 예측 하나의 오차 범위를 모름 | reliability diagram, ECE, coverage                | temperature scaling, isotonic regression, split conformal prediction |

Validation Configuration 열의 `과제에서 정함` 은 그 값을 과제 요구사항으로 평가 전에 정한다는 뜻이다.

## 4. Evaluation Integrity

Evaluation Integrity 는 validation 점수를 deploy 뒤 성능의 추정값으로 쓸 수 있는지이다. 이를 위해 evaluation data 는 학습과 model 선택에 쓰이지 않아야 하고, split 은 data 의 구조를 따라야 하며, 점수는 입력을 쓰지 않는 규칙의 점수와 견주어 읽어야 한다.

### 4.1 Data Leakage

Data leakage 의 확인은 예측 시점에 쓸 수 없는 정보가 학습에 들어갔는지 보는 것이다. Kaufman 등은 leakage 를 예측 시점에 정당하게 쓸 수 없는 target 정보가 학습에 들어가는 것으로 정의했다 [[1](#ref-1)]. Kapoor 와 Narayanan 은 범위를 넓혀 leakage 를 세 갈래로 나누었다 [[2](#ref-2)].

1. Training set 과 test set 이 깨끗하게 나뉘지 않음: test set 없음, training 과 test 를 합친 data 로 한 preprocessing 과 feature selection, 양쪽에 든 중복 행.
2. Model 이 정당하지 않은 feature 를 씀: target 에서 만든 feature, 예측 시점에 아직 없는 값.
3. Test set 이 관심 대상 분포에서 뽑히지 않음: 시간 순서를 어긴 split, training 과 test 사이의 비독립, test set 의 sampling bias.

셋째 갈래는 split 이 data 의 group 과 시간 구조를 따르지 않을 때 생기며, split 을 그 구조에 맞추어 막는다. Kapoor 와 Narayanan 은 17 개 분야 294 편의 논문에서 leakage 를 찾았고, leakage 를 고친 뒤 civil war 예측에서 복잡한 ML model 이 logistic regression 보다 낫다는 결과가 사라졌다고 보고했다 [[2](#ref-2)].

- **가정**: 예측 시점에 model 이 받는 입력은 training 에 쓴 feature 와 같은 시점, 같은 경로로 얻는다.
- **설정값**: Scaler, imputer, PCA, feature selection 을 모두 `Pipeline` 의 단계로 두고, 그 `Pipeline` 을 `cross_val_score` 나 `GridSearchCV` 에 넣는다 [[3](#ref-3)]. Oversampling 은 fold 마다 training fold 에만 적용한다.
- **깨지는 조건**: 전체 data 로 fit 한 변환, target 에서 만든 feature, training 과 test 에 함께 든 중복 행, 예측 시점에 아직 없는 값.
- **만나는 자리**: Preprocessing 과 feature engineering 단계.

Feature selection 을 cross-validation 밖에서 하면 오차를 실제보다 낮게 추정한다. Hastie 등의 예에서는 class 와 무관한 predictor 5000 개 가운데 class 와 상관이 큰 100 개를 전체 data 로 고른 뒤 그 100 개로만 cross-validation 을 하면, 참 오차가 50 % 인 classifier 에서 50 % 보다 낮은 오차 추정값이 나온다 [[4](#ref-4)]. Oversampling 도 같다. Blagus 와 Lusa 는 SMOTE 와 random oversampling 을 cross-validation 전에 적용하면 예측 정확도를 과대 추정할 위험이 undersampling 보다 크다고 보고했다 [[5](#ref-5)].

Leakage 를 찾는 절차는 셋이다.

1. Feature importance 를 계산해, importance 순위가 높은 feature 부터 차례로 예측 시점에 얻을 수 있는 값인지 확인한다.
2. Training set 과 test set 사이의 중복 행과, 같은 개체 (환자, wafer, 장비) 에서 나온 행이 양쪽에 함께 있는지 확인한다.
3. Feature 마다 값이 조회 가능해지는 시점과 model 이 호출되는 시점을 견준다.

Kapoor 와 Narayanan 은 이 확인을 model info sheet 라는 양식으로 문서에 남기게 했다 [[2](#ref-2)].

### 4.2 Sampling and Split Design

Sampling and split design 의 확인은 split 이 data 의 생성 구조와 맞는지 보는 것이다. Random split 은 행이 독립이고 같은 분포에서 나왔다는 i.i.d. 가정을 두며, 행이 group 이나 시간으로 묶이면 이 가정이 깨진다 [[3](#ref-3)].

- **가정**: 각 fold 의 evaluation data 는 deploy 뒤 model 이 받을 입력과 같은 구조로 뽑힌다.
- **설정값**: Data 구조에 따라 아래 Table 3 의 split 을 쓴다.
- **깨지는 조건**: 드문 class 가 어느 fold 에 하나도 없음, 한 group 의 행이 training fold 와 evaluation fold 에 나뉨, 미래 행으로 학습하고 과거 행을 예측함.
- **만나는 자리**: Data split 단계.

Table 3. Split method for each data structure

| Data structure              | Split                  | Reason                                   |
| :-------------------------: | :--------------------: | :--------------------------------------: |
| 드문 class 가 있는 분류     | `StratifiedKFold`      | fold 마다 전체 data 의 class 비율을 유지 |
| 같은 group 의 행이 여럿     | `GroupKFold`           | 한 group 의 행을 한 fold 에만 둠         |
| group 과 드문 class 가 함께 | `StratifiedGroupKFold` | group 을 유지하면서 class 비율을 맞춤    |
| group 이 몇 개뿐임          | `LeaveOneGroupOut`     | group 하나를 통째로 hold out             |
| 시간 순서가 있음            | `TimeSeriesSplit`      | 과거로 학습하고 미래를 예측              |
| 공간, 계층 구조가 있음      | block cross-validation | block 을 통째로 hold out                 |

`StratifiedKFold`, `GroupKFold`, `StratifiedGroupKFold`, `LeaveOneGroupOut`, `TimeSeriesSplit` 은 scikit-learn 이 주는 split 이다 [[3](#ref-3)]. 한 data 에 구조가 여럿이면 Table 3 의 행을 함께 따른다. Kohavi 는 C4.5 와 Naive Bayes 를 실제 data set 에 50 만 회 넘게 돌려, 시험한 data set 에서 model selection 에는 stratified 10-fold cross-validation 이 가장 낫다고 보고했다 [[6](#ref-6)].

Roberts 등은 시간, 공간, 계층, 계통 구조가 있는 data 에서 random cross-validation 이 예측 오차를 낮게 추정하며, residual 에 상관이 보이지 않아도 의존 구조가 있으면 block cross-validation 을 쓰라고 권했다 [[7](#ref-7)]. 같은 논문은 block 으로 나누면 evaluation fold 에 training 범위 밖 입력이 늘어, deploy 뒤 입력이 training 범위 안에 있을 때는 오차를 실제보다 높게 추정할 수 있다고 보았다 [[7](#ref-7)]. 그러므로 split 은 deploy 뒤 입력이 training 입력과 어떤 관계인지에 맞추어 고른다. Wafer, lot, chamber, 장비, 생산 기간마다 쓰는 split 은 [Appendix B](#appendix-b-manufacturing-application) 에 있다.

시간 순서가 있는 data 에도 K-fold 를 쓸 수 있는 경우가 하나 있다. Bergmeir 등은 순수한 autoregressive model 의 error 가 서로 상관이 없으면 K-fold cross-validation 이 유효하다고 보였다 [[8](#ref-8)]. Error 의 상관 여부는 residual 의 autocorrelation 으로 확인한다.

### 4.3 Model Selection Bias and Test Set Reuse

Model selection bias 와 test set reuse 의 확인은 성능으로 보고하는 점수가 model 선택에 쓰지 않은 data 에서 나왔는지 보는 것이다. Hyperparameter, model, threshold 를 고르는 데 쓴 data 의 점수는 그 선택에 맞추어진 점수여서, 선택에 쓰지 않은 data 의 점수보다 높게 나온다.

- **가정**: 성능을 보고하는 data 는 hyperparameter, model, threshold 의 선택에 쓰지 않는다.
- **설정값**: 선택과 성능 추정을 모두 cross-validation 으로 하면 nested cross-validation 을 쓴다. Inner loop 의 K-fold 로 hyperparameter 를 고르고, outer loop 의 K-fold 로 그 선택 과정 전체의 성능을 추정하며, scikit-learn 에서는 `GridSearchCV` 를 `cross_val_score` 에 넣어 구현한다. Test set 은 선택이 모두 끝난 뒤 한 번 쓰고, 쓴 횟수와 그 뒤에 바꾼 내용을 기록한다.
- **깨지는 조건**: 같은 cross-validation 점수로 hyperparameter 를 고르고 그 점수를 성능으로 보고함, test 점수를 보고 feature, model, threshold 를 바꿈, 후보 model 수가 많고 data 가 적음.
- **만나는 자리**: Model selection 과 최종 평가 단계.

Cawley 와 Talbot 은 model selection 기준의 variance 가 크면 selection 이 그 기준에 overfit 하며, 그로 인한 성능 손실이 learning algorithm 사이의 차이만큼 클 수 있다고 보고했다 [[9](#ref-9)]. Varma 와 Simon 은 cross-validation 으로 tuning 과 오차 추정을 함께 하면 오차를 낮게 추정하고, nested cross-validation 은 독립 test set 에서 얻은 오차에 가까운 추정값을 준다고 보고했다 [[10](#ref-10)]. Selection 의 bias 는 validation 점수 자체에 들어 있어 training 오차와 validation 오차의 차이로는 드러나지 않는다. Nested cross-validation 은 selection 의 bias 를 뺀 성능 추정값을 줄 뿐, model parameter 의 overfitting 자체를 막지는 않는다.

Recht 등은 CIFAR-10 과 ImageNet 의 test set 을 원래 수집 과정대로 다시 만들어, ImageNet 에서 정확도가 11 % 에서 14 % 떨어지고 model 의 순위는 유지되었다고 보고했다 [[11](#ref-11)]. 그들은 이 하락의 원인을 test set 에 대한 adaptive overfitting 보다 새 test set 의 조금 더 어려운 image 에서 model 이 일반화하지 못한 것으로 보았다. 새로 모은 test set 에서 점수가 떨어지면 원인은 test set 재사용과 두 test set 의 분포 차이 두 가지이므로, test set 을 쓴 기록과 두 test set 의 입력 분포를 함께 확인해야 원인을 가릴 수 있다.

### 4.4 Baseline Comparison

Baseline comparison 의 확인은 model 과 같은 split, 같은 지표로 입력을 쓰지 않는 규칙의 점수를 구해, model 의 점수가 그보다 나은지 보는 것이다. scikit-learn 은 이 규칙을 dummy estimator 로 주며, dummy estimator 의 `predict` 는 입력 data 를 쓰지 않는다 [[12](#ref-12)].

- **가정**: Baseline 과 model 을 같은 split, 같은 지표로 평가한다.
- **설정값**: 분류는 `DummyClassifier` 의 `most_frequent` 나 `prior`, 회귀는 `DummyRegressor` 의 `mean` 이나 `median` 을 쓴다 [[12](#ref-12)]. 현장에서 지금 쓰는 판정 방법이나 기존 model 이 있으면 그것도 baseline 으로 둔다.
- **깨지는 조건**: 드문 class 가 있는 분류에서 accuracy 만 보고함. `most_frequent` 는 다수 class 만 예측하므로 accuracy 는 다수 class 의 비율과 같다.
- **만나는 자리**: Evaluation 단계와 보고서.

scikit-learn 은 positive class 가 드물 때의 F1 을 dummy estimator 를 둔 주된 동기로 들었다 [[12](#ref-12)]. Model 의 점수는 baseline 점수와의 차이로 보고하며, 그 차이가 우연인지는 점수의 신뢰구간으로 판정한다.

### 4.5 Time-Series Checks

시계열 data 의 확인은 look-ahead bias 가 없는지와 series 가 stationary 한지 보는 것이다. Look-ahead bias 는 예측 시점 뒤의 값이 training 이나 feature 계산에 들어가 생기는 bias 이며, 꼭지 4.1 의 data leakage 가운데 시간에 관한 것이다. scikit-learn 은 시간 순서가 있는 data 에 다른 cross-validation 을 쓰면 미래 data 로 학습하고 과거 data 로 평가하게 된다고 보고 `TimeSeriesSplit` 을 준다 [[13](#ref-13)].

- **가정**: 행마다 시점이 있고, 예측 시점에 쓸 수 있는 data 의 범위를 시점으로 정할 수 있다.
- **설정값**: `TimeSeriesSplit` 의 `gap` 은 training set 끝과 test set 사이에서 뺄 행의 수이며 [[13](#ref-13)], label 이 확정되기까지 걸리는 행 수와 feature 계산 window 의 길이 가운데 큰 값으로 둔다. Stationarity 검정은 statsmodels 의 `adfuller` 와 `kpss` 로 하고 [[14](#ref-14)], 유의수준은 과제에서 정한다.
- **깨지는 조건**: 가운데 정렬 rolling window, 전체 series 로 fit 한 scaler 나 결측 보간, 나중에 수정된 값을 예측 시점의 값으로 씀, trend 나 level 변화가 있는 series.
- **만나는 자리**: Feature engineering 과 data split 단계.

Look-ahead bias 를 찾는 절차는 셋이다.

1. Feature 마다 시점 t 의 값을 시점 t 까지의 data 로만 계산하는지 확인한다. 가운데 정렬 rolling window 와 뒤의 값으로 채우는 결측 보간은 시점 t 뒤의 값을 쓴다.
2. Scaler, imputer 같은 변환을 fold 마다 training fold 의 과거 행으로만 fit 한다.
3. `TimeSeriesSplit` 으로 과거 행으로 학습하고 그 뒤 행으로 평가하며, `gap` 으로 label 확정 기간만큼의 행을 뺀다. `TimeSeriesSplit` 의 training set 은 앞 fold 의 training set 을 모두 포함한다 [[13](#ref-13)].

Stationarity 는 두 검정을 함께 써서 판정한다. Augmented Dickey-Fuller (ADF) test 의 귀무가설은 series 에 unit root 가 있다는 것이고, Kwiatkowski-Phillips-Schmidt-Shin (KPSS) test 의 귀무가설은 series 가 level 또는 trend 주위에서 stationary 하다는 것이다 [[14](#ref-14)] [[15](#ref-15)]. 두 귀무가설이 반대이므로, ADF test 가 unit root 를 기각하고 KPSS test 가 stationarity 를 기각하지 않을 때 stationary 로 판정하고, 두 p 값을 함께 보고한다. Series 가 stationary 하지 않으면 과거 fold 의 점수가 deploy 뒤 기간의 점수와 다를 수 있으므로, `TimeSeriesSplit` 의 fold 점수를 시간 순서로 나열해 추세가 있는지 함께 본다.

## 5. Generalization Capability

Generalization Capability 는 training data 와 다른 입력에서도 성능이 유지되는지이다. 다른 입력은 같은 분포에서 새로 뽑은 입력, training 범위 밖의 입력, deploy 뒤 분포가 바뀐 입력, noise 와 결측이 더해진 입력의 넷으로 나뉜다.

### 5.1 Overfitting and Underfitting

Overfitting 과 underfitting 의 확인은 training 오차와 validation 오차를 함께 보는 것이다. scikit-learn 의 기준으로, 두 점수가 모두 낮으면 underfitting 이고 training 점수가 높고 validation 점수가 낮으면 overfitting 이다 [[16](#ref-16)]. 오차로 적으면 두 오차가 모두 크면 underfitting, training 오차는 작고 validation 오차가 크면 overfitting 이다. Training data 의 행 수가 $n$ 일 때 두 오차의 차이가 generalization gap $G(n)$ 이다.

```math
G(n) = E_{\mathrm{val}}(n) - E_{\mathrm{train}}(n) \hspace{19em} (1)
```

식 (1) 에서 $E_{\mathrm{train}}(n)$ 은 행 $n$ 개로 학습한 model 을 training data 에서 잰 오차이고, $E_{\mathrm{val}}(n)$ 은 같은 model 을 training 에 쓰지 않은 validation data 에서 잰 오차이다. $G(n)$ 이 커지는 원인은 overfitting 말고도 여럿이므로, 원인마다 확인 방법을 따로 둔다. 원인과 확인 방법은 아래 Table 4 이다.

Table 4. Cause of a large generalization gap and its check

| Cause                               | Check                                                              |
| :---------------------------------: | :----------------------------------------------------------------: |
| Overfitting                         | validation curve 에서 hyperparameter 에 따라 $G(n)$ 이 커지는지 봄 |
| Training 과 validation 의 분포 차이 | 두 data 입력의 two-sample test                                     |
| Sampling bias                       | split 방법을 바꾸어 점수를 견줌                                    |
| 부족한 training data                | learning curve 에서 $n$ 이 늘 때 $G(n)$ 이 줄어드는지 봄           |

Data leakage 는 validation 오차를 실제보다 낮추어 $G(n)$ 을 작게 만들므로, $G(n)$ 으로는 드러나지 않고 꼭지 4.1 의 절차로 확인한다. $G(n)$ 이 크다는 것만으로 overfitting 이라 판정하지 않으며, $E_{\mathrm{train}}(n)$ 의 크기와 Table 4 의 다른 원인을 함께 본다.

- **가정**: Training data 와 validation data 는 leakage 없이, data 구조를 따른 split 으로 나뉜다.
- **설정값**: Validation curve 는 hyperparameter 하나의 후보 값마다, learning curve 는 training data 의 크기를 여러 단계로 나누어 (scikit-learn `learning_curve` 의 `train_sizes`) 두 오차를 cross-validation 으로 잰다.
- **깨지는 조건**: Training 과 validation 의 입력 분포가 다름, split 이 data 구조와 어긋남.
- **만나는 자리**: Training 과 model selection 단계.

진단과 성능 추정에 쓰는 방법과 그 목적은 아래 Table 5 이다.

Table 5. Method and purpose for overfitting and underfitting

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

- (a) Overfitting: training 오차가 작고, validation 오차와의 차이 $G(n)$ 이 크다.
- (b) Underfitting: 두 오차가 모두 크고, $G(n)$ 이 작다.

Fig 3 은 곡선의 꼴만 보인 schematic 이며, 축의 값은 없다. scikit-learn 의 예에서 두 점수가 data 를 늘려도 낮은 값으로 모이면 data 를 더 모아도 얻을 것이 적고, data 가 적을 때 training 점수가 validation 점수보다 훨씬 높으면 data 를 더하면 일반화가 좋아질 가능성이 크다 [[16](#ref-16)]. 두 곡선으로는 overfitting 과 underfitting 의 가능성을 진단하며, 보고할 성능 추정값은 꼭지 4.3 의 nested cross-validation 이나 독립 holdout set 에서 얻는다.

### 5.2 Extrapolation Capability

Extrapolation capability 의 확인은 training 입력 범위 밖의 입력에서 오차를 재고, 새 입력이 training data 에서 얼마나 떨어져 있는지를 예측마다 재는 것이다. Training 범위 밖의 입력은 세 경우로 나뉜다.

1. Predictor 하나의 값이 training data 의 최솟값과 최댓값 밖에 있음.
2. Predictor 마다는 범위 안이지만 그 값의 조합이 training data 에 없음.
3. 범위와 조합은 training data 안에 있지만 주변에 training 행이 드묾.

세 경우는 아래 [Fig 4](#fig-4) 이다.

<img src="model-validation-considerations-ko_fig/fig4-input-regions.svg" width="700" style="max-width: 100%;" alt="Fig 4">

<a id="fig-4"></a>
Fig 4. Three cases of an input outside the training data

세 panel 의 가로축 $x_1$ 과 세로축 $x_2$ 는 두 predictor 이다. 점선 상자는 predictor 마다의 training 범위이고, 회색 점은 training data, 빨간 점은 새 입력이다.

- (a) Range: 새 입력의 $x_1$ 이 training data 의 $x_1$ 범위 밖에 있다.
- (b) Combination: $x_1$ 과 $x_2$ 는 각각 범위 안이지만, 두 값의 조합이 training data 가 차지하는 영역 밖에 있다.
- (c) Density: 범위와 조합은 training data 안에 있지만, 새 입력 주변에 training 행이 없다.

점선 상자만 보면 (b) 와 (c) 의 새 입력은 범위 안에 있다.

Random split 의 evaluation fold 에도 이 세 경우의 입력이 들 수 있지만, 그 비율은 deploy 뒤 입력에서의 비율과 관계가 없다. 그래서 random split 점수로는 범위 밖 입력에서의 오차를 알 수 없다.

- **가정**: Deploy 뒤 입력이 training data 의 AOA 안에 있으면 cross-validation 오차가 그 입력에도 성립한다.
- **설정값**: AOA 의 문턱값은 cross-validation 방식으로 계산한 training data 의 dissimilarity index (DI) 분포에서 정하며, 어느 분위수를 쓸지는 과제에서 정한다. Meyer 와 Pebesma 의 simulation 은 0.95 quantile 을 썼다 [[17](#ref-17)].
- **깨지는 조건**: 새 공정 조건, 새 장비, training 에 없던 값의 조합.
- **만나는 자리**: Evaluation 단계와 deploy 뒤 예측마다.

범위 밖 오차는 predictor space 에서 block 을 나누어 잰다. Roberts 등은 extrapolation 이 목적이면 predictor space 에서 block 을 나눈 cross-validation 이 더 나은 오차 추정값을 준다고 보고했다 [[7](#ref-7)]. 절차는 셋이다.

1. Predictor 를 표준화한 뒤 clustering 으로 행을 block 으로 묶는다.
2. Block 번호를 `groups` 로 두고 `GroupKFold` 로 block 을 통째로 hold out 한다.
3. Evaluation 행을 AOA 안과 밖으로 나누어 오차를 따로 계산한다.

이 block 점수와 random K-fold 점수의 차이에는 행 사이의 의존과 extrapolation 이 함께 들어 있으므로, 그 차이를 범위 밖 성능 저하로 읽지 않는다. 범위 밖 성능은 3 단계에서 얻은 AOA 밖 오차로 읽는다.

새 입력이 범위 안에 있는지는 AOA 로 판정한다. Meyer 와 Pebesma 의 DI 는 새 입력에서 가장 가까운 training 행까지의 거리를 training 행 사이 거리의 평균으로 나눈 값이다 [[17](#ref-17)].

```math
\mathrm{DI}(\mathbf{x}) = \frac{d_{\min}(\mathbf{x})}{\bar{d}_{\mathrm{train}}} \hspace{19em} (2)
```

식 (2) 에서 $\mathbf{x}$ 는 새 입력의 predictor vector, $d_{\min}(\mathbf{x})$ 는 $\mathbf{x}$ 에서 가장 가까운 training 행까지의 거리, $\bar{d}_{\mathrm{train}}$ 은 training 행 두 개씩의 거리를 모두 평균한 값이다. 두 거리는 predictor 를 표준화하고 predictor 마다 model 의 importance 로 가중한 predictor space 에서 잰다 [[17](#ref-17)]. 그들의 simulation 에서는 0.95 quantile 을 문턱값으로 두었을 때 AOA 안의 예측 오차가 cross-validation RMSE 와 비슷했고, AOA 밖에서는 cross-validation 오차가 성립하지 않았다 [[17](#ref-17)]. AOA 안이라는 판정은 cross-validation 오차가 그 입력에도 성립하리라는 추정이며, 그 입력의 예측 오차를 보장하지 않는다. 이 방법은 R package CAST 에 있다.

Tree 기반 regression model 의 extrapolation 은 model 마다 다르다. Decision tree 의 예측값은 leaf 에 든 training target 의 평균이고 random forest 와 extra trees 의 예측값은 그 평균들의 평균이므로, 세 model 의 예측값은 training target 의 최솟값과 최댓값 사이에 있다. Gradient boosting 의 예측값은 아래 식 (3) 처럼 초기값에 tree 의 출력을 더한 합이므로 [[18](#ref-18)], 이 범위를 벗어날 수 있다.

```math
F_{M}(\mathbf{x}) = F_{0}(\mathbf{x}) + \sum_{m=1}^{M} \nu \, h_{m}(\mathbf{x}) \hspace{19em} (3)
```

식 (3) 에서 $M$ 은 tree 의 수, $F_{0}$ 는 초기 예측값, $h_{m}$ 은 m 번째 tree, $\nu$ 는 learning rate 이다. Model 마다 training target 범위 밖의 값을 예측값으로 줄 수 있는지는 아래 Table 6 이다.

Table 6. Prediction outside the training target range by model

| Model             | Prediction outside the training target range |
| :---------------: | :------------------------------------------: |
| Decision tree     | 불가능                                       |
| Random forest     | 불가능                                       |
| Extra trees       | 불가능                                       |
| Gradient boosting | 가능                                         |
| XGBoost           | 가능                                         |
| LightGBM          | 가능                                         |
| Linear regression | 가능                                         |

XGBoost 와 LightGBM 은 식 (3) 의 gradient boosting 을 구현한 library 이다. Target 범위 밖의 값을 줄 수 있는지와 범위 밖 입력에서 오차가 작은지는 따로 확인한다. Tree 기반 model 은 모두 각 predictor 에서 가장 바깥 split 의 밖에서는 예측값이 상수이므로, predictor 가 training 범위 밖으로 멀어져도 예측값은 바뀌지 않는다. Target 이 training 범위 밖으로 갈 입력이 예상되면 predictor-space block cross-validation 에서 tree 기반 model 과 linear model 의 AOA 밖 오차를 견준다.

### 5.3 Distribution Shift

Distribution shift 는 입력 $X$ 와 target $Y$ 의 joint distribution 가운데 deploy 뒤에 바뀌는 부분에 따라 확인 방법이 다르다. Moreno-Torres 등은 dataset shift 를 training 과 test 의 joint distribution 이 다른 경우로 두고, 바뀌는 부분에 따라 아래 Table 7 의 세 갈래로 나누었다 [[19](#ref-19)].

Table 7. Type of dataset shift and its check

| Shift type      | Changes       | Unchanged        | Check                                                                    |
| :-------------: | :-----------: | :--------------: | :----------------------------------------------------------------------: |
| Covariate shift | $P(X)$        | $P(Y \mid X)$    | 입력의 two-sample test (feature 별 KS test, MMD test, domain classifier) |
| Label shift     | $P(Y)$        | $P(X \mid Y)$    | 예측값 분포로 한 BBSE test                                               |
| Concept shift   | $P(Y \mid X)$ | 따로 가정해야 함 | label 이 있는 data 의 residual 과 지표 추적                              |

Covariate shift 와 label shift 는 $X$ 나 model 의 예측값만으로 검정할 수 있다. Concept shift 는 $P(Y \mid X)$ 가 바뀌는 것만 정하고 다른 분포가 그대로인지는 정하지 않으므로, 어느 분포가 그대로인지는 과제에서 따로 가정한다. $P(X)$ 가 그대로인 concept shift 는 입력만으로 드러나지 않으며, label 이 있는 data 에서 residual 과 지표를 시간에 따라 추적해 찾는다 [[20](#ref-20)]. 공정에서는 장비의 노화나 정비 뒤에 같은 입력에서 다른 출력이 나오는 것이 그 예이다.

- **가정**: Covariate shift 와 label shift 의 검정은 production 입력을 label 없이 모은다. Concept shift 의 확인은 label (계측값) 을 늦게라도 얻는다.
- **설정값**: 검정의 유의수준과 monitoring window 의 크기는 과제에서 정한다. Feature 별 Kolmogorov-Smirnov (KS) test 는 feature 수로 Bonferroni 보정을 한다.
- **깨지는 조건**: 공정 변경, 장비 교체, 계측 방법 변경, 시장 변화.
- **만나는 자리**: Deploy 뒤 monitoring 단계.

Shift 검출 방법마다 확인하는 대상은 아래 Table 8 이다.

Table 8. Shift detection method and its target

| Method                 | Target of the check                                       |
| :--------------------: | :-------------------------------------------------------: |
| KS test                | feature 하나의 marginal distribution                      |
| MMD test               | 여러 feature 를 함께 본 입력 분포                         |
| Domain classifier      | training 입력과 production 입력의 joint distribution 차이 |
| Residual monitoring    | 예측 오차의 변화                                          |
| Performance monitoring | 실제 성능 지표의 변화                                     |

Feature 별 KS test 는 feature 하나의 marginal distribution 만 검정하므로, marginal 은 그대로이고 feature 사이의 상관만 바뀐 shift 는 MMD test 나 domain classifier 로 찾는다. Rabanser 등은 shift 검출 방법을 견주어, 사전 학습한 classifier 의 softmax 출력으로 차원을 줄이고 출력마다 KS test 를 한 뒤 Bonferroni 보정으로 합치는 방법이 가장 나았고, 여러 차원을 함께 보는 maximum mean discrepancy (MMD) test 와 training data 와 production data 를 가르는 domain classifier 도 시험했다 [[21](#ref-21)]. Lipton 등의 black box shift estimation (BBSE) 은 임의의 predictor 의 confusion matrix 가 invertible 하면 그 predictor 의 예측값 분포로 test data 의 $P(Y)$ 를 추정하고, 그 추정값으로 label shift 를 검정한다 [[22](#ref-22)]. 입력 분포의 검정으로는 $P(X)$ 가 그대로인 concept shift 를 찾지 못하므로, label 이 들어오면 residual 과 성능을 함께 추적한다.

### 5.4 Robustness

Robustness 의 확인은 입력에 corruption 과 perturbation 을 정도별로 주고, 정도에 따른 성능 저하를 재는 것이다. Hendrycks 와 Dietterich 는 image classifier 의 robustness 를 일상적인 corruption 을 준 ImageNet-C 와 perturbation 을 준 ImageNet-P 로 평가했으며, 이 평가는 최악의 경우를 찾는 adversarial perturbation 이 아니라 흔히 생기는 corruption 을 대상으로 한다 [[23](#ref-23)].

- **가정**: Deploy 뒤 입력에 들어올 noise, 결측, offset 의 종류를 미리 정할 수 있다.
- **설정값**: Corruption 의 종류와 정도별 크기는 계측 system 의 noise 와 현장의 결측 이력으로 과제에서 정한다. 정도마다 같은 지표를 계산해 정도에 따른 저하를 보고한다.
- **깨지는 조건**: Evaluation data 가 깨끗한 계측값만 담고, 현장 입력에 있는 noise 와 결측이 빠짐.
- **만나는 자리**: Evaluation 단계.

Hendrycks 와 Dietterich 는 AlexNet 에서 ResNet 까지 clean data 의 오차에 견준 corruption 오차의 증가분 (relative corruption robustness) 이 거의 바뀌지 않았다고 보고했다 [[23](#ref-23)]. 그러므로 robustness 는 clean data 점수로 짐작하지 않고, corruption 을 준 입력에서 따로 잰다.

## 6. Performance Reliability

Performance Reliability 는 점수와 예측 하나하나를 얼마나 믿을 수 있는지이다. 다섯 항목은 subgroup 별 점수, residual 의 구조, seed 와 split 에 따른 점수의 퍼짐, 점수의 신뢰구간, 예측 확률의 calibration 과 prediction interval 의 coverage 를 본다.

### 6.1 Subgroup Performance

Subgroup 성능의 확인은 지표를 subgroup 마다 나누어 계산하는 것이다. 전체 평균 점수는 표본이 적은 subgroup 의 실패를 가린다.

- **가정**: Subgroup 을 가르는 열 (장비, 공정 단계, 제품, 인구 집단) 을 evaluation data 에 남긴다.
- **설정값**: Subgroup 열마다 같은 지표를 계산하고, subgroup 의 표본 수를 함께 보고한다.
- **깨지는 조건**: Label 이 subgroup 을 구별하지 않음, subgroup 표본 수가 적음.
- **만나는 자리**: Evaluation 단계와 보고서.

Oakden-Rayner 등은 label 이 구별하지 않는 subset 에서 model 이 실패하는 현상을 hidden stratification 이라 부르고, 임상에서 중요한 subset 에서 20 % 넘는 성능 차이를 보고했다 [[24](#ref-24)]. Mitchell 등은 model card 에서 평가 결과를 집단, 영역 조건, 그 교차 조합으로 나누어 보고하게 했다 [[25](#ref-25)].

### 6.2 Residual Analysis

Residual analysis 의 확인은 evaluation data 의 residual 을 predictor, 예측값, 측정 순서에 대해 그려 model 의 가정이 맞는지 보는 것이다. NIST/SEMATECH e-Handbook 은 graphical residual analysis 를 process modeling 에서 model validation 의 주된 도구로 두며, 높은 $R^2$ 가 model 이 data 에 맞는다는 것을 보장하지 않는다고 본다 [[26](#ref-26)]. Residual 은 i 번째 행의 측정값 $y_i$ 에서 예측값 $\hat{y}_i$ 를 뺀 값 $e_i$ 이다.

- **가정**: Regression model 이며, residual 을 training 에 쓰지 않은 data 에서 계산한다.
- **설정값**: 아래 Table 9 의 그림을 모두 그린다.
- **깨지는 조건**: 추정할 parameter 수가 data 크기에 가까움, binary data 의 logistic regression. NIST 는 이 두 경우에 residual 그림을 읽기 어렵다고 본다 [[26](#ref-26)].
- **만나는 자리**: Evaluation 단계.

Table 9. Residual plot and the model assumption it checks

| Plot                                 | Assumption checked              |
| :----------------------------------: | :-----------------------------: |
| Residual vs predictor                | 함수 꼴에 빠진 항이 없음        |
| Residual vs predicted value          | residual 의 분산이 일정함       |
| Residual vs run order                | process 에 drift 가 없음        |
| Lag plot of residuals                | random error 가 서로 독립임     |
| Histogram of residuals               | random error 가 정규분포를 따름 |
| Normal probability plot of residuals | random error 가 정규분포를 따름 |

Table 9 의 그림에서 residual 이 0 주위에 무작위로 흩어지지 않고 곡선, 깔때기 꼴, 시간에 따른 추세를 보이면 그 가정이 어긋난 것이다. NIST 는 lack-of-fit test 같은 numerical method 를 그림의 판정을 뒷받침하는 데 쓴다 [[26](#ref-26)].

### 6.3 Model Stability

Model stability 의 확인은 data split, parameter 초기값, hyperparameter 탐색의 random seed 를 바꾸어 학습과 평가를 되풀이하고, 점수의 퍼짐을 보는 것이다. Bouthillier 등은 data sampling, parameter initialization, hyperparameter 선택에서 생기는 variance 가 benchmark 결과를 뚜렷하게 바꾼다고 보고했다 [[27](#ref-27)].

- **가정**: 학습 과정에 random 요소가 있다.
- **설정값**: Randomize 할 variation source 와 반복 횟수는 계산 예산으로 정한다. 반복마다 seed 를 기록하고, 점수의 평균과 표준편차를 함께 보고한다.
- **깨지는 조건**: Seed 하나로 얻은 점수로 두 model 을 견줌, split 을 고정한 채 초기값만 바꿈.
- **만나는 자리**: Model selection 과 보고서.

Bouthillier 등은 variation source 를 하나만 바꾸는 추정보다 여러 source 를 함께 randomize 한 추정이 이상적인 추정에 더 가깝고, 그 계산 비용은 51 배 적다고 보였다 [[27](#ref-27)]. 그러므로 반복 횟수가 같으면 seed 하나만 바꾸지 않고 split, 초기값, hyperparameter 탐색의 seed 를 함께 바꾼다.

### 6.4 Performance Uncertainty

Performance uncertainty 의 확인은 점수 하나에 신뢰구간을 두고, 두 model 의 점수 차이를 통계 검정으로 가리는 것이다. 점수 하나만 보면 두 model 의 차이가 data 분할에서 생긴 우연인지 가릴 수 없다. 이 항목은 점수 하나의 퍼짐을 다루며, 예측 하나의 퍼짐은 predictive uncertainty 로 따로 확인한다.

- **가정**: 같은 split 에서 두 model 을 학습하고 평가한다.
- **설정값**: 신뢰구간은 Bates 등의 nested cross-validation 으로 cross-validation 추정값의 mean squared error 를 추정해 구한다. 두 classifier 를 견줄 때는 2-fold cross-validation 을 다섯 번 반복하는 5×2 cv paired t test 를 쓴다.
- **깨지는 조건**: Fold 의 점수를 독립 표본으로 보고 표준오차를 계산함.
- **만나는 자리**: Model selection 과 보고서.

Bates 등은 cross-validation 이 지금 가진 data 로 학습한 model 의 오차가 아니라 같은 모집단의 다른 training set 으로 학습한 model 의 평균 오차를 추정한다고 보였다 [[28](#ref-28)]. Fold 점수는 training data 를 서로 공유해 독립이 아니므로, fold 점수로 구한 흔한 신뢰구간은 variance 를 작게 추정해 coverage 가 목표보다 낮다. 그들의 nested cross-validation 은 cross-validation 추정값의 mean squared error 를 추정해 신뢰구간의 폭을 넓히고 목표에 가까운 coverage 를 준다 [[28](#ref-28)]. Dietterich 는 5×2 cv test 의 Type I error 가 허용 범위 안이고, 몇 번만 돌릴 수 있는 algorithm 에서는 McNemar test 보다 검정력이 조금 높다고 보고했다 [[29](#ref-29)].

Nested cross-validation 은 목적에 따라 추정하는 양이 다르며, 두 목적은 아래 Table 10 이다.

Table 10. Purpose of nested cross-validation and the quantity it estimates

| Purpose                    | Estimated quantity                          |
| :------------------------: | :-----------------------------------------: |
| Model selection evaluation | hyperparameter 선택 절차 전체의 일반화 성능 |
| Variance estimation        | 성능 추정값의 variance 와 신뢰구간          |

꼭지 4.3 의 tuning 용 nested cross-validation 은 선택 절차의 성능 추정값 하나를 주며, 그 추정값의 신뢰구간은 주지 않는다. 신뢰구간이 필요하면 Bates 등의 절차를 따로 돌린다 [[28](#ref-28)].

### 6.5 Predictive Uncertainty and Calibration

Predictive uncertainty 와 calibration 의 확인은 model 이 내놓은 확률이나 분위수가 실제 빈도와 같은지 (calibration) 보고, 예측마다 둔 prediction interval 이 목표 비율로 실제 값을 담는지 (coverage) 보는 것이다.

- **가정**: 예측 확률, 예측 분포, prediction interval 을 threshold 판정, 위험 계산, 공정 조치에 그대로 쓰며, calibration 에 쓴 data 와 deploy 뒤 입력이 exchangeable 하다.
- **설정값**: Calibration map 과 interval 의 폭은 training 에 쓰지 않은 data 로 정한다. scikit-learn 의 `CalibratedClassifierCV` 가 calibration map 을 cross-validation 으로 fit 한다. Interval 이 실제 값을 놓쳐도 되는 비율 $\alpha$ 는 과제 요구사항으로 정하고, coverage 와 interval 의 평균 폭을 함께 보고한다.
- **깨지는 조건**: 깊은 neural network, boosting, SVM 처럼 확률이 한쪽으로 치우치는 model, distribution shift, 시간 순서가 있는 data 에서 과거 행으로만 calibration 에 쓸 data 를 만듦.
- **만나는 자리**: Evaluation 단계와 deploy 뒤 예측마다.

분류의 calibration 은 reliability diagram 과 expected calibration error (ECE) 로 본다. ECE 는 예측 확률을 같은 폭의 구간 $J$ 개로 나누고, 구간마다 정확도와 평균 확률의 차이의 절댓값을 구간에 든 표본 수로 가중해 더한 값이다 [[30](#ref-30)].

```math
\mathrm{ECE} = \sum_{j=1}^{J} \frac{|B_{j}|}{N} \left| \mathrm{acc}(B_{j}) - \mathrm{conf}(B_{j}) \right| \hspace{19em} (4)
```

식 (4) 에서 $B_{j}$ 는 예측 확률이 j 번째 구간에 든 표본의 집합, $|B_{j}|$ 는 그 표본 수, $N$ 은 전체 표본 수, $\mathrm{acc}(B_{j})$ 는 $B_{j}$ 의 정확도, $\mathrm{conf}(B_{j})$ 는 $B_{j}$ 의 평균 예측 확률이다. 절댓값이 없으면 확률이 실제보다 높은 구간과 낮은 구간의 차이가 서로 상쇄된다.

Guo 등은 최근 neural network 가 10 년 전 network 보다 calibration 이 나쁘고, parameter 하나인 temperature scaling 이 대부분의 data set 에서 이를 바로잡는다고 보고했다 [[30](#ref-30)]. Niculescu-Mizil 과 Caruana 는 열 가지 learning method 의 확률을 Platt scaling 과 isotonic regression 으로 보정해 견주었다 [[31](#ref-31)].

Regression 에서는 예측 분포의 분위수로 calibration 을 본다. Kuleshov 등은 regression model 이 내놓은 p 분위수 아래에 실제 값이 드는 비율이 모든 p 에서 p 와 같을 때 calibration 이 맞는다고 보고, Platt scaling 을 본떠 training 에 쓰지 않은 data 로 isotonic regression 을 fit 해 분위수를 다시 맞추는 절차를 제안했다 [[32](#ref-32)]. 그들은 Bayesian model 의 90 % credible interval 이 실제 값을 90 % 담지 못하는 경우를 이 절차의 동기로 들었다 [[32](#ref-32)].

Predictive uncertainty 는 예측마다 prediction interval 을 두고, evaluation data 에서 interval 이 실제 값을 담은 비율 (coverage) 이 목표 $1 - \alpha$ 에 닿는지로 확인한다. Split conformal prediction 은 training 에 쓰지 않은 calibration set 의 행 $n_{\mathrm{cal}}$ 개에서 nonconformity score 를 구하고, 그 분위수로 interval 의 폭을 정한다 [[33](#ref-33)].

```math
\hat{q} = \mathrm{Quantile}\left(s_{1}, \ldots, s_{n_{\mathrm{cal}}};\ \frac{\lceil (n_{\mathrm{cal}}+1)(1-\alpha) \rceil}{n_{\mathrm{cal}}}\right) \hspace{19em} (5)
```

식 (5) 에서 $s_{i} = |y_{i} - \hat{y}_{i}|$ 는 calibration set 의 i 번째 행의 nonconformity score 이고, 새 입력의 prediction interval 은 예측값에 $\hat{q}$ 를 빼고 더한 구간이다. Calibration set 과 새 입력이 exchangeable 하면 이 interval 의 coverage 는 $1 - \alpha$ 이상이다 [[33](#ref-33)].

이 coverage 는 모든 입력에 대한 평균 (marginal coverage) 이며, 입력 하나하나에서 $1 - \alpha$ 를 보장하지 않는다 [[33](#ref-33)]. 그러므로 coverage 를 subgroup 마다 따로 계산해, 어느 subgroup 에서 coverage 가 목표에 못 미치는지 확인한다.

## 7. Validation Checklist

항목마다 확인 방법과 합격 기준과 결과를 한 행에 적는 checklist 는 아래 Table 11 이다.

Table 11. Validation checklist

| Item                                        | Method                                        | Acceptance Criteria                                                            | Result |
| :-----------------------------------------: | :-------------------------------------------: | :----------------------------------------------------------------------------: | :----: |
| 4.1 Data Leakage                            | fold 안 fit 확인, feature 조회 시점 확인      | fold 밖에서 fit 한 단계와 예측 시점에 없는 feature 가 없음                     |        |
| 4.2 Sampling and Split Design               | data 구조와 split 대조                        | split 이 class, group, 시간 구조를 모두 따름                                   |        |
| 4.3 Model Selection Bias and Test Set Reuse | nested CV, test set 사용 기록                 | 보고한 점수가 선택에 쓰지 않은 data 에서 나옴                                  |        |
| 4.4 Baseline Comparison                     | dummy estimator 와 기존 방법의 점수           | baseline 대비 개선폭이 정한 값 이상                                            |        |
| 4.5 Time-Series Checks                      | feature 계산 시점 확인, ADF test 와 KPSS test | 예측 시점 뒤의 값을 쓰는 feature 가 없고, stationarity 판정과 두 p 값이 기록됨 |        |
| 5.1 Overfitting and Underfitting            | validation curve, learning curve              | $G(n)$ 과 validation 오차가 정한 값 이하                                       |        |
| 5.2 Extrapolation Capability                | predictor-space block CV, AOA                 | AOA 밖 오차가 정한 값 이하                                                     |        |
| 5.3 Distribution Shift                      | shift 종류별 검정, residual 과 성능 추적      | 검정의 유의수준, window, 경보 뒤 조치가 정해짐                                 |        |
| 5.4 Robustness                              | corruption 정도별 평가                        | 정한 정도에서 지표 저하가 정한 값 이하                                         |        |
| 6.1 Subgroup Performance                    | subgroup 별 지표                              | 모든 subgroup 의 지표가 정한 값 이상                                           |        |
| 6.2 Residual Analysis                       | residual 그림                                 | residual 에 곡선, 깔때기 꼴, 추세가 없음                                       |        |
| 6.3 Model Stability                         | seed 와 split 을 바꾼 반복                    | 점수의 표준편차가 정한 값 이하                                                 |        |
| 6.4 Performance Uncertainty                 | 신뢰구간, 5×2 cv test                         | 신뢰구간의 하한이 정한 값 이상                                                 |        |
| 6.5 Predictive Uncertainty and Calibration  | ECE, conformal prediction interval            | ECE 가 정한 값 이하, coverage 가 $1 - \alpha$ 이상                             |        |

Acceptance Criteria 열의 문턱값은 과제 요구사항으로 평가 전에 정한 값이며, 이 문서는 그 값을 정하지 않는다. 평가 뒤에 문턱값을 정하면 결과에 맞추어 기준을 고를 수 있으므로, 문턱값과 정한 날짜를 평가 전에 기록한다. Result 열에는 측정값과 합격 여부를 적고, 불합격 항목은 원인과 조치를 따로 기록한다.

## References

<a id="ref-1"></a>
[1] Kaufman, S., Rosset, S., & Perlich, C. (2011). [Leakage in data mining: Formulation, detection, and avoidance](https://doi.org/10.1145/2020408.2020496). *Proceedings of the 17th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 556–563.<br>
<a id="ref-2"></a>
[2] Kapoor, S., & Narayanan, A. (2023). [Leakage and the reproducibility crisis in machine-learning-based science](https://doi.org/10.1016/j.patter.2023.100804). *Patterns*, 4, 100804.<br>
<a id="ref-3"></a>
[3] scikit-learn developers. [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html) and [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html). *scikit-learn User Guide*.<br>
<a id="ref-4"></a>
[4] Hastie, T., Tibshirani, R., & Friedman, J. (2009). [The Elements of Statistical Learning](https://doi.org/10.1007/978-0-387-84858-7) (2nd ed.), Section 7.10.2. Springer.<br>
<a id="ref-5"></a>
[5] Blagus, R., & Lusa, L. (2015). [Joint use of over- and under-sampling techniques and cross-validation for the development and assessment of prediction models](https://doi.org/10.1186/s12859-015-0784-9). *BMC Bioinformatics*, 16.<br>
<a id="ref-6"></a>
[6] Kohavi, R. (1995). [A study of cross-validation and bootstrap for accuracy estimation and model selection](https://www.ijcai.org/Proceedings/95-2/Papers/016.pdf). *Proceedings of the 14th International Joint Conference on Artificial Intelligence*, 1137–1144.<br>
<a id="ref-7"></a>
[7] Roberts, D. R., et al. (2017). [Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure](https://doi.org/10.1111/ecog.02881). *Ecography*, 40(8), 913–929.<br>
<a id="ref-8"></a>
[8] Bergmeir, C., Hyndman, R. J., & Koo, B. (2018). [A note on the validity of cross-validation for evaluating autoregressive time series prediction](https://doi.org/10.1016/j.csda.2017.11.003). *Computational Statistics & Data Analysis*, 120, 70–83.<br>
<a id="ref-9"></a>
[9] Cawley, G. C., & Talbot, N. L. C. (2010). [On over-fitting in model selection and subsequent selection bias in performance evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). *Journal of Machine Learning Research*, 11, 2079–2107.<br>
<a id="ref-10"></a>
[10] Varma, S., & Simon, R. (2006). [Bias in error estimation when using cross-validation for model selection](https://doi.org/10.1186/1471-2105-7-91). *BMC Bioinformatics*, 7, 91.<br>
<a id="ref-11"></a>
[11] Recht, B., Roelofs, R., Schmidt, L., & Shankar, V. (2019). [Do ImageNet classifiers generalize to ImageNet?](https://arxiv.org/abs/1902.10811) *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97, 5389–5400.<br>
<a id="ref-12"></a>
[12] scikit-learn developers. [Metrics and scoring: quantifying the quality of predictions, Dummy estimators](https://scikit-learn.org/stable/modules/model_evaluation.html). *scikit-learn User Guide*.<br>
<a id="ref-13"></a>
[13] scikit-learn developers. [sklearn.model_selection.TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html). *scikit-learn API Reference*.<br>
<a id="ref-14"></a>
[14] statsmodels developers. [statsmodels.tsa.stattools: adfuller and kpss](https://raw.githubusercontent.com/statsmodels/statsmodels/main/statsmodels/tsa/stattools/_stattools.py). *statsmodels source code*.<br>
<a id="ref-15"></a>
[15] Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). [Testing the null hypothesis of stationarity against the alternative of a unit root](https://doi.org/10.1016/0304-4076(92)90104-Y). *Journal of Econometrics*, 54, 159–178.<br>
<a id="ref-16"></a>
[16] scikit-learn developers. [Validation curves: plotting scores to evaluate models](https://scikit-learn.org/stable/modules/learning_curve.html). *scikit-learn User Guide*.<br>
<a id="ref-17"></a>
[17] Meyer, H., & Pebesma, E. (2021). [Predicting into unknown space? Estimating the area of applicability of spatial prediction models](https://doi.org/10.1111/2041-210X.13650). *Methods in Ecology and Evolution*, 12, 1620–1633.<br>
<a id="ref-18"></a>
[18] Friedman, J. H. (2001). [Greedy function approximation: A gradient boosting machine](https://doi.org/10.1214/aos/1013203451). *The Annals of Statistics*, 29(5), 1189–1232.<br>
<a id="ref-19"></a>
[19] Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., & Herrera, F. (2012). [A unifying view on dataset shift in classification](https://doi.org/10.1016/j.patcog.2011.06.019). *Pattern Recognition*, 45(1), 521–530.<br>
<a id="ref-20"></a>
[20] Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). [A survey on concept drift adaptation](https://doi.org/10.1145/2523813). *ACM Computing Surveys*, 46(4), 44.<br>
<a id="ref-21"></a>
[21] Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). [Failing loudly: An empirical study of methods for detecting dataset shift](https://arxiv.org/abs/1810.11953). *Advances in Neural Information Processing Systems*, 32.<br>
<a id="ref-22"></a>
[22] Lipton, Z. C., Wang, Y.-X., & Smola, A. J. (2018). [Detecting and correcting for label shift with black box predictors](https://arxiv.org/abs/1802.03916). *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80.<br>
<a id="ref-23"></a>
[23] Hendrycks, D., & Dietterich, T. (2019). [Benchmarking neural network robustness to common corruptions and perturbations](https://arxiv.org/abs/1903.12261). *International Conference on Learning Representations*.<br>
<a id="ref-24"></a>
[24] Oakden-Rayner, L., Dunnmon, J., Carneiro, G., & Ré, C. (2020). [Hidden stratification causes clinically meaningful failures in machine learning for medical imaging](https://doi.org/10.1145/3368555.3384468). *Proceedings of the ACM Conference on Health, Inference, and Learning*.<br>
<a id="ref-25"></a>
[25] Mitchell, M., et al. (2019). [Model cards for model reporting](https://doi.org/10.1145/3287560.3287596). *Proceedings of the Conference on Fairness, Accountability, and Transparency*.<br>
<a id="ref-26"></a>
[26] NIST/SEMATECH. [e-Handbook of Statistical Methods, Section 4.4.4: How can I tell if a model fits my data?](https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd44.htm). National Institute of Standards and Technology.<br>
<a id="ref-27"></a>
[27] Bouthillier, X., et al. (2021). [Accounting for variance in machine learning benchmarks](https://arxiv.org/abs/2103.03098). *Proceedings of Machine Learning and Systems*, 3.<br>
<a id="ref-28"></a>
[28] Bates, S., Hastie, T., & Tibshirani, R. (2024). [Cross-validation: What does it estimate and how well does it do it?](https://doi.org/10.1080/01621459.2023.2197686) *Journal of the American Statistical Association*, 119(546), 1434–1445.<br>
<a id="ref-29"></a>
[29] Dietterich, T. G. (1998). [Approximate statistical tests for comparing supervised classification learning algorithms](https://doi.org/10.1162/089976698300017197). *Neural Computation*, 10(7), 1895–1923.<br>
<a id="ref-30"></a>
[30] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). [On calibration of modern neural networks](https://arxiv.org/abs/1706.04599). *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70.<br>
<a id="ref-31"></a>
[31] Niculescu-Mizil, A., & Caruana, R. (2005). [Predicting good probabilities with supervised learning](https://doi.org/10.1145/1102351.1102430). *Proceedings of the 22nd International Conference on Machine Learning*, 625–632.<br>
<a id="ref-32"></a>
[32] Kuleshov, V., Fenner, N., & Ermon, S. (2018). [Accurate uncertainties for deep learning using calibrated regression](https://arxiv.org/abs/1807.00263). *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80.<br>
<a id="ref-33"></a>
[33] Angelopoulos, A. N., & Bates, S. (2021). [A gentle introduction to conformal prediction and distribution-free uncertainty quantification](https://arxiv.org/abs/2107.07511). *arXiv:2107.07511*.

---

## Appendix A. Terminology

- **area of applicability (AOA)**: Model 의 cross-validation 오차가 성립한다고 추정하는 predictor space 의 영역.
- **augmented Dickey-Fuller (ADF) test**: Series 에 unit root 가 있다는 귀무가설을 검정하는 방법.
- **baseline**: 입력을 쓰지 않거나 지금 쓰는 방법으로 얻은, model 의 점수와 견줄 기준 점수.
- **black box shift estimation (BBSE)**: Predictor 의 confusion matrix 와 예측값 분포로 test data 의 class 비율을 추정하는 방법.
- **block cross-validation**: 서로 의존하는 행을 block 으로 묶고 block 을 통째로 hold out 하는 cross-validation.
- **Bonferroni 보정**: 검정을 m 번 할 때 유의수준을 m 으로 나누어 쓰는 보정.
- **concept shift**: 입력이 주어졌을 때 target 의 조건부 분포 $P(Y \mid X)$ 가 바뀌는 현상.
- **conformal prediction**: Calibration set 의 nonconformity score 분위수로 정한 폭의 prediction interval 을 주는 방법.
- **corruption**: 입력에 더해진 noise, 흐림, 결측 같은 일상적인 손상.
- **covariate shift**: 입력과 target 의 관계 $P(Y \mid X)$ 는 그대로인 채 입력 분포 $P(X)$ 만 바뀌는 현상.
- **coverage**: Prediction interval 이 실제 값을 담은 행의 비율.
- **data leakage**: 예측 시점에 정당하게 쓸 수 없는 정보가 학습에 들어가는 것.
- **dataset shift**: Training data 와 test data 의 입력과 target 의 joint distribution 이 다른 현상.
- **dissimilarity index (DI)**: 새 입력에서 가장 가까운 training 행까지의 거리를 training 행 사이 거리의 평균으로 나눈 값. 거리는 표준화하고 importance 로 가중한 predictor space 에서 잰다.
- **domain classifier**: Training data 와 production data 를 가르도록 학습한 classifier.
- **dummy estimator**: 입력을 쓰지 않고 training target 의 통계량이나 정한 값을 예측하는 estimator.
- **expected calibration error (ECE)**: 예측 확률 구간마다 정확도와 평균 확률의 차이의 절댓값을 표본 수로 가중해 더한 값.
- **extrapolation**: Training 입력 범위 밖의 입력에 대한 예측.
- **generalization gap**: 같은 training data 크기에서 validation 오차와 training 오차의 차이.
- **hidden stratification**: Label 이 구별하지 않는 subset 에서 model 의 성능이 낮은 현상.
- **i.i.d.**: 모든 행이 서로 독립이고 같은 분포에서 나왔다는 가정.
- **isotonic regression**: 예측 점수를 단조 증가 함수로 확률에 대응시키는 calibration 방법.
- **KPSS test**: Series 가 level 또는 trend 주위에서 stationary 하다는 귀무가설을 검정하는 방법.
- **label shift**: 각 class 안의 입력 분포 $P(X \mid Y)$ 는 그대로인 채 class 비율 $P(Y)$ 만 바뀌는 현상. Prior probability shift 라고도 한다.
- **learning curve**: Training data 크기에 따른 training 점수와 validation 점수의 곡선.
- **look-ahead bias**: 예측 시점 뒤의 값이 training 이나 feature 계산에 들어가 생기는 bias.
- **maximum mean discrepancy (MMD)**: 두 표본의 kernel 평균 사이 거리로 두 분포가 같은지 검정하는 multivariate two-sample test.
- **model card**: 학습한 model 의 용도와 평가 절차와 subgroup 별 성능을 적은 문서.
- **model selection bias**: Model 선택에 쓴 data 의 점수를 성능으로 보고할 때 생기는, 실제 성능보다 높은 쪽의 bias.
- **nested cross-validation**: Inner loop 에서 hyperparameter 를 고르고 outer loop 에서 그 선택 과정 전체의 성능을 추정하는 cross-validation.
- **nonconformity score**: 실제 값이 예측값에서 얼마나 벗어났는지를 재는 점수. 이 문서에서는 residual 의 절댓값.
- **overfitting**: Training 점수는 높고 validation 점수는 낮은 상태.
- **perturbation**: 입력에 준 작은 변화.
- **Platt scaling**: 예측 점수에 logistic regression 을 fit 하여 확률로 바꾸는 calibration 방법.
- **prediction interval**: 새 입력 하나의 실제 값이 정한 확률로 들어 있을 구간.
- **reliability diagram**: 예측 확률 구간마다 평균 확률과 실제 빈도를 견준 그림.
- **residual**: 측정값에서 예측값을 뺀 값.
- **stationary**: 평균, 분산, autocorrelation 이 시간에 따라 바뀌지 않는 series 의 성질.
- **temperature scaling**: Softmax 앞의 logit 을 scalar 하나로 나누어 확률을 보정하는 방법.
- **two-sample test**: 두 표본이 같은 분포에서 나왔는지 검정하는 방법.
- **underfitting**: Training 점수와 validation 점수가 모두 낮은 상태.
- **unit root**: Autoregressive model 의 특성방정식이 1 을 근으로 갖는 것. 이 근이 있으면 series 는 stationary 하지 않다.
- **validation curve**: Hyperparameter 하나의 값에 따른 training 점수와 validation 점수의 곡선.

## Appendix B. Manufacturing Application

반도체 wafer 공정의 model 에서 검증 대상마다 쓰는 방법은 아래 Table 12 이다.

Table 12. Validation target and method in wafer manufacturing

| Validation Target        | Validation Method                               |
| :----------------------: | :---------------------------------------------: |
| Unseen wafer             | wafer ID 를 `groups` 로 둔 `GroupKFold`         |
| Unseen lot               | lot ID 를 `groups` 로 둔 `GroupKFold`           |
| Unseen chamber           | chamber 하나씩 hold out 하는 `LeaveOneGroupOut` |
| Unseen equipment         | 장비 하나씩 hold out 하는 `LeaveOneGroupOut`    |
| Future production        | 가장 최근 기간의 data 를 hold out               |
| Unseen process condition | predictor-space block CV, AOA                   |
| Wafer spatial profile    | 측정 위치별 residual 분석                       |
| Center and edge          | wafer 영역별 지표                               |
| Sensor noise             | 입력 perturbation 정도별 평가                   |
| Equipment aging          | 기간별 residual 과 지표 추적                    |

Table 12 의 위 다섯 행은 [꼭지 4.2](#42-sampling-and-split-design) 의 split 을 공정의 group 과 시간에 맞춘 것이고, 새 공정 조건은 [꼭지 5.2](#52-extrapolation-capability) 의 predictor-space block cross-validation 과 AOA 로 확인한다. Wafer 안의 위치별 residual 은 [꼭지 6.2](#62-residual-analysis) 의 residual 분석을, 영역별 지표는 [꼭지 6.1](#61-subgroup-performance) 의 subgroup 을 wafer 위치로 나눈 것이다. Sensor noise 는 [꼭지 5.4](#54-robustness) 의 perturbation 평가로 확인하고, 장비 노화는 [꼭지 5.3](#53-distribution-shift) 의 concept shift 로 보고 기간마다 residual 과 지표를 추적해 찾는다.
