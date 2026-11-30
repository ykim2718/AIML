# AI Viral Marketing
Version 0 | Created: 2026-11-30 | Updated: 2026-11-30 07:23 CST

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Taxonomy and its Hierarchy](#3-taxonomy-and-its-hierarchy)
    - [3.1 Comparison](#31-comparison)
- [4. Principle of Viral Spread](#4-principle-of-viral-spread)
- [5. AI Application by Stage](#5-ai-application-by-stage)
    - [5.1 Audience and Influencer Discovery](#51-audience-and-influencer-discovery)
    - [5.2 Content Generation](#52-content-generation)
    - [5.3 Seeding and Distribution](#53-seeding-and-distribution)
    - [5.4 Measurement and Optimization](#54-measurement-and-optimization)
- [6. Conditions and Limits](#6-conditions-and-limits)
- [7. Further Work](#7-further-work)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)

## 1. Purpose

**Problem Statement**:<br>
바이럴 마케팅 (viral marketing) 은 콘텐츠 제작, 대상 선정, 확산 측정에 사람 손이 많이 들어 반복해서 개선하기 어렵다.

**Goal**:<br>
확산 단계마다 쓸 수 있는 AI 기법과 그 적용 조건을 정리해, 독자가 단계별로 어떤 기법을 쓸지 고를 수 있게 한다.

**Non-Goal**:

- 가짜 계정, bot, 조작된 리뷰로 확산을 꾸미는 방법은 다루지 않는다.
- 특정 회사나 과제의 실측 성과는 다루지 않는다.

## 2. Summary

- 바이럴 확산은 Discovery, Creation, Seeding, Measurement 네 단계로 나뉘고, AI 기법은 단계마다 따로 고른다.
- 확산이 스스로 커지려면 한 참여자가 새로 데려오는 참여자 수의 기댓값인 K-factor 가 1 보다 커야 한다.
- 대상과 seed 는 predictive model 과 diffusion model 로 고르고, 콘텐츠 후보는 LLM 과 이미지·영상 생성 model 로 만든다.
- 어느 후보가 실제로 더 퍼지는지는 A/B test, Thompson sampling, uplift model 같은 online experiment 로 정한다.
- 광고주와 경제적 이해관계가 있는 게시물과 AI 로 만든 사실적인 콘텐츠는 규제와 platform 정책에 따라 그 사실을 밝혀야 한다.

## 3. Taxonomy and its Hierarchy

AI 바이럴 마케팅은 확산 단계, channel, 콘텐츠 출처, AI 역할의 네 축으로 나뉘고, 기법은 predictive model, diffusion model, online experiment 의 세 family 로 이어진다.

네 축과 축마다의 값은 아래 Fig 1 이다.

```text
AI Viral Marketing
├── Stage    : Discovery | Creation | Seeding | Measurement
├── Channel  : Short-form video | Image feed | Community/Blog | Messenger/Referral
├── Source   : Brand-made | Influencer-made | User-generated (UGC)
└── AI role  : Generation | Prediction | Optimization | Causal estimation
```

<a id="fig-1"></a>
Fig 1. Axes of AI viral marketing

- Stage 는 누구에게 (Discovery), 무엇을 (Creation), 어떻게 처음 퍼뜨리고 (Seeding), 얼마나 퍼졌는지 재는가 (Measurement) 의 차례이다.
- Channel 은 콘텐츠가 퍼지는 매체이며, 매체마다 공유 방식과 측정할 수 있는 지표가 다르다.
- Source 는 콘텐츠를 누가 만드는가이며, Influencer-made 와 UGC 는 [꼭지 6](#6-conditions-and-limits) 의 공개 의무와 만난다.
- AI role 은 AI 가 후보를 만드는가 (Generation), 결과를 예측하는가 (Prediction), 후보 가운데 하나를 고르는가 (Optimization), 효과를 재는가 (Causal estimation) 이다.

기법의 세 family 와 family 마다 버리는 가정은 아래 Fig 2 이다.

```text
Predictive model     assumes: past share patterns repeat
  (lookalike audience, virality prediction, posting-time model)
      │ drops: each user acts alone
      ▼
Diffusion model      assumes: the graph and propagation probabilities are known
  (Independent Cascade model, influence maximization, Bass model)
      │ drops: the model of spread is correct
      ▼
Online experiment    assumes: live traffic can be split at random
  (A/B test, Thompson sampling, uplift model)
```

<a id="fig-2"></a>
Fig 2. Hierarchy of methods for choosing targets and content

- Predictive model 은 과거 data의 공유 pattern 이 다시 나타난다고 가정하고, 사용자를 서로 독립인 행으로 다룬다.
- Diffusion model 은 사용자 사이의 연결 (graph) 을 넣어 한 사용자의 공유가 다른 사용자에게 옮겨 가는 과정을 다룬다. 대신 graph 와 전파 확률을 알아야 한다.
- Online experiment 는 확산 model 이 맞다는 가정을 버리고 실제 traffic 에서 효과를 직접 잰다. 대신 traffic 과 실험 기간을 써야 한다.
- 한 단계 내려갈수록 결과를 믿을 근거는 강해지고, 결과를 얻는 데 드는 data와 시간은 늘어난다.
- LLM 과 이미지·영상 생성 model 은 Generation 역할로 후보를 만들 뿐, 세 family 가운데 어디에도 들지 않는다. 만든 후보는 세 family 의 기법으로 고른다.

### 3.1 Comparison

단계별로 쓰는 기법은 아래 Table 1 이다.

Table 1. Methods by stage

| Stage       | Method                     | Family            | Input data                          | Output                         |
| :---------: | :------------------------: | :---------------: | :---------------------------------: | :----------------------------: |
| Discovery   | Lookalike audience         | Predictive model  | 기존 고객의 행동·속성 data          | 기존 고객과 닮은 사용자 목록   |
| Discovery   | Influence maximization     | Diffusion model   | 사용자 graph, 전파 확률             | 확산이 가장 큰 seed 집합       |
| Creation    | LLM·생성 model             | Generation        | Brand 지침, 제품 정보               | 문구·이미지·영상 후보          |
| Creation    | Virality prediction        | Predictive model  | 과거 게시물과 그 공유 수            | 후보별 예상 공유 수            |
| Seeding     | Posting-time model         | Predictive model  | 시간대별 반응 기록                  | 게시 시각                      |
| Measurement | A/B test                   | Online experiment | 무작위로 나눈 traffic               | 두 후보의 효과 차이            |
| Measurement | Thompson sampling          | Online experiment | 실시간 클릭·공유 기록               | 후보별 노출 비율               |
| Measurement | Uplift model               | Online experiment | 실험군·대조군 data                  | 사용자별 처치 효과             |

- 같은 단계에 기법이 둘 이상이면, data가 적을 때는 표의 위쪽 기법을 쓰고 graph 나 traffic 을 확보하면 아래쪽 기법으로 옮긴다.
- 기법마다 가정, 설정값, 깨지는 조건, 만나는 단계는 [꼭지 5](#5-ai-application-by-stage) 에 있다.

## 4. Principle of Viral Spread

캠페인이 추가 seed 없이 스스로 커지는 조건은 K-factor 가 1 보다 큰 것이다.

K-factor K 는 참여자 한 명이 보내는 초대·공유 수의 평균 i 와, 초대·공유를 받은 사람이 참여자가 되는 비율 c 를 곱한 값이다.

```math
K = i \cdot c \hspace{19em} (1)
```

처음 참여자 N_0 명이 K 명씩 새 참여자를 데려오고 새 참여자도 같은 K 로 다음 참여자를 데려오면, 세대마다 참여자 수가 K 배가 된다. K 가 1 보다 작으면 이 등비급수가 수렴하므로 전체 참여자 수 N_total 은 아래 값으로 멈춘다.

```math
N_{\mathrm{total}} = N_0 \left(1 + K + K^2 + \cdots\right) = \frac{N_0}{1 - K}, \quad K \lt 1 \hspace{19em} (2)
```

- K 가 1 이상이면 식 (2) 의 급수가 발산하므로 참여자 수는 시장 크기에 닿을 때까지 늘어난다.
- K 가 1 보다 작아도 캠페인은 seed N_0 를 1/(1 - K) 배로 늘린다. K = 0.5 이면 seed 의 2 배이다.
- AI 기법은 식 (1) 의 두 항 가운데 하나를 키운다. i 는 콘텐츠가 공유할 만한가 ([5.2](#52-content-generation)) 에, c 는 받은 사람이 맞는 대상인가 ([5.1](#51-audience-and-influencer-discovery)) 에 달려 있다.

식 (2) 는 모든 참여자가 같은 K 를 갖는다고 가정한다. 실제 확산에서는 광고처럼 밖에서 오는 영향과 입소문처럼 참여자 사이에서 오는 영향이 함께 작용하며, Bass model [[1](#ref-1)] 에서는 이 둘이 서로 다른 항이다. 시각 t 까지 참여한 비율을 F(t), 시각 t 의 참여 밀도를 f(t) 라 하면, 아직 참여하지 않은 사람이 시각 t 에 참여할 비율은 아래이다.

```math
\frac{f(t)}{1 - F(t)} = p + q F(t) \hspace{19em} (3)
```

- p 는 innovation 계수로, 광고처럼 이미 참여한 사람 수와 상관없이 작용하는 영향이다.
- q 는 imitation 계수로, 이미 참여한 비율 F(t) 에 비례해 커지는 입소문 영향이다.
- 바이럴 마케팅이 키우려는 것은 q 이며, q 가 p 보다 크면 참여 속도는 초기에 느리다가 F(t) 가 커지면서 빨라진다.

## 5. AI Application by Stage

단계마다 기법을 가정, 설정값, 깨지는 조건, 만나는 단계의 네 항목으로 적는다.

### 5.1 Audience and Influencer Discovery

Discovery 단계는 식 (1) 의 c 를 키우려고, 콘텐츠를 받으면 참여할 사람과 그 사람들에게 닿는 seed 를 고른다.

#### Lookalike audience

- 가정: 기존 고객과 행동·속성이 닮은 사용자는 기존 고객처럼 반응한다.
- 설정값: 사용자를 embedding vector 로 바꾸고, 기존 고객 embedding 평균과 cosine similarity 가 큰 순서로 목표 인원만큼 고른다.
- 깨지는 조건: 기존 고객이 적거나 한 집단에 치우치면 그 집단만 다시 고른다.
- 만나는 단계: 광고 platform 의 대상 설정, 기존 고객 목록을 쓰는 초대 대상 선정.

#### Influence maximization

- 가정: 사용자 graph 위에서 Independent Cascade (IC) model 을 따라 공유가 퍼진다. IC model 에서 새로 참여한 사용자는 이웃마다 한 번씩, 정해진 전파 확률로 그 이웃을 참여시킨다.
- 설정값: seed 수 k 를 예산으로 정하고, 확산 기댓값을 가장 많이 늘리는 사용자를 하나씩 k 번 더하는 greedy 방법을 쓴다. 확산 기댓값은 submodular 함수이므로 greedy 해는 최적 확산의 1 - 1/e 배 이상이다 [[2](#ref-2)].
- 깨지는 조건: 전파 확률을 과거 공유 기록에서 추정할 수 없으면 결과 seed 집합을 믿을 수 없다.
- 만나는 단계: influencer 후보 가운데 협찬 대상 k 명 선정.

### 5.2 Content Generation

Creation 단계는 식 (1) 의 i 를 키우려고, 공유할 만한 콘텐츠 후보를 여럿 만들고 그 가운데 실험에 올릴 후보를 고른다.

#### LLM and generative model

- 가정: brand 지침과 제품 정보를 prompt 에 넣으면 지침을 지키는 문구·이미지·영상 후보가 나온다.
- 설정값: 감정의 각성 (arousal) 수준을 prompt 의 조건으로 둔다. New York Times 기사의 공유 분석에서 경외, 분노, 불안처럼 각성이 높은 감정의 콘텐츠는 더 많이 공유되었고, 슬픔처럼 각성이 낮은 감정의 콘텐츠는 덜 공유되었다 [[3](#ref-3)].
- 깨지는 조건: 사실과 다른 제품 정보, 실존 인물을 닮은 얼굴, 저작권이 있는 소재가 섞이면 게시할 수 없다. 사람이 게시 전에 검수한다.
- 만나는 단계: 같은 메시지를 channel 마다 길이와 형식을 바꾼 변형 후보 제작.

#### Virality prediction

- 가정: 과거 게시물의 특성과 공유 수의 관계가 새 게시물에도 이어진다.
- 설정값: 과거 게시물의 문구 embedding, 이미지 embedding, 게시 channel 을 입력으로, 공유 수를 출력으로 하는 regression model 을 학습한다. 예측값이 큰 후보부터 실험에 올린다.
- 깨지는 조건: channel 의 노출 algorithm 이 바뀌거나 유행이 바뀌면 과거 관계가 이어지지 않는다.
- 만나는 단계: 생성한 후보 수십 개를 실험할 몇 개로 줄일 때.

### 5.3 Seeding and Distribution

Seeding 단계는 고른 콘텐츠를 [5.1](#51-audience-and-influencer-discovery) 에서 고른 seed 에게 처음 보이고, 반응이 큰 시각에 게시한다.

#### Seed set delivery

- 가정: Influence maximization 으로 고른 seed 가 실제로 게시물을 공유한다.
- 설정값: seed 마다 협찬 여부를 기록하고, 협찬한 seed 의 게시물에는 경제적 이해관계를 표시한다 ([꼭지 6](#6-conditions-and-limits)).
- 깨지는 조건: seed 가 게시하지 않거나 늦게 게시하면 graph 위의 확산이 시작되지 않는다.
- 만나는 단계: influencer 협찬 계약, referral 초대 첫 발송.

#### Posting-time model

- 가정: 대상 사용자가 반응하는 시간대가 주마다 되풀이된다.
- 설정값: 요일과 시각을 입력으로, 노출 대비 반응 비율을 출력으로 하는 model 을 과거 게시 기록으로 학습하고, 예측값이 가장 큰 시각에 게시한다.
- 깨지는 조건: 휴일, 행사처럼 평소와 다른 기간에는 과거 pattern 이 맞지 않는다.
- 만나는 단계: brand 계정의 게시 일정 작성.

### 5.4 Measurement and Optimization

Measurement 단계는 후보 가운데 실제로 더 퍼지는 것을 실험으로 정하고, 그 결과로 다음 회차의 후보와 대상을 고친다.

#### A/B test

- 가정: traffic 을 무작위로 두 집단에 나누면 두 집단의 차이는 콘텐츠 차이뿐이다.
- 설정값: 공유율처럼 비율 지표 하나를 미리 정하고, 유의수준 α = 0.05 로 두 비율의 차이를 검정한다. 필요한 표본 수는 실험 전에 기대 효과 크기로 계산한다.
- 깨지는 조건: 두 집단의 사용자가 서로 공유하면 한 집단의 콘텐츠가 다른 집단에 노출되어 무작위 배정이 깨진다.
- 만나는 단계: 후보가 두세 개이고 결론을 문서로 남겨야 할 때.

#### Thompson sampling

- 가정: 후보 고르기를 multi-armed bandit 문제로 보고, 후보마다 공유 여부가 공유율이 고정된 Bernoulli 분포를 따른다.
- 설정값: 후보마다 Beta(1, 1) prior 에서 시작하고, 노출마다 각 후보의 posterior 에서 값을 하나씩 뽑아 가장 큰 후보를 보인 뒤 공유 여부로 그 후보의 posterior 를 갱신한다 [[4](#ref-4)].
- 깨지는 조건: 시간이 지나며 공유율이 바뀌면 오래된 관측이 posterior 에 남아 바뀐 후보를 늦게 따라간다.
- 만나는 단계: 후보가 많고, 실험하는 동안에도 공유율이 높은 후보에 노출을 몰아야 할 때.

#### Uplift model

- 가정: 실험군과 대조군을 무작위로 나눈 data 가 있다.
- 설정값: 사용자 특성을 입력으로, 처치를 받았을 때와 받지 않았을 때의 참여 확률 차이를 출력으로 하는 model 을 학습한다. 실험군과 대조군에 model 을 하나씩 학습해 두 예측의 차이를 쓰는 two-model 방법이 가장 단순하다.
- 깨지는 조건: 무작위 배정이 아닌 관측 data 로 학습하면 처치 효과와 대상 선택의 효과가 섞인다.
- 만나는 단계: 협찬이나 할인 같은 처치를 처치 효과가 큰 사용자에게만 줄 때.

## 6. Conditions and Limits

AI 로 만든 바이럴 콘텐츠도 광고 규제와 platform 정책을 따라야 하며, 두 가지 공개 의무가 있다.

- 광고주와 경제적 이해관계가 있는 추천·보증 게시물은 그 관계를 소비자가 알아볼 수 있게 밝혀야 한다. 근거는 미국 FTC 의 Guides Concerning the Use of Endorsements and Testimonials in Advertising (16 CFR Part 255) 와 한국 공정거래위원회의 추천·보증 등에 관한 표시·광고 심사지침이다.
- YouTube 에서는 실제처럼 보이는 콘텐츠를 AI 로 만들거나 바꾼 게시자가 업로드할 때 그 사실을 밝혀야 하며, 사소한 편집은 제외된다.

아래 경우에는 [꼭지 5](#5-ai-application-by-stage) 의 기법이 기대한 결과를 주지 않는다.

- 제품 자체를 추천할 이유가 없으면 c 가 작아 K-factor 가 1 에 닿지 않는다. AI 기법은 식 (1) 의 i 와 c 를 키울 뿐 제품의 쓸모를 바꾸지 않는다.
- Platform 이 노출 algorithm 을 바꾸면 predictive model 의 학습 data 가 낡는다. 바뀐 뒤의 data 로 다시 학습한다.
- 생성 model 이 만든 문구가 사실과 다르면 공유가 늘어도 brand 신뢰가 떨어진다. 사람이 게시 전에 사실 여부를 검수한다.

## 7. Further Work

- 무엇을 하는가: AI agent 가 후보 생성, 게시, 측정, 다음 후보 생성을 사람의 승인 단계를 두고 반복하는 고리를 만든다.
    - 왜 지금인가: LLM 이 tool 호출로 외부 API 를 부를 수 있게 되어, 생성과 게시와 측정 data 조회를 한 흐름으로 묶을 수 있다.
    - 무엇이 필요한가: channel 별 게시·통계 API 권한, 게시 전 사람 승인 절차, 공개 의무 표시를 확인하는 검사 단계.
- 무엇을 하는가: 문구와 이미지 embedding 대신 영상 자체를 입력으로 받는 virality prediction model 을 만든다.
    - 왜 지금인가: 영상을 직접 입력으로 받는 multimodal model 이 나와, short-form video 를 문구로 바꾸지 않고 다룰 수 있다.
    - 무엇이 필요한가: 영상마다 공유 수가 붙은 과거 게시물 data.

## References

<a id="ref-1"></a>
[1] Bass, F. M. (1969). [A New Product Growth for Model Consumer Durables](https://doi.org/10.1287/mnsc.15.5.215). *Management Science*, 15(5), 215–227.<br>
<a id="ref-2"></a>
[2] Kempe, D., Kleinberg, J., & Tardos, É. (2003). [Maximizing the Spread of Influence through a Social Network](https://doi.org/10.1145/956750.956769). *Proceedings of the 9th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 137–146.<br>
<a id="ref-3"></a>
[3] Berger, J., & Milkman, K. L. (2012). [What Makes Online Content Viral?](https://doi.org/10.1509/jmr.10.0353). *Journal of Marketing Research*, 49(2), 192–205.<br>
<a id="ref-4"></a>
[4] Russo, D. J., Van Roy, B., Kazerouni, A., Osband, I., & Wen, Z. (2018). [A Tutorial on Thompson Sampling](https://doi.org/10.1561/2200000070). *Foundations and Trends in Machine Learning*, 11(1), 1–96.

---

## Appendix A. Terminology

- **A/B test**: traffic 을 무작위로 두 집단에 나누어 두 후보의 효과 차이를 재는 실험.
- **Beta(1, 1) prior**: 0 과 1 사이의 모든 공유율을 같은 확률로 보는 사전 분포.
- **cosine similarity**: 두 vector 사이 각도의 cosine 값으로, 1 에 가까울수록 두 vector 의 방향이 같다.
- **embedding**: 사용자, 문구, 이미지를 고정 길이의 실수 vector 로 바꾼 표현.
- **Independent Cascade (IC) model**: 새로 참여한 사용자가 이웃마다 한 번씩 정해진 전파 확률로 그 이웃을 참여시키는 확산 model.
- **influence maximization**: 정해진 seed 수 안에서 확산 기댓값이 가장 큰 seed 집합을 고르는 문제.
- **K-factor**: 참여자 한 명이 새로 데려오는 참여자 수의 기댓값.
- **LLM (large language model)**: 대량의 글로 학습해 문장을 생성하는 언어 model.
- **lookalike audience**: 기존 고객과 행동·속성이 닮은 사용자 집합.
- **multi-armed bandit**: 여러 후보 가운데 하나를 고르고 그 결과를 관측하기를 되풀이하며, 관측한 결과의 합을 최대로 하는 문제.
- **multimodal model**: 글, 이미지, 영상처럼 형식이 다른 입력을 함께 받는 model.
- **posterior**: 관측을 반영해 갱신한 확률 분포.
- **seed**: 캠페인에서 콘텐츠를 처음 받아 퍼뜨리는 사용자.
- **submodular**: 집합에 원소를 하나 더할 때 늘어나는 값이 집합이 클수록 작아지는 성질.
- **Thompson sampling**: 후보마다 posterior 에서 값을 뽑아 가장 큰 후보를 고르는 multi-armed bandit 방법.
- **UGC (user-generated content)**: brand 가 아니라 일반 사용자가 만든 콘텐츠.
- **uplift model**: 처치를 받았을 때와 받지 않았을 때의 결과 차이를 사용자마다 예측하는 model.
