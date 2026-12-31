# Spec-Driven Operations (SDO)
Version 2 | Created: 2026-12-31 | Updated: 2026-12-31 17:21 CST<br>
총 314 줄 | 읽기 약 20 분 | 이해 약 1 시간 (이공계 학부 4학년 기준)

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Taxonomy and its Hierarchy](#3-taxonomy-and-its-hierarchy)
    - [3.1 Comparison](#31-comparison)
    - [3.2 Spec Components](#32-spec-components)
- [4. Principle](#4-principle)
    - [4.1 Control Loop](#41-control-loop)
    - [4.2 GitOps Principles in SDO](#42-gitops-principles-in-sdo)
- [5. Application](#5-application)
    - [5.1 Behavior Items](#51-behavior-items)
    - [5.2 Operations Spec Template](#52-operations-spec-template)
- [6. Related Methodologies](#6-related-methodologies)
    - [6.1 Existing Methodologies](#61-existing-methodologies)
    - [6.2 SDE and DevOps](#62-sde-and-devops)
- [7. Further Work](#7-further-work)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
    - [A.1 Glossary](#a1-glossary)
    - [A.2 Abbreviations](#a2-abbreviations)

## 1. Purpose

**Problem Statement**:

- SDD 의 spec 은 model 의 개발과 검증까지만 정하므로, 배포, 모니터링, 재학습, rollback 을 판정할 기준이 없다.

**Goal**:

1. 어떤 작업이 SDD 에 속하고 어떤 작업이 SDO 에 속하는지 가릴 수 있게 한다.
2. 운영 작업을 agent 에 맡길 operations spec 을 네 요소로 쓸 수 있게 한다.
3. SDD 와 SDO 를 합친 체계가 DevOps 와 무엇이 같고 무엇이 다른지 가릴 수 있게 한다.

**Non-Goal**:

- 특정 배포 도구나 모니터링 제품의 설정은 다루지 않는다.
- Model 의 구조와 학습 방법은 다루지 않는다.

## 2. Summary

1. Development spec 으로 판정하는 작업은 SDD 이고, operations spec 으로 판정하는 작업은 SDO 이다 ([꼭지 3](#3-taxonomy-and-its-hierarchy)).
    - SDO 와 SDE 는 이 문서가 제안하는 이름이며, 업계 표준 용어가 아니다 ([꼭지 3](#3-taxonomy-and-its-hierarchy)).
2. Operations spec 은 SDD 와 같은 네 요소로 쓰되, behavior 에는 운영 절차와 대응 정책을, acceptance criteria 에는 운영 상태의 합격 기준을 적는다 ([3.2](#32-spec-components), [5.2](#52-operations-spec-template)).
3. SDD 와 SDO 를 합친 SDE 는 개발과 운영을 하나의 순환으로 잇고 운영 결과를 개발에 반영하므로 DevOps 와 유사하다 ([6.2](#62-sde-and-devops)).
    - DevOps 의 중심은 조직의 문화와 일하는 방식이고, SDE 의 중심은 spec 을 기준으로 한 agent 의 실행이다 ([6.2](#62-sde-and-devops)).

## 3. Taxonomy and its Hierarchy

> **Definition: SDO**<br>
> 시스템의 배포, 실행, 모니터링, 유지보수와 지속적인 운영 검증을 spec 을 기준으로 수행하는 방법론이다.

SDE 의 작업은 판정 기준이 되는 spec 에 따라 둘로 나뉜다. Development spec 으로 판정하는 작업이 SDD, operations spec 으로 판정하는 작업이 SDO 이다. SDE 의 모든 작업은 두 spec 가운데 하나로만 판정하므로, 두 범주는 겹치지 않고 빠진 작업도 없다. 이 구분에 spec 의 요소를 둘째 축으로 더하면 아래 [Fig 1](#fig-1) 이다.

<img src="spec-driven-operations-ko_fig/fig1.svg" width="606" style="max-width: 100%;" alt="Fig 1">

<a id="fig-1"></a>
Fig 1. Two axes of SDE

두 축은 서로 독립이다. SDD 와 SDO 는 각각 네 요소를 모두 갖춘 spec 을 쓰므로, spec 을 쓰는 형식은 하나이고 내용만 단계에 따라 바뀐다.

SDE, SDD, SDO 의 계층은 아래 [Fig 2](#fig-2) 이다.

<img src="spec-driven-operations-ko_fig/fig2.svg" width="606" style="max-width: 100%;" alt="Fig 2">

<a id="fig-2"></a>
Fig 2. Hierarchy of SDE, SDD and SDO

SDE 는 SDD 와 SDO 를 묶는 상위 방법론이고, 둘은 spec as source 라는 원칙을 함께 쓴다. SDD 의 결과인 validated model 은 SDO 가 배포할 대상이 된다. 운영에서 관측한 결과는 operational feedback 으로 모여 두 spec 을 고치는 근거가 된다.

재학습은 development spec 을 바꾸는가에 따라 소속이 갈린다. Model 구조와 feature 를 그대로 두고 새 data 로 다시 학습하면 SDO 이고, 구조나 feature 를 바꾸면 SDD 이다.

SDO 와 SDE 의 이름, 두 축, 운영 순환의 다섯 단계, operations spec 의 틀은 이 문서의 자체 제안이다. 2026-12-31 에 웹에서 찾은 문서 가운데 SDO 를 독립된 방법론으로 정의한 표준은 없었다. 비슷한 개념으로는 운영 목표를 기계가 읽을 수 있게 적고 관측한 증거로 평가하는 executable operational specification 이 있다 [[1](#ref-1)].

### 3.1 Comparison

SDD 와 SDO 를 같은 항목으로 비교하면 아래 Table 1 이다.

Table 1. SDD and SDO

| #     | Aspect            | SDD                    | SDO                            |
| :---: | :---------------: | :--------------------: | :----------------------------: |
| 1     | Scope             | 개발과 검증            | 배포, 실행, 모니터링, 유지보수 |
| 2     | Source            | Development spec       | Operations spec                |
| 3     | Executor          | Development agent      | Operations agent               |
| 4     | Key question      | Spec 대로 개발되었는가 | Spec 대로 운영되고 있는가      |
| 5     | Verification time | 구현을 마칠 때         | 운영하는 동안 계속             |

5 행의 검증 시점에 따라 검증의 반복 여부가 갈린다. SDD 의 검증은 합격하면 끝나지만, SDO 의 검증은 data 와 실행 환경이 계속 바뀌므로 운영을 멈출 때까지 되풀이된다.

### 3.2 Spec Components

네 요소에 적는 내용을 단계별로 나누면 아래 Table 2 이다.

Table 2. Spec components in SDD and SDO

| #     | Component           | SDD                    | SDO                     |
| :---: | :-----------------: | :--------------------: | :---------------------: |
| 1     | Scope and Context   | 개발 범위와 목적       | 운영 범위와 환경        |
| 2     | Data Schema         | 학습 data 와 검증 data | 실시간 data 와 운영 log |
| 3     | Behavior            | Model 구조와 algorithm | 운영 절차와 대응 정책   |
| 4     | Acceptance Criteria | Model 개발의 합격 기준 | 운영 상태의 합격 기준   |

SDO 의 acceptance criteria 는 SLO 의 형식으로 적을 수 있다. SLI 는 서비스 수준의 한 측면을 재는 정량 지표이고, SLO 는 그 SLI 가 지켜야 할 목표값이나 범위이다 [[2](#ref-2)]. 지표, 한계값, 측정 기간을 함께 적으면 operations agent 가 사람의 판단 없이 합격 여부를 계산한다.

## 4. Principle

SDO 의 원리는 spec 에 적은 상태와 관측한 상태를 비교하고, 둘이 다르면 spec 에 적은 대응을 실행하는 순환이다.

### 4.1 Control Loop

Operations agent 는 Kubernetes 의 controller 와 같은 control loop 로 동작한다. Kubernetes 의 object 는 spec field 에 desired state 를 두고, controller 는 current state 를 desired state 에 가깝게 만든다 [[3](#ref-3)]. SDO 의 순환은 아래 다섯 단계이다.

1. **Read**: 승인된 operations spec 의 현재 version 을 읽는다.
2. **Observe**: Data schema 에 적은 실시간 data 와 운영 log 에서 지표를 계산한다.
3. **Compare**: 지표를 acceptance criteria 의 한계값과 비교한다.
4. **Act**: 한계를 벗어나면 behavior 에 그 조건의 대응으로 적힌 작업을 실행한다.
5. **Record**: 관측값, 판정, 실행한 작업을 spec 의 version 과 함께 기록하고 1 단계로 돌아간다.

Behavior 에 대응이 없는 조건이 나타나면 operations agent 는 작업을 정하지 않고 담당자에게 알린다. 담당자는 대응을 정해 operations spec 을 고치고, 다음 순환부터 그 대응이 적용된다.

### 4.2 GitOps Principles in SDO

SDO 의 기술 기반은 GitOps 이다. CNCF 의 Sandbox project 인 OpenGitOps [[4](#ref-4)] 는 GitOps 를 네 원칙으로 정의하며 [[5](#ref-5)], 각 원칙을 operations spec 에 적용하면 아래 Table 3 이다.

Table 3. GitOps principles applied to SDO

| #     | GitOps principle        | Meaning                                  | Application to SDO                              |
| :---: | :---------------------: | :--------------------------------------: | :---------------------------------------------: |
| 1     | Declarative             | 목표 상태를 선언으로 표현                | 합격 기준과 대응 정책을 operations spec 에 기록 |
| 2     | Versioned and Immutable | 목표 상태의 version 과 이력을 보존       | Operations spec 을 Git 에 commit                |
| 3     | Pulled Automatically    | Agent 가 목표 상태를 자동으로 가져옴     | Operations agent 가 승인된 spec 을 읽음         |
| 4     | Continuously Reconciled | 실제 상태를 관측해 목표 상태를 계속 적용 | Control loop 의 반복                            |

Model 의 성능 저하에는 GitOps 의 네 원칙에 더해 별도의 대응 정책이 필요하다. 설정이 목표와 달라지면 목표 설정을 다시 적용해 되돌릴 수 있지만, drift 로 낮아진 성능은 같은 model 을 다시 배포해도 회복되지 않는다. 그래서 operations spec 은 목표 상태에 더해 재학습, model 교체, rollback 을 실행할 조건을 behavior 에 적는다.

## 5. Application

SDO 는 합격 여부를 지표로 계산할 수 있고 대응을 미리 정할 수 있는 운영 작업에 적용한다. 두 조건 가운데 하나라도 채우지 못하는 작업은 담당자가 판단하고, 그 사실을 operations spec 의 scope 에 적는다.

### 5.1 Behavior Items

AI/ML 시스템의 behavior 항목은 아래 Table 4 의 일곱 가지이다.

Table 4. Behavior items of an operations spec

| #     | Item                           | Content of the spec                     |
| :---: | :----------------------------: | :-------------------------------------: |
| 1     | Model deployment               | 배포할 model version 과 배포 승인 조건  |
| 2     | Model serving                  | 응답 시간과 오류율의 한계               |
| 3     | Data and model monitoring      | 지표, 측정 기간, 측정 간격              |
| 4     | Drift detection                | 기준 data, 비교 통계량, 한계값          |
| 5     | Retraining and revalidation    | 재학습의 실행 조건과 재검증의 합격 기준 |
| 6     | Model replacement and rollback | 교체 조건과 되돌아갈 model version      |
| 7     | Incident management            | 알림 대상과 담당자에게 넘기는 조건      |

3 행부터 6 행은 이어지는 작업이다. 모니터링 지표로 성능 저하와 drift 를 판정하고, 한계를 넘으면 재학습하며, 재검증에 합격한 model 만 교체한다. 재검증에 합격하지 못하면 운영 중인 model 을 유지하고 7 행에 따라 담당자에게 알린다.

### 5.2 Operations Spec Template

Model 하나를 운영하는 operations spec 의 틀은 아래이다. `<UPPER_CASE>` 는 시스템마다 정하는 값이다.

```markdown
<!-- Markdown -->
# Operations Spec: <MODEL_NAME>

## 1. Scope and Context
- Target: <MODEL_NAME>, version <MODEL_VERSION>
- Environment: <SERVING_ENVIRONMENT>
- Out of scope: change of model structure or features (development spec)

## 2. Data Schema
- Live features: <FEATURE_TABLE>, columns and dtypes as in <SCHEMA_FILE>
- Measured target: <TARGET_TABLE>, joined to predictions by <KEY>
- Operations log: timestamp, model version, prediction, latency, error code

## 3. Behavior
- OR-001: The agent MUST deploy only a model version that passed validation or AC-005.
- OR-002: The agent MUST evaluate AC-001 to AC-004 every <INTERVAL>.
- OR-003: The agent MUST roll back to <PREVIOUS_VERSION> when AC-001 fails within <PERIOD> after a replacement.
- OR-004: The agent MUST start retraining when AC-001 or AC-002 fails and OR-003 does not apply.
- OR-005: The agent MUST replace the model only when the retrained model passes AC-005.
- OR-006: The agent MUST keep the current model and notify <OWNER> when AC-005 fails.
- OR-007: The agent MUST notify <OWNER> when no other rule covers the observed state.

## 4. Acceptance Criteria
- AC-001: <ERROR_METRIC> of the live predictions over <WINDOW> is at most <ERROR_LIMIT>.
- AC-002: <DRIFT_STATISTIC> against <REFERENCE_DATA> is at most <DRIFT_LIMIT>.
- AC-003: Latency at the <PERCENTILE> percentile is at most <LATENCY_LIMIT>.
- AC-004: Error rate over <WINDOW> is at most <ERROR_RATE_LIMIT>.
- AC-005: <ERROR_METRIC> of the retrained model on <REVALIDATION_DATA> is at most <REVALIDATION_LIMIT>.
```

OR 번호는 운영 요구사항이고 AC 번호는 합격 기준이다. Behavior 가 AC 번호로 실행 조건을 가리키므로, 한계값을 바꿀 때는 acceptance criteria 의 한 줄만 고친다. Control loop 의 기록에도 두 번호를 남기면 어떤 기준이 어떤 작업을 실행했는지 추적할 수 있다.

## 6. Related Methodologies

SDO 는 기존 운영 방법론을 operations spec 을 중심으로 묶은 것이다.

### 6.1 Existing Methodologies

기존 방법론과 SDO 의 관계는 아래 Table 5 이다.

Table 5. Existing methodologies and their relation to SDO

| #     | Methodology             | Core concept                        | Relation to SDO              | Source          |
| :---: | :---------------------: | :---------------------------------: | :--------------------------: | :-------------: |
| 1     | GitOps                  | 선언한 목표 상태를 기반으로 한 운영 | 기술 기반                    | [[5](#ref-5)]   |
| 2     | Declarative operations  | 원하는 운영 상태의 정의             | Operations spec 의 표현 방식 | [[3](#ref-3)]   |
| 3     | PaC                     | 정책의 code 화                      | 운영 제약조건의 표현         | [[6](#ref-6)]   |
| 4     | IaC                     | Infrastructure 의 code 화           | 운영 환경의 구현             | [[7](#ref-7)]   |
| 5     | MLOps                   | ML 시스템의 개발과 운영의 통합      | 적용 분야                    | [[8](#ref-8)]   |
| 6     | AIOps                   | AI 를 이용한 IT 운영의 자동화       | 운영 실행 수단               | [[9](#ref-9)]   |
| 7     | Intent-based operations | 달성 방법 없이 목표와 결과만 선언   | 유사한 방법론                | [[10](#ref-10)] |
| 8     | SRE                     | 서비스 신뢰성의 관리                | 합격 기준의 표현             | [[2](#ref-2)]   |

7 행의 출처는 network 관리에 한정된 정의이다. Intent 는 목표와 결과만 적고 달성 방법은 적지 않지만 [[10](#ref-10)], operations spec 은 behavior 에 대응 정책까지 적는다.

### 6.2 SDE and DevOps

SDE 는 DevOps 와 유사하다. SDD 와 SDO 를 합치면 개발과 운영이 하나의 순환으로 이어지고, 운영 결과가 다시 개발에 반영된다. 두 개념은 중심이 다르다. DevOps 의 중심은 조직의 문화와 일하는 방식이고 [[11](#ref-11)], SDE 의 중심은 spec 을 기준으로 한 agent 의 실행이다. 두 개념을 비교하면 아래 Table 6 이다.

Table 6. DevOps and SDE

| #     | Aspect     | DevOps                       | SDE                                   |
| :---: | :--------: | :--------------------------: | :-----------------------------------: |
| 1     | Scope      | 개발과 운영                  | 개발 (SDD) 과 운영 (SDO)              |
| 2     | Feedback   | 운영 결과를 개발에 반영      | 운영 결과를 두 spec 에 반영           |
| 3     | Focus      | 조직의 문화와 일하는 방식    | 판정 기준이 되는 두 spec              |
| 4     | Executor   | 개발팀과 운영팀, 자동화 도구 | Development agent 와 operations agent |
| 5     | Human role | 개발과 운영의 협업           | Spec 작성과 결과 검수                 |

1 행과 2 행은 같은 점이고, 3 행부터 5 행은 다른 점이다. SDE 는 팀 사이의 협업 문화를 정하지 않으므로 DevOps 를 대체하지 않고, DevOps 의 순환을 spec 과 agent 로 실행하는 한 방법이 된다.

AI/ML 시스템에서 SDE 와 범위가 가장 가까운 것은 MLOps 이다. MLOps 는 DevOps 의 원칙을 ML 시스템에 적용한 것이고, 자동으로 재학습하고 serving 하는 CT 를 더한다 [[8](#ref-8)]. SDO 의 재학습과 재검증 항목이 이 CT 에 해당한다.

## 7. Further Work

- **Operations spec 의 정책 검사 자동화**
    - 무엇을 하는가: Behavior 의 OR 항목을 PaC 규칙으로 옮겨, operations agent 가 작업을 실행하기 전에 규칙 위반을 검사한다.
    - 왜 지금인가: OPA 가 정책을 선언형 언어로 적고 여러 시스템에 같은 방식으로 적용하는 engine 을 제공한다 [[6](#ref-6)].
    - 무엇이 필요한가: OR 항목을 규칙으로 옮긴 파일과, agent 의 작업 요청을 규칙이 읽을 수 있게 적는 형식.

## References

<a id="ref-1"></a>
[1] Teijiz, H. (2026). [How Executable Operational Specifications Can Make Software Automation Verifiable](https://www.freecodecamp.org/news/executable-operational-specifications-software-automation/). freeCodeCamp.<br>
<a id="ref-2"></a>
[2] Jones, C., Wilkes, J., Murphy, N., & Smith, C. (2017). [Service Level Objectives](https://sre.google/sre-book/service-level-objectives/). *Site Reliability Engineering*, Google.<br>
<a id="ref-3"></a>
[3] The Kubernetes Authors. [Controllers](https://kubernetes.io/docs/concepts/architecture/controller/). Kubernetes Documentation.<br>
<a id="ref-4"></a>
[4] CNCF. [OpenGitOps](https://www.cncf.io/projects/opengitops/). CNCF Projects.<br>
<a id="ref-5"></a>
[5] OpenGitOps. [GitOps Principles](https://opengitops.dev/). Version 1.0.0.<br>
<a id="ref-6"></a>
[6] Open Policy Agent contributors. [Open Policy Agent (OPA)](https://www.openpolicyagent.org/docs/latest/). OPA Documentation.<br>
<a id="ref-7"></a>
[7] HashiCorp. [What is Terraform?](https://developer.hashicorp.com/terraform/intro). HashiCorp Developer.<br>
<a id="ref-8"></a>
[8] Kazmierczak, J., Salama, K., & Huerta, V. [MLOps: Continuous delivery and automation pipelines in machine learning](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning). Google Cloud Architecture Center.<br>
<a id="ref-9"></a>
[9] IBM. [What is AIOps?](https://www.ibm.com/think/topics/aiops). IBM Think.<br>
<a id="ref-10"></a>
[10] Clemm, A., Ciavaglia, L., Granville, L. Z., & Tantsura, J. (2022). [Intent-Based Networking - Concepts and Definitions](https://datatracker.ietf.org/doc/html/rfc9315). RFC 9315, IRTF.<br>
<a id="ref-11"></a>
[11] Amazon Web Services. [What is DevOps?](https://aws.amazon.com/devops/what-is-devops/). AWS.

---

## Appendix A. Terminology

### A.1 Glossary

- **acceptance criteria**: 결과가 spec 을 만족하는지 가르는 조건. SDO 에서는 지표, 한계값, 측정 기간으로 적는다.
- **control loop**: 관측한 상태를 목표 상태와 비교하고, 차이를 줄이는 작업을 되풀이하는 순환.
- **current state**: 관측한 시점의 시스템 상태.
- **desired state**: 시스템이 유지해야 할 상태로 선언한 값.
- **development agent**: Development spec 에 따라 설계, 구현, 검증을 실행하는 AI agent.
- **development spec**: Model 개발의 범위, data schema, 구조와 algorithm, 합격 기준을 적은 문서.
- **drift**: 운영 data 의 분포, 또는 feature 와 target 의 관계가 학습 data 와 달라지는 현상.
- **operational feedback**: 운영에서 관측한 결과 가운데 development spec 이나 operations spec 을 고치는 근거가 되는 기록.
- **operations agent**: Operations spec 에 따라 배포, 모니터링, 유지보수를 실행하는 AI agent.
- **operations spec**: 운영의 범위, 실시간 data 와 log 의 schema, 운영 절차와 대응 정책, 합격 기준을 적은 문서.
- **revalidation**: 재학습한 model 이 합격 기준을 만족하는지 배포 전에 다시 검사하는 작업.
- **rollback**: 운영 중인 model 을 이전 version 으로 되돌리는 작업.
- **SDD**: Development spec 을 기준으로 AI agent 가 시스템을 설계, 구현, 검증하는 개발 방법론.
- **SDE**: SDD 와 SDO 를 묶어, 개발과 운영을 모두 spec 을 기준으로 수행하는 상위 방법론.
- **spec**: 작업의 범위, data schema, 동작, 합격 기준을 적은 문서.
- **spec as source**: 구현과 운영이 어긋나면 spec 을 기준으로 판정하고, 변경도 spec 에 먼저 하는 원칙.

### A.2 Abbreviations

- **AC**: Acceptance Criterion
- **AI**: Artificial Intelligence
- **AIOps**: Artificial Intelligence for IT Operations
- **CNCF**: Cloud Native Computing Foundation
- **CT**: Continuous Training
- **DevOps**: Development and Operations
- **IaC**: Infrastructure as Code
- **IT**: Information Technology
- **ML**: Machine Learning
- **MLOps**: Machine Learning Operations
- **OPA**: Open Policy Agent
- **OR**: Operational Requirement
- **PaC**: Policy as Code
- **SDD**: Spec-Driven Development
- **SDE**: Spec-Driven Engineering
- **SDO**: Spec-Driven Operations
- **SLI**: Service Level Indicator
- **SLO**: Service Level Objective
- **SRE**: Site Reliability Engineering
