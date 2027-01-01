# Spec-Driven Operations (SDO)
Version 15 | Created: 2026-12-31 | Updated: 2026-12-31 23:10 CST<br>
총 416 줄 | 읽기 약 20 분 | 이해 약 1 시간 (이공계 학부 4학년 기준)

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Taxonomy and its Hierarchy](#3-taxonomy-and-its-hierarchy)
    - [3.1 Comparison](#31-comparison)
- [4. SDO Framework](#4-sdo-framework)
    - [4.1 Spec Components](#41-spec-components)
    - [4.2 Behavior Items](#42-behavior-items)
    - [4.3 Operations Cycle](#43-operations-cycle)
    - [4.4 Operations Skills](#44-operations-skills)
    - [4.5 Autonomy Levels](#45-autonomy-levels)
    - [4.6 Minimum File Structure](#46-minimum-file-structure)
- [5. Benchmarking](#5-benchmarking)
    - [5.1 Cases](#51-cases)
    - [5.2 Findings](#52-findings)
- [6. Comparison with Related Technologies](#6-comparison-with-related-technologies)
    - [6.1 AgenticOps](#61-agenticops)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
    - [A.1 Glossary](#a1-glossary)
    - [A.2 Abbreviations](#a2-abbreviations)

## 1. Purpose

**Problem Statement**:

- Spec-Driven Development (SDD) 의 개발 spec 과 연결되는 운영 spec 인 Spec-Driven Operations (SDO) 가 필요하다.

**Goal**:

1. SDE 의 분류에서 SDD 와 SDO 의 역할을 분리하여 정의한다.
2. SDO 의 실행 체계를 만든다.
3. SDO 의 benchmarking 을 한다.
4. SDO 를 기존 관련 기술과 비교한다.

**Non-Goal**:

- SDD 의 개발 절차는 다루지 않으며, [SDD 문서](https://github.com/ykim2718/AIML/blob/main/AIOps/Spec-Driven-Development/spec-driven-development-ko.md) 를 참조한다 [[1](#ref-1)].
- Benchmarking 한 제품의 설치, 설정, 성능 측정은 다루지 않는다.
- 특정 시스템의 설계는 다루지 않는다.

## 2. Summary

1. SDD 는 development spec 으로 시스템을 개발하고 검증하며, SDO 는 operations spec 으로 그 시스템을 배포하고 운영한다 ([꼭지 3](#3-taxonomy-and-its-hierarchy)).
2. SDO 의 핵심은 실행 가능한 spec, spec 에 의해 통제되는 실행, 지속적인 검증의 세 가지이다. Operations agent 는 spec 이 허용하는 범위에서 대응을 고르고, 실행한 결과를 acceptance criteria 로 검증한다 ([꼭지 4](#4-sdo-framework)).
3. Benchmarking 한 네 사례는 SDO 의 다섯 특징 가운데 일부를 각각 갖추고 있으나, 모두 갖춘 사례는 확인되지 않았다 ([5.2](#52-findings)).
4. SDO 는 기존 기술을 역할에 따라 통합하여 활용하며, AgenticOps 를 spec 기반으로 구현하는 방법론이다 ([꼭지 6](#6-comparison-with-related-technologies)).

## 3. Taxonomy and its Hierarchy

> **Definition: SDO**<br>
> Development spec 과 연결된 operations spec 을 기준으로, AI agent 가 시스템의 배포, 실행, 모니터링, 유지보수를 수행하고 그 결과를 계속 검증하는 운영 방법론이다.

SDE 의 대상은 spec 으로 개발하고 운영하는 모든 시스템이며, web 서비스, data 처리 program, 장비 제어 software, AI/ML model 이 그 예이다. SDD 와 SDO 는 spec 을 기준으로 한 역할 분담이다. SDD 는 development spec 을 기준으로 개발을 맡고, SDO 는 operations spec 을 기준으로 운영을 맡는다. 재검증처럼 두 역할에 모두 필요한 작업도 있다. 이 구분에 spec 의 요소를 둘째 축으로 더하면 아래 [Fig 1](#fig-1) 이다.

<img src="spec-driven-operations-ko_fig/fig1.svg" width="606" style="max-width: 100%;" alt="Fig 1">

<a id="fig-1"></a>
Fig 1. Two axes of SDE

두 축은 서로 독립이다. SDD 와 SDO 는 SDD 문서가 정한 네 요소 [[1](#ref-1)] 로 spec 을 쓰고, 내용만 다르다.

SDE, SDD, SDO 의 계층은 아래 [Fig 2](#fig-2) 이다.

<img src="spec-driven-operations-ko_fig/fig2.svg" width="606" style="max-width: 100%;" alt="Fig 2">

<a id="fig-2"></a>
Fig 2. Hierarchy of SDE, SDD and SDO

SDE 는 SDD 와 SDO 를 묶는 상위 방법론이고, 둘은 spec as source 라는 원칙을 함께 쓴다. SDD 의 결과인 validated system 은 SDO 가 배포할 대상이 된다. SDO 의 결과인 operational feedback 은 두 spec 을 고치는 근거가 된다.

SDO 와 SDE 의 이름, 두 축, SDO 의 실행 체계는 이 문서의 자체 제안이다. 2026-12-31 에 웹에서 찾은 문서 가운데 SDO 를 독립된 방법론으로 정의한 표준은 없었다.

### 3.1 Comparison

SDD 와 SDO 의 역할은 아래 Table 1 이다.

Table 1. Roles of SDD and SDO

| #     | Aspect            | SDD                    | SDO                            |
| :---: | :---------------: | :--------------------: | :----------------------------: |
| 1     | Scope             | 개발과 검증            | 배포, 실행, 모니터링, 유지보수 |
| 2     | Source            | Development spec       | Operations spec                |
| 3     | Executor          | Development agent      | Operations agent               |
| 4     | Key question      | Spec 대로 개발되었는가 | Spec 대로 운영되고 있는가      |
| 5     | Verification time | 구현을 마칠 때         | 운영하는 동안 계속             |
| 6     | Output            | Validated system       | Operational feedback           |

운영 중인 시스템의 변경은 승인된 변경 범위와 재검증 기준으로 역할을 나눈다. Operations spec 에 승인된 변경 범위 안에 있고 재검증 기준으로 합격을 판정할 수 있는 변경은 SDO 가 맡는다. 그 범위를 벗어나거나 새로운 합격 기준이 필요한 변경은 SDD 가 맡는다.

## 4. SDO Framework

SDO 의 핵심은 아래 세 가지이다.

```math
\mathrm{SDO} =
\begin{cases}
\mathrm{Executable\ Spec} \\
\mathrm{Spec\text{-}constrained\ Execution} \\
\mathrm{Continuous\ Verification}
\end{cases}
```

- **Executable Spec**: 실행 가능한 spec 이다. Code 와 operations agent 가 읽어 판정과 실행에 바로 쓴다.
- **Spec-constrained Execution**: Spec 에 의해 통제되는 실행이다. Operations agent 는 spec 이 허용하는 범위에서만 판단하고 행동한다.
- **Continuous Verification**: 지속적인 검증이다. 운영 상태와 실행한 작업의 결과를 acceptance criteria 로 계속 판정한다.

Operations spec 은 담당자가 쓰고 승인하며, 실행은 operations agent 가 맡는다.

### 4.1 Spec Components

Operations spec 의 네 요소와 development spec 의 연결은 아래 Table 2 이다.

Table 2. Operations spec linked to the development spec

| #     | Component           | Development spec        | Operations spec                          | Link                         |
| :---: | :-----------------: | :---------------------: | :--------------------------------------: | :--------------------------: |
| 1     | Scope and Context   | 개발 범위와 목적        | 운영 범위와 환경                         | Validated system 의 version  |
| 2     | Data Schema         | 시스템이 읽고 쓰는 data | 실시간 data 와 운영 log                  | Data 의 이름과 형식          |
| 3     | Behavior            | 시스템의 기능과 동작    | 운영 절차, 대응 정책, agent 의 행동 범위 | 운영 중에 유지할 기능과 동작 |
| 4     | Acceptance Criteria | 개발 결과의 합격 기준   | 운영 환경에 맞게 따로 정한 합격 기준     | 참고값으로 쓰는 검증 성능    |

Operations spec 은 특정 제품에 묶이지 않는 text 파일로 적고 version 을 관리한다. Link 열은 operations spec 을 쓸 때 development spec 과 그 검증 결과에서 가져오는 항목이며, development spec 이 바뀌면 이 항목부터 확인한다. 개발의 성능 기준은 운영 기준으로 그대로 쓰지 않는다. 운영 환경의 data 와 부하가 개발 환경과 다르기 때문이다. Acceptance criteria 는 지표, 한계값, 측정 기간을 함께 적어, code 로 합격 여부를 계산할 수 있게 한다.

### 4.2 Behavior Items

Behavior 항목은 아래 Table 3 이다.

Table 3. Behavior items of an operations spec

| #     | Item                         | Content of the spec                                          |
| :---: | :--------------------------: | :----------------------------------------------------------: |
| 1     | Deployment                   | 배포할 version 과 배포 조건                                  |
| 2     | Serving                      | 요청 처리 방식과 지연, 오류에 대한 대응                      |
| 3     | Monitoring                   | 계산할 지표와 측정 간격                                      |
| 4     | Deviation detection          | 비교할 기준과 판정 방법                                      |
| 5     | Maintenance and revalidation | 승인된 변경 범위, 유지보수의 실행 조건, 재검증의 기준과 절차 |
| 6     | Replacement and rollback     | 교체 조건, 되돌아갈 version, 안전 모드와 운영 중단의 조건    |
| 7     | Incident management          | 알림 대상과 담당자에게 넘기는 조건                           |

운영 상태의 한계값은 acceptance criteria 에만 적고, behavior 항목은 그 기준을 가리킨다. 항목마다 실행 방법뿐 아니라 agent 의 판단 및 행동 범위와 승인이 필요한 작업도 적는다.

재검증에 합격한 version 으로만 교체한다. 합격하지 못하면 운영 중인 version 의 상태에 따라 대응한다. 운영 중인 version 이 acceptance criteria 를 만족하면 그대로 유지하고, 그 version 도 불량이면 안전 모드 (safe mode) 로 바꾸거나 운영을 중단한다. 두 경우 모두 담당자에게 알린다.

AI/ML model 을 예로 들면 4 행은 drift 의 판정이고 5 행은 재학습이다. Model 구조를 바꾸지 않고 재학습해도 성능과 동작이 크게 달라질 수 있으므로, 구조의 변경 여부만으로 SDD 와 SDO 를 구분하지 않는다. 승인된 재학습 정책과 변경 범위 안의 재학습은 SDO 가, 이를 벗어난 재학습은 SDD 가 맡는다.

### 4.3 Operations Cycle

Behavior 항목을 실행하는 순서는 아래 [Fig 3](#fig-3) 이다.

<img src="spec-driven-operations-ko_fig/fig3.svg" width="606" style="max-width: 100%;" alt="Fig 3">

<a id="fig-3"></a>
Fig 3. Closed-loop SDO execution cycle

각 단계의 작업과 실행 주체는 아래 Table 4 이다.

Table 4. Stages of the operations cycle

| #     | Stage     | Work                            | Executor              |
| :---: | :-------: | :-----------------------------: | :-------------------: |
| 1     | Observe   | 실시간 data 와 운영 log 의 수집 | Code                  |
| 2     | Evaluate  | Acceptance criteria 의 판정     | Code                  |
| 3     | Diagnose  | 이상의 원인 분석                | Code / AI agent       |
| 4     | Plan      | 대응 방법의 결정                | Code / AI agent       |
| 5     | Authorize | 권한과 승인 여부의 판정         | Policy engine / Human |
| 6     | Execute   | 운영 작업의 실행                | Tool / API            |
| 7     | Verify    | 작업의 성공과 복구 여부의 검증  | Code                  |
| 8     | Record    | 운영 이력의 기록                | Code                  |

AI agent 의 판단은 Diagnose 와 Plan 에만 쓰고, 나머지 단계는 code, policy engine, 담당자, tool 이 맡는다.

- **Evaluate**: 기준을 만족하면 (Normal) 바로 Record 로 가고, 벗어나면 (Violation) Diagnose 로 간다.
- **Authorize**: Policy & Approval 의 판정이다. Spec 이 허용한 작업은 (Allowed) 바로 실행하고, 검토가 필요한 작업은 (Review) 담당자의 검토인 Human Review 에서 승인을 받은 뒤 실행한다. 승인받지 못한 작업은 실행하지 않고 기록한다.
- **Verify**: 실행한 뒤 acceptance criteria 로 다시 판정한다. 복구되지 않으면 (Failed) 이전 version 으로 되돌리거나 담당자에게 넘긴다 (Rollback / Escalate).
- **Record**: 배포된 version, 관측값, 판정, 원인, 실행한 작업, 검증 결과를 spec 의 version 과 함께 operational feedback 으로 기록한다.

Spec 을 읽는 Read 는 순환에 넣지 않고, 초기화할 때와 spec 이 바뀔 때 실행한다.

담당자는 operational feedback 을 근거로 spec 을 고친다. 운영 절차나 한계값의 문제이면 operations spec 을, 시스템의 기능이나 구조의 문제이면 development spec 을 고친다.

### 4.4 Operations Skills

Operations agent 가 모든 운영 방법을 하나의 prompt 로 수행하지 않도록, 운영 방법을 재사용 가능한 skill 로 나눈다. AI/ML 시스템의 skill 은 아래 Table 5 이다.

Table 5. Operations skills

| #     | Skill               | Function                            | Output                |
| :---: | :-----------------: | :---------------------------------: | :-------------------: |
| 1     | Spec Interpretation | Operations spec 의 분석             | Execution plan        |
| 2     | System Diagnosis    | 장애의 원인 분석                    | Root cause candidates |
| 3     | Drift Diagnosis     | Data 와 model 의 drift 분석         | Diagnosis report      |
| 4     | Model Retraining    | Model 의 재학습                     | Model candidate       |
| 5     | Model Revalidation  | Model 의 재검증                     | Validation report     |
| 6     | Deployment          | 승인된 시스템의 배포                | Deployment result     |
| 7     | Recovery            | 재시작과 rollback                   | Recovery result       |
| 8     | Spec Improvement    | 운영 결과에 근거한 spec 개선의 제안 | Spec patch            |

3, 4, 5 행은 AI/ML model 에만 쓰고, 나머지는 모든 시스템에 쓴다. Spec patch 는 제안이며, 담당자가 승인해야 spec 에 반영한다. Skill 은 SDD 의 development skill 과 공유할 수 있다. 예를 들어 Model Revalidation 은 개발 단계와 운영 단계에서 모두 쓴다.

### 4.5 Autonomy Levels

Operations agent 의 자율성은 아래 Table 6 의 세 수준으로 나눈다.

Table 6. Autonomy levels of the operations agent

| #     | Level | Execution mode           | Description                                             |
| :---: | :---: | :----------------------: | :-----------------------------------------------------: |
| 1     | L1    | Rule-based               | Spec 에 정의된 대응을 code 로 실행                      |
| 2     | L2    | Spec-constrained Agentic | Spec 이 허용하는 범위에서 agent 가 대응을 선택          |
| 3     | L3    | Human-approved Agentic   | Agent 가 새로운 대응을 제안하고 담당자가 승인한 뒤 실행 |

SDO 에서 AI agent 를 활용하는 핵심 영역은 L2 이다. 모든 대응을 미리 정의할 수 있다면 AI agent 를 쓸 필요가 줄어들고, 모든 판단을 AI agent 에 맡기면 spec 을 기준으로 한다는 특성이 약해진다. 따라서 spec 은 실행 방법뿐 아니라 agent 의 판단 및 행동 범위도 정의해야 한다.

### 4.6 Minimum File Structure

SDO 를 Git repository 에서 구현할 때 시작할 수 있는 최소 구조는 아래와 같다.

```text
project/
├── specs/
│   ├── development-spec.yaml
│   ├── operations-spec.yaml
│   └── operations-schema.json
├── sdo/
│   ├── orchestrator.py
│   ├── evaluator.py
│   ├── policy_engine.py
│   ├── agent.py
│   ├── executor.py
│   └── verifier.py
└── skills/
    ├── diagnose/
    │   └── SKILL.md
    ├── retrain/
    │   └── SKILL.md
    └── recover/
        └── SKILL.md
```

`specs/` 는 두 spec 과 operations spec 의 형식을 검사하는 schema, `sdo/` 는 운영 순환을 실행하는 code, `skills/` 는 operations agent 의 skill 을 둔다. 최초 구현에서는 Kubernetes, Temporal 같은 복잡한 infrastructure 를 도입하지 않고 Python, YAML, Pydantic, scheduler, LLM API 만으로 SDO 의 기본적인 실행 가능성을 검증할 수 있다.

## 5. Benchmarking

Benchmarking 의 대상은 공식 문서에서 SDO 의 아래 다섯 특징 가운데 둘 이상이 확인되는 사례이다. 다섯 특징은 [꼭지 3](#3-taxonomy-and-its-hierarchy) 의 정의와 [꼭지 4](#4-sdo-framework) 의 실행 체계에서 뽑았다.

1. **Declared criteria**: 운영의 목표나 기준을 미리 선언한다.
2. **Continuous comparison**: 운영 중인 상태를 관측하여 목표나 기준과 계속 비교한다.
3. **Automatic response**: 이상이 있으면 정해진 대응을 자동으로 실행한다.
4. **AI execution**: AI 가 운영 작업을 실행한다.
5. **Development link**: 운영을 development spec 이나 개발의 결과와 연결한다.

### 5.1 Cases

네 사례를 SDO 의 특징과 대조하면 아래 Table 7 이다. `O` 는 인용한 문서에서 확인된 특징이고, `-` 는 확인되지 않은 특징이다.

Table 7. Public cases against the SDO traits

| #     | Case                    | Spec                   | Declared criteria | Continuous comparison | Automatic response | AI execution | Development link | Source                      |
| :---: | :---------------------: | :--------------------: | :---------------: | :-------------------: | :----------------: | :----------: | :--------------: | :-------------------------: |
| 1     | Argo Rollouts           | AnalysisTemplate       | O                 | O                     | O                  | -            | -                | [[2](#ref-2)]               |
| 2     | SageMaker Model Monitor | constraints.json       | O                 | O                     | -                  | -            | O                | [[3](#ref-3)] [[4](#ref-4)] |
| 3     | Azure SRE Agent         | Incident response plan | -                 | -                     | O                  | O            | -                | [[5](#ref-5)] [[6](#ref-6)] |
| 4     | AI-DLC Operations Agent | SLO 와 runbook         | O                 | O                     | -                  | O            | O                | [[7](#ref-7)]               |

1 행은 배포 중의 측정값이 성공 조건을 벗어나면 배포를 중단한다. 2 행은 data 가 제약을 벗어나면 알림을 보내며, 신규 고객을 받지 않는 제품이다. 3 행은 장애가 들어오면 AI agent 가 원인을 조사하고, 설정에 따라 승인을 받거나 승인 없이 완화 작업을 실행한다. 4 행은 AI agent 가 SLO 를 추적하고 경보와 runbook 을 만든다.

### 5.2 Findings

다섯 특징을 모두 갖춘 사례는 확인되지 않았다. Development link 는 두 사례에서 확인되었으며, 방향은 서로 반대이다. SageMaker Model Monitor 는 개발에 쓴 data 에서 운영 기준을 만들고 [[3](#ref-3)], AI-DLC Operations Agent 는 운영 결과를 다음 개발로 보낸다 [[7](#ref-7)]. SDO 는 두 방향을 모두 갖춘다.

사례에서 확인해 SDO 의 실행 체계에 반영한 방법은 아래 Table 8 이다.

Table 8. Practices adopted from the cases

| #     | Case                    | Practice                              | Place in SDO               |
| :---: | :---------------------: | :-----------------------------------: | :------------------------: |
| 1     | Argo Rollouts           | 지표와 성공 조건을 한 파일에 기록     | Acceptance criteria        |
| 2     | SageMaker Model Monitor | 학습 data 에서 운영 기준을 도출       | Development spec 과의 연결 |
| 3     | Azure SRE Agent         | 조건마다 승인 실행과 자율 실행을 선택 | Autonomy level             |
| 4     | AI-DLC Operations Agent | 운영 결과를 다음 개발의 근거로 전달   | Operational feedback       |

## 6. Comparison with Related Technologies

관련 기술은 SDO 의 실행 체계에서 맡을 수 있는 역할을 기준으로 선정했다. SDO 는 이 기술들을 대체하지 않고, 역할에 따라 통합하여 활용한다. 선정한 아홉 기술의 역할은 아래 Table 9 이다.

Table 9. Enabling technologies for SDO

| #     | Technology              | Role in SDO                      | Applied to          | Source                          |
| :---: | :---------------------: | :------------------------------: | :-----------------: | :-----------------------------: |
| 1     | GitOps                  | 선언된 상태와 실제 상태의 동기화 | Deployment          | [[8](#ref-8)]                   |
| 2     | Intent-based operations | 목표 기반 운영과 정책 실행       | Policy              | [[9](#ref-9)]                   |
| 3     | SRE                     | 운영 품질 지표와 장애 대응       | Acceptance criteria | [[10](#ref-10)]                 |
| 4     | MLOps                   | Model 의 배포, 모니터링, 재학습  | Model lifecycle     | [[11](#ref-11)]                 |
| 5     | AIOps                   | 이상 탐지와 원인 분석            | Diagnosis           | [[12](#ref-12)]                 |
| 6     | AgenticOps              | 자율적 판단과 도구 실행          | Operations agent    | [[13](#ref-13)] [[14](#ref-14)] |
| 7     | Policy as Code          | 실행 권한과 제약 조건의 검증     | Authorization       | [[15](#ref-15)]                 |
| 8     | Workflow orchestration  | 운영 절차의 자동화               | Execution cycle     | [[16](#ref-16)]                 |
| 9     | Observability           | 시스템 상태의 관측               | Monitoring          | [[17](#ref-17)]                 |

Source 열은 기술의 기능을 확인한 출처이고, SDO 에서의 역할은 이 문서의 제안이다. GitOps, SRE, MLOps, AIOps 는 적용 범위가 넓으므로, 표에 적지 않은 기능이 그 기술에 없다는 뜻은 아니다.

- **Policy as Code**: Operations spec 에 정의된 실행 조건과 권한을 program 으로 강제한다. AI agent 가 spec 을 위반하는 작업을 실행하지 못하게 한다.
- **Workflow orchestration**: 운영 작업의 순서, 의존성, 재시도, 실패 처리, 실행 상태를 관리한다.
- **Observability**: Metric, log, trace 를 수집하여 시스템 상태를 판정하고 장애 원인을 분석할 수 있게 한다.

DevOps 는 개발과 운영을 모두 다루므로 SDE 전체와 비교한다. DevOps 와 SDE 는 개발과 운영을 하나의 순환으로 잇고, 운영 결과를 다시 개발에 반영한다는 점에서 유사하다. DevOps 의 중심은 조직의 문화와 일하는 방식이고 [[18](#ref-18)], SDE 의 중심은 spec 을 기준으로 한 agent 의 실행이다.

### 6.1 AgenticOps

AgenticOps 는 기존 시스템의 유지보수에 AI agent 를 쓰는 운영이며 [[13](#ref-13)], AI Agentic Operation 이라고도 한다. AgenticOps 와 SDO 를 비교하면 아래 Table 10 이다.

Table 10. AgenticOps and SDO

| #     | Aspect       | AgenticOps              | SDO                                 | Source          |
| :---: | :----------: | :---------------------: | :---------------------------------: | :-------------: |
| 1     | Decision     | 운영 증거와 정책 기반   | 승인된 spec 과 운영 증거 기반       | [[14](#ref-14)] |
| 2     | Execution    | 허용된 권한 안에서 대응 | Spec 이 정의한 행동 범위에서 대응   | [[14](#ref-14)] |
| 3     | Verification | 운영 결과의 검증        | Spec 의 acceptance criteria 로 검증 | [[19](#ref-19)] |

Source 열은 AgenticOps 열의 출처이다. 비교의 결론은 아래와 같다.

> SDO is a specification-driven approach to agentic operations, in which operational objectives, execution constraints, and acceptance criteria are explicitly defined and linked to the development specification.

즉 SDO 는 AgenticOps 와 경쟁하는 별개의 기술이 아니라 AgenticOps 를 spec 기반으로 구현하는 방법론으로 볼 수 있으며, 이는 이 문서의 해석이다. 🥑

## References

<a id="ref-1"></a>
[1] yRocket. [Spec-Driven Development (SDD)](https://github.com/ykim2718/AIML/blob/main/AIOps/Spec-Driven-Development/spec-driven-development-ko.md). GitHub.<br>
<a id="ref-2"></a>
[2] Argo Project. [Analysis & Progressive Delivery](https://github.com/argoproj/argo-rollouts/blob/master/docs/features/analysis.md). GitHub.<br>
<a id="ref-3"></a>
[3] Amazon Web Services. [Data and model quality monitoring with Amazon SageMaker Model Monitor](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor.html). Amazon SageMaker AI Developer Guide.<br>
<a id="ref-4"></a>
[4] Amazon Web Services. [Schema for Constraints (constraints.json file)](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-byoc-constraints.html). Amazon SageMaker AI Developer Guide.<br>
<a id="ref-5"></a>
[5] Microsoft. [Incident Response Plans in Azure SRE Agent](https://learn.microsoft.com/en-us/azure/sre-agent/incident-response-plans). Microsoft Learn.<br>
<a id="ref-6"></a>
[6] Microsoft. [Run Modes in Azure SRE Agent](https://learn.microsoft.com/en-us/azure/sre-agent/run-modes). Microsoft Learn.<br>
<a id="ref-7"></a>
[7] AWS Labs. [Operations Agent](https://awslabs.github.io/aidlc-workflows/guide/agents/operations-agent/). AI-DLC Workflows.<br>
<a id="ref-8"></a>
[8] OpenGitOps. [GitOps Principles](https://opengitops.dev/). Version 1.0.0.<br>
<a id="ref-9"></a>
[9] Clemm, A., Ciavaglia, L., Granville, L. Z., & Tantsura, J. (2022). [Intent-Based Networking - Concepts and Definitions](https://datatracker.ietf.org/doc/html/rfc9315). RFC 9315, IRTF.<br>
<a id="ref-10"></a>
[10] Jones, C., Wilkes, J., Murphy, N., & Smith, C. (2017). [Service Level Objectives](https://sre.google/sre-book/service-level-objectives/). *Site Reliability Engineering*, Google.<br>
<a id="ref-11"></a>
[11] Kazmierczak, J., Salama, K., & Huerta, V. [MLOps: Continuous delivery and automation pipelines in machine learning](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning). Google Cloud Architecture Center.<br>
<a id="ref-12"></a>
[12] IBM. [What is AIOps?](https://www.ibm.com/think/topics/aiops). IBM Think.<br>
<a id="ref-13"></a>
[13] Wang, Z., Pei, C., Liu, Y., et al. (2026). [Agent System Operations: Categorization, Challenges, and Future Directions](https://arxiv.org/abs/2606.01581). arXiv:2606.01581.<br>
<a id="ref-14"></a>
[14] Zhao, H., Qian, W., Yin, J., & Deng, S. (2026). [From AIOps Pipelines to Agentic Service Operations: A Survey of Capability, Authority, and Evidence](https://arxiv.org/abs/2611.21620). arXiv:2611.21620.<br>
<a id="ref-15"></a>
[15] Open Policy Agent. [Open Policy Agent (OPA)](https://www.openpolicyagent.org/docs).<br>
<a id="ref-16"></a>
[16] Amazon Web Services. [Handling errors in Step Functions workflows](https://docs.aws.amazon.com/step-functions/latest/dg/concepts-error-handling.html). AWS Step Functions Developer Guide.<br>
<a id="ref-17"></a>
[17] OpenTelemetry. [Observability primer](https://opentelemetry.io/docs/concepts/observability-primer/).<br>
<a id="ref-18"></a>
[18] Amazon Web Services. [What is DevOps?](https://aws.amazon.com/devops/what-is-devops/). AWS.<br>
<a id="ref-19"></a>
[19] Vaccaro, J. (2026). [From signal to action: The next step in Cisco AgenticOps](https://blogs.cisco.com/networking/from-signal-to-action-the-next-step-in-cisco-agenticops). Cisco Blogs.

---

## Appendix A. Terminology

### A.1 Glossary

- **acceptance criteria**: 결과가 spec 을 만족하는지 가르는 조건.
- **AgenticOps**: 기존 시스템의 유지보수에 AI agent 를 쓰는 운영. AI Agentic Operation 이라고도 한다.
- **benchmarking**: 공개된 사례를 같은 항목으로 대조하여, 갖춘 것과 빠진 것을 가리는 조사.
- **development agent**: Development spec 에 따라 설계, 구현, 검증을 실행하는 AI agent.
- **development spec**: 개발의 범위, data schema, 기능과 동작, 합격 기준을 적은 문서.
- **drift**: 운영 data 의 분포, 또는 feature 와 target 의 관계가 학습 data 와 달라지는 현상.
- **observability**: 외부로 내보내는 metric, log, trace 로 시스템의 내부 상태를 알 수 있는 성질.
- **operational feedback**: 운영 순환에서 남긴 관측값, 판정, 작업, 검증 결과의 기록. 두 spec 을 고치는 근거가 된다.
- **operations agent**: Operations spec 에 따라 배포, 실행, 모니터링, 유지보수를 맡는 AI agent.
- **operations spec**: 운영의 범위, 실시간 data 와 log 의 schema, 운영 절차와 대응 정책, agent 의 행동 범위, 합격 기준을 적은 문서.
- **Policy as Code**: 실행 조건과 권한을 code 로 적어 program 이 판정하게 하는 방법.
- **revalidation**: 변경한 시스템이 합격 기준을 만족하는지 교체 전에 다시 검사하는 작업.
- **rollback**: 운영 중인 시스템을 이전 version 으로 되돌리는 작업.
- **runbook**: 정해진 운영 상황에서 실행할 절차를 적은 문서나 script.
- **safe mode**: 기능을 줄이고 위험한 동작을 막은 채로 운영하는 상태.
- **SDD**: Development spec 을 기준으로 AI agent 가 시스템을 설계, 구현, 검증하는 개발 방법론.
- **SDE**: SDD 와 SDO 를 묶어, 개발과 운영을 모두 spec 을 기준으로 수행하는 상위 방법론.
- **skill**: 한 가지 운영 방법의 절차와 출력을 적어 agent 가 재사용하는 단위.
- **SLO**: 서비스 수준의 지표가 지켜야 할 목표값이나 범위.
- **spec**: 작업의 범위, data schema, 동작, 합격 기준을 적은 문서.
- **spec as source**: 구현과 운영이 어긋나면 spec 을 기준으로 판정하고, 변경도 spec 에 먼저 하는 원칙.
- **validated system**: Development spec 의 합격 기준을 만족한 시스템.
- **workflow orchestration**: 여러 작업의 순서, 의존성, 재시도, 실행 상태를 관리하는 기술.

### A.2 Abbreviations

- **AgenticOps**: Agentic Operations
- **AI**: Artificial Intelligence
- **AI-DLC**: AI-Driven Development Life Cycle
- **AIOps**: Artificial Intelligence for IT Operations
- **API**: Application Programming Interface
- **DevOps**: Development and Operations
- **LLM**: Large Language Model
- **ML**: Machine Learning
- **MLOps**: Machine Learning Operations
- **SDD**: Spec-Driven Development
- **SDE**: Spec-Driven Engineering
- **SDO**: Spec-Driven Operations
- **SLO**: Service Level Objective
- **SRE**: Site Reliability Engineering
