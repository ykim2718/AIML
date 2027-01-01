# Spec-Driven Operations (SDO)
Version 11 | Created: 2026-12-31 | Updated: 2026-12-31 18:36 CST<br>
총 294 줄 | 읽기 약 10 분 | 이해 약 0.5 시간 (이공계 학부 4학년 기준)

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Taxonomy and its Hierarchy](#3-taxonomy-and-its-hierarchy)
    - [3.1 Comparison](#31-comparison)
- [4. SDO Framework](#4-sdo-framework)
    - [4.1 Spec Components](#41-spec-components)
    - [4.2 Behavior Items](#42-behavior-items)
    - [4.3 Operations Cycle](#43-operations-cycle)
- [5. Benchmarking](#5-benchmarking)
    - [5.1 Cases](#51-cases)
    - [5.2 Findings](#52-findings)
- [6. Comparison with Related Technologies](#6-comparison-with-related-technologies)
    - [6.1 AI Agentic Operation](#61-ai-agentic-operation)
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
2. SDO 의 실행 체계에서는 담당자가 네 요소의 operations spec 을 쓰고, operations agent 가 그 spec 의 일곱 가지 behavior 항목을 다섯 단계의 운영 순환으로 실행한다 ([꼭지 4](#4-sdo-framework)).
3. Benchmarking 한 네 사례는 SDO 의 네 특징 가운데 일부를 각각 갖추고 있으나, 모두 갖춘 사례는 확인되지 않았다 ([5.2](#52-findings)).
4. SDO 는 GitOps, intent-based operations, SRE, MLOps, AIOps, AI Agentic Operation 과 유사하며, 운영 기준을 development spec 과 연결한다는 점에서 다르다 ([꼭지 6](#6-comparison-with-related-technologies)).

## 3. Taxonomy and its Hierarchy

> **Definition: SDO**<br>
> 시스템의 배포, 실행, 모니터링, 유지보수와 지속적인 운영 검증을 spec 을 기준으로 수행하는 방법론이다.

SDE 의 대상은 spec 으로 개발하고 운영하는 모든 시스템이며, web 서비스, data 처리 program, 장비 제어 software, AI/ML model 이 그 예이다. SDE 의 작업은 판정 기준이 되는 spec 에 따라 둘로 나뉜다. Development spec 으로 판정하는 작업이 SDD, operations spec 으로 판정하는 작업이 SDO 이다. 모든 작업을 두 spec 가운데 하나로만 판정하므로, 두 범주는 겹치지 않고 빠진 작업도 없다. 이 구분에 spec 의 요소를 둘째 축으로 더하면 아래 [Fig 1](#fig-1) 이다.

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

운영 중인 시스템의 변경은 development spec 을 바꾸는가에 따라 역할이 갈린다. 설정 변경이나 재시작처럼 development spec 을 그대로 두는 변경은 SDO 이고, 기능이나 구조를 바꾸는 변경은 SDD 이다.

## 4. SDO Framework

SDO 의 실행 체계는 실행의 기준인 operations spec, 실행할 작업인 behavior 항목, 실행의 순서인 운영 순환으로 이루어진다. Operations spec 은 담당자가 쓰고 승인하며, 실행은 operations agent 가 맡는다.

### 4.1 Spec Components

Operations spec 의 네 요소와 development spec 의 연결은 아래 Table 2 이다.

Table 2. Operations spec linked to the development spec

| #     | Component           | Development spec        | Operations spec         | Link                         |
| :---: | :-----------------: | :---------------------: | :---------------------: | :--------------------------: |
| 1     | Scope and Context   | 개발 범위와 목적        | 운영 범위와 환경        | Validated system 의 version  |
| 2     | Data Schema         | 시스템이 읽고 쓰는 data | 실시간 data 와 운영 log | Data 의 이름과 형식          |
| 3     | Behavior            | 시스템의 기능과 동작    | 운영 절차와 대응 정책   | 운영 중에 유지할 기능과 동작 |
| 4     | Acceptance Criteria | 개발 결과의 합격 기준   | 운영 상태의 합격 기준   | 검증에서 얻은 성능           |

Operations spec 은 특정 제품에 묶이지 않는 text 파일로 적고 version 을 관리한다. Link 열은 operations spec 이 development spec 과 그 검증 결과에서 그대로 받는 항목이다. Development spec 이 바뀌면 link 열의 항목부터 operations spec 을 고친다. Acceptance criteria 는 지표, 한계값, 측정 기간을 함께 적어, operations agent 가 합격 여부를 계산할 수 있게 한다.

### 4.2 Behavior Items

Behavior 항목은 아래 Table 3 이다.

Table 3. Behavior items of an operations spec

| #     | Item                         | Content of the spec                     |
| :---: | :--------------------------: | :-------------------------------------: |
| 1     | Deployment                   | 배포할 version 과 배포 조건             |
| 2     | Serving                      | 요청 처리 방식과 지연, 오류에 대한 대응 |
| 3     | Monitoring                   | 계산할 지표와 측정 간격                 |
| 4     | Deviation detection          | 비교할 기준과 판정 방법                 |
| 5     | Maintenance and revalidation | 유지보수의 실행 조건과 재검증의 절차    |
| 6     | Replacement and rollback     | 교체 조건과 되돌아갈 version            |
| 7     | Incident management          | 알림 대상과 담당자에게 넘기는 조건      |

한계값은 acceptance criteria 에만 적고, behavior 항목은 그 기준을 가리킨다. 실행 방식은 항목마다 담당자의 승인을 받는 실행과 승인 없는 실행 가운데 하나로 정한다. 재검증에 합격한 version 으로만 교체하고, 합격하지 못하면 운영 중인 version 을 유지하며 담당자에게 알린다.

AI/ML model 을 예로 들면 4 행은 drift 의 판정이고 5 행은 재학습이다. Model 구조를 그대로 두고 새 data 로 다시 학습하면 SDO 이고, model 구조를 바꾸면 SDD 이다.

### 4.3 Operations Cycle

Operations agent 는 behavior 항목을 아래 순서로 되풀이하여 실행한다.

1. **Read**: 승인된 operations spec 의 현재 version 을 읽는다.
2. **Observe**: 실시간 data 와 운영 log 에서 지표를 계산한다.
3. **Compare**: 지표를 acceptance criteria 의 한계값과 비교한다.
4. **Act**: 한계를 벗어나면 behavior 에 적힌 대응을 정해진 실행 방식으로 실행하고, 적힌 대응이 없으면 담당자에게 알린다.
5. **Record**: 배포된 version, 관측값, 판정, 실행한 작업을 spec 의 version 과 함께 operational feedback 으로 기록한다.

담당자는 operational feedback 을 근거로 spec 을 고친다. 운영 절차나 한계값의 문제이면 operations spec 을, 시스템의 기능이나 구조의 문제이면 development spec 을 고친다.

## 5. Benchmarking

Benchmarking 의 대상은 공식 문서에서 SDO 의 아래 네 특징 가운데 둘 이상이 확인되는 사례이다.

1. **Declared criteria**: 운영의 목표나 기준을 미리 선언한다.
2. **Continuous comparison**: 운영 중인 상태를 관측하여 목표나 기준과 계속 비교한다.
3. **Automatic response**: 이상이 있으면 정해진 대응을 자동으로 실행한다.
4. **AI execution**: AI 가 운영 작업을 실행한다.

### 5.1 Cases

네 사례를 SDO 의 특징과 대조하면 아래 Table 4 이다. `O` 는 인용한 문서에서 확인된 특징이고, `-` 는 확인되지 않은 항목이다.

Table 4. Public cases against the SDO traits

| #     | Case                    | Spec                   | Declared criteria | Continuous comparison | Automatic response | AI execution | Link to development              | Source                      |
| :---: | :---------------------: | :--------------------: | :---------------: | :-------------------: | :----------------: | :----------: | :------------------------------: | :-------------------------: |
| 1     | Argo Rollouts           | AnalysisTemplate       | O                 | O                     | O                  | -            | -                                | [[2](#ref-2)]               |
| 2     | SageMaker Model Monitor | constraints.json       | O                 | O                     | -                  | -            | 학습 data 로 만든 baseline       | [[3](#ref-3)] [[4](#ref-4)] |
| 3     | Azure SRE Agent         | Incident response plan | -                 | -                     | O                  | O            | -                                | [[5](#ref-5)] [[6](#ref-6)] |
| 4     | AI-DLC Operations Agent | SLO 와 runbook         | O                 | O                     | -                  | O            | 다음 개발로 보내는 feedback 문서 | [[7](#ref-7)]               |

1 행은 배포 중의 측정값이 성공 조건을 벗어나면 배포를 중단한다. 2 행은 data 가 제약을 벗어나면 알림을 보내며, 신규 고객을 받지 않는 제품이다. 3 행은 장애가 들어오면 AI agent 가 원인을 조사하고, 설정에 따라 승인을 받거나 승인 없이 완화 작업을 실행한다. 4 행은 AI agent 가 SLO 를 추적하고 경보와 runbook 을 만든다.

### 5.2 Findings

네 특징을 모두 갖춘 사례는 확인되지 않았다. 개발과의 연결은 두 사례에서 확인되었으며, 방향은 서로 반대이다. SageMaker Model Monitor 는 개발에 쓴 data 에서 운영 기준을 만들고 [[3](#ref-3)], AI-DLC Operations Agent 는 운영 결과를 다음 개발로 보낸다 [[7](#ref-7)]. SDO 는 두 방향을 모두 갖춘다.

사례에서 확인해 SDO 의 실행 체계에 반영한 방법은 아래 Table 5 이다.

Table 5. Practices adopted from the cases

| #     | Case                    | Practice                              | Place in SDO               |
| :---: | :---------------------: | :-----------------------------------: | :------------------------: |
| 1     | Argo Rollouts           | 지표와 성공 조건을 한 파일에 기록     | Acceptance criteria        |
| 2     | SageMaker Model Monitor | 학습 data 에서 운영 기준을 도출       | Development spec 과의 연결 |
| 3     | Azure SRE Agent         | 조건마다 승인 실행과 자율 실행을 선택 | Behavior 의 실행 방식      |
| 4     | AI-DLC Operations Agent | 운영 결과를 다음 개발의 근거로 전달   | Operational feedback       |

## 6. Comparison with Related Technologies

관련 기술은 SDO 와 유사한 점을 기준으로 선정했다. 유사한 점은 [꼭지 5](#5-benchmarking) 의 네 특징인 기준의 선언, 계속되는 비교, 자동 대응, AI 의 실행이며, 둘 이상이 출처에서 확인되는 기술을 골랐다. 선정한 여섯 기술을 비교하면 아래 Table 6 이고, `O` 와 `-` 의 뜻은 Table 4 와 같다.

Table 6. Related technologies and SDO

| #     | Technology              | Declared criteria | Continuous comparison | Automatic response | AI execution | Difference of SDO                     | Source                          |
| :---: | :---------------------: | :---------------: | :-------------------: | :----------------: | :----------: | :-----------------------------------: | :-----------------------------: |
| 1     | GitOps                  | O                 | O                     | O                  | -            | 운영 결과를 development spec 에 반영  | [[8](#ref-8)]                   |
| 2     | Intent-based operations | O                 | O                     | O                  | -            | 목표와 함께 대응 방법도 선언          | [[9](#ref-9)]                   |
| 3     | SRE                     | O                 | O                     | -                  | -            | 대응까지 spec 으로 정해 agent 가 실행 | [[10](#ref-10)]                 |
| 4     | MLOps                   | -                 | O                     | O                  | -            | ML 이외의 시스템에도 적용             | [[11](#ref-11)]                 |
| 5     | AIOps                   | -                 | -                     | O                  | O            | AI 의 작업 범위를 spec 으로 제한      | [[12](#ref-12)]                 |
| 6     | AI Agentic Operation    | -                 | -                     | O                  | O            | 판정 기준과 대응을 spec 에 미리 선언  | [[13](#ref-13)] [[14](#ref-14)] |

SDO 는 네 특징을 모두 갖추며, 기준을 development spec 과 연결한다는 점에서 여섯 기술과 다르다. 2 행의 출처는 network 관리에 한정된 정의이다.

DevOps 는 개발과 운영을 모두 다루므로 SDE 전체와 비교한다. DevOps 와 SDE 는 개발과 운영을 하나의 순환으로 잇고, 운영 결과를 다시 개발에 반영한다는 점에서 유사하다. DevOps 의 중심은 조직의 문화와 일하는 방식이고 [[15](#ref-15)], SDE 의 중심은 spec 을 기준으로 한 agent 의 실행이다.

### 6.1 AI Agentic Operation

AI Agentic Operation 은 기존 시스템의 유지보수에 AI agent 를 쓰는 운영이며, 출처에서는 AgenticOps 라고 한다 [[13](#ref-13)]. SDO 는 대응을 운영 전에 spec 으로 정하고, AI Agentic Operation 은 운영 중에 agent 가 증거를 보고 다음 작업을 고른다 [[14](#ref-14)]. 이 차이에서 나오는 SDO 의 SWOT 은 아래 Table 7 이다.

Table 7. SWOT of SDO against AI Agentic Operation

| #     | Category    | Item                                                                                                         | Basis                       |
| :---: | :---------: | :----------------------------------------------------------------------------------------------------------: | :-------------------------: |
| 1     | Strength    | 대응을 미리 승인하므로 agent 가 할 작업을 운영 전에 알 수 있다                                               | [4.2](#42-behavior-items)   |
| 2     | Strength    | 운영 기준이 development spec 과 연결되어 개발과 운영의 기준이 이어진다                                       | [4.1](#41-spec-components)  |
| 3     | Weakness    | Spec 에 없는 상황은 agent 가 더 조사하지 않고 담당자에게 넘긴다                                              | [4.3](#43-operations-cycle) |
| 4     | Weakness    | 담당자가 대응을 미리 적고 계속 고쳐야 한다                                                                   | [4.3](#43-operations-cycle) |
| 5     | Opportunity | 조사된 22 개 시스템 가운데 변경을 실행하는 것은 2 개뿐이며, 실행 권한을 넓히려면 명시된 작업 한계가 필요하다 | [[14](#ref-14)]             |
| 6     | Opportunity | 중요한 기반 시설의 운영자는 agent 의 결정에 설명과 추적을 요구한다                                           | [[16](#ref-16)]             |
| 7     | Threat      | 시스템의 구성이 계속 바뀌어, 고정된 규칙만으로는 조사할 수 없는 장애가 많다                                  | [[14](#ref-14)]             |
| 8     | Threat      | AI Agentic Operation 제품도 작업별 승인과 기록을 제공하여 SDO 와의 차이가 줄어든다                           | [[16](#ref-16)]             |

Strength 와 weakness 는 SDO 의 실행 체계에서, opportunity 와 threat 는 출처에서 확인한 외부 상황에서 도출한 이 문서의 평가이다.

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
[15] Amazon Web Services. [What is DevOps?](https://aws.amazon.com/devops/what-is-devops/). AWS.<br>
<a id="ref-16"></a>
[16] Vaccaro, J. (2026). [From signal to action: The next step in Cisco AgenticOps](https://blogs.cisco.com/networking/from-signal-to-action-the-next-step-in-cisco-agenticops). Cisco Blogs.

---

## Appendix A. Terminology

### A.1 Glossary

- **acceptance criteria**: 결과가 spec 을 만족하는지 가르는 조건.
- **AI Agentic Operation**: 기존 시스템의 유지보수에 AI agent 를 쓰는 운영.
- **baseline**: 이후의 관측값과 비교하려고 기준 data 에서 미리 계산한 지표의 값.
- **benchmarking**: 공개된 사례를 같은 항목으로 대조하여, 갖춘 것과 빠진 것을 가리는 조사.
- **development agent**: Development spec 에 따라 설계, 구현, 검증을 실행하는 AI agent.
- **development spec**: 개발의 범위, data schema, 기능과 동작, 합격 기준을 적은 문서.
- **drift**: 운영 data 의 분포, 또는 feature 와 target 의 관계가 학습 data 와 달라지는 현상.
- **operational feedback**: 운영 순환에서 남긴 관측값, 판정, 작업의 기록. 두 spec 을 고치는 근거가 된다.
- **operations agent**: Operations spec 에 따라 배포, 실행, 모니터링, 유지보수를 맡는 AI agent.
- **operations spec**: 운영의 범위, 실시간 data 와 log 의 schema, 운영 절차와 대응 정책, 합격 기준을 적은 문서.
- **revalidation**: 변경한 시스템이 합격 기준을 만족하는지 교체 전에 다시 검사하는 작업.
- **rollback**: 운영 중인 시스템을 이전 version 으로 되돌리는 작업.
- **runbook**: 정해진 운영 상황에서 실행할 절차를 적은 문서나 script.
- **SDD**: Development spec 을 기준으로 AI agent 가 시스템을 설계, 구현, 검증하는 개발 방법론.
- **SDE**: SDD 와 SDO 를 묶어, 개발과 운영을 모두 spec 을 기준으로 수행하는 상위 방법론.
- **SLO**: 서비스 수준의 지표가 지켜야 할 목표값이나 범위.
- **spec**: 작업의 범위, data schema, 동작, 합격 기준을 적은 문서.
- **spec as source**: 구현과 운영이 어긋나면 spec 을 기준으로 판정하고, 변경도 spec 에 먼저 하는 원칙.
- **validated system**: Development spec 의 합격 기준을 만족한 시스템.

### A.2 Abbreviations

- **AgenticOps**: Agentic Operations
- **AI**: Artificial Intelligence
- **AI-DLC**: AI-Driven Development Life Cycle
- **AIOps**: Artificial Intelligence for IT Operations
- **DevOps**: Development and Operations
- **ML**: Machine Learning
- **MLOps**: Machine Learning Operations
- **SDD**: Spec-Driven Development
- **SDE**: Spec-Driven Engineering
- **SDO**: Spec-Driven Operations
- **SLO**: Service Level Objective
- **SRE**: Site Reliability Engineering
- **SWOT**: Strengths, Weaknesses, Opportunities, and Threats
