# Spec-Driven Operations (SDO)
Version 3 | Created: 2026-12-31 | Updated: 2026-12-31 17:44 CST<br>
총 277 줄 | 읽기 약 10 분 | 이해 약 0.5 시간 (이공계 학부 4학년 기준)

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
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
    - [A.1 Glossary](#a1-glossary)
    - [A.2 Abbreviations](#a2-abbreviations)

## 1. Purpose

**Problem Statement**:

- Spec-Driven Development (SDD) 의 개발 spec 과 연결되는 운영 spec 인 Spec-Driven Operations (SDO) 가 필요하다.

**Goal**:

1. SDE 의 분류에서 SDD 와 SDO 의 역할을 분리하여 정의한다.
2. SDO 의 체계를 만든다.
3. SDO 의 benchmarking 을 한다.
4. SDO 를 기존 관련 기술과 비교한다.

**Non-Goal**:

- SDD 의 개발 절차는 다루지 않는다.
- Benchmarking 한 제품의 설치, 설정, 성능 측정은 다루지 않는다.
- Model 의 구조와 학습 방법은 다루지 않는다.

## 2. Summary

1. SDD 는 development spec 으로 model 을 개발하고 검증하며, SDO 는 operations spec 으로 그 model 을 배포하고 운영한다 ([꼭지 3](#3-taxonomy-and-its-hierarchy)).
2. SDO 의 체계는 development spec 과 이어지는 네 요소의 operations spec, 일곱 가지 behavior 항목, 다섯 단계의 운영 순환으로 이루어진다 ([꼭지 4](#4-sdo-framework)).
3. Benchmarking 한 여섯 사례는 SDO 의 일부를 각각 갖추고 있으나, 재학습과 재검증까지 spec 으로 정한 사례는 확인되지 않았다 ([5.2](#52-findings)).
4. SDO 는 기존 운영 기술을 operations spec 하나로 묶으며, SDD 와 합치면 DevOps 와 유사하다 ([꼭지 6](#6-comparison-with-related-technologies)).

## 3. Taxonomy and its Hierarchy

> **Definition: SDO**<br>
> 시스템의 배포, 실행, 모니터링, 유지보수와 지속적인 운영 검증을 spec 을 기준으로 수행하는 방법론이다.

SDE 의 작업은 판정 기준이 되는 spec 에 따라 둘로 나뉜다. Development spec 으로 판정하는 작업이 SDD, operations spec 으로 판정하는 작업이 SDO 이다. 모든 작업을 두 spec 가운데 하나로만 판정하므로, 두 범주는 겹치지 않고 빠진 작업도 없다. 이 구분에 spec 의 요소를 둘째 축으로 더하면 아래 [Fig 1](#fig-1) 이다.

<img src="spec-driven-operations-ko_fig/fig1.svg" width="606" style="max-width: 100%;" alt="Fig 1">

<a id="fig-1"></a>
Fig 1. Two axes of SDE

두 축은 서로 독립이다. SDD 와 SDO 는 같은 네 요소로 spec 을 쓰고, 내용만 다르다.

SDE, SDD, SDO 의 계층은 아래 [Fig 2](#fig-2) 이다.

<img src="spec-driven-operations-ko_fig/fig2.svg" width="606" style="max-width: 100%;" alt="Fig 2">

<a id="fig-2"></a>
Fig 2. Hierarchy of SDE, SDD and SDO

SDE 는 SDD 와 SDO 를 묶는 상위 방법론이고, 둘은 spec as source 라는 원칙을 함께 쓴다. SDD 의 결과인 validated model 은 SDO 가 배포할 대상이 된다. SDO 의 결과인 operational feedback 은 두 spec 을 고치는 근거가 된다.

SDO 와 SDE 의 이름, 두 축, SDO 의 체계는 이 문서의 자체 제안이다. 2026-12-31 에 웹에서 찾은 문서 가운데 SDO 를 독립된 방법론으로 정의한 표준은 없었다.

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
| 6     | Output            | Validated model        | Operational feedback           |

재학습은 development spec 을 바꾸는가에 따라 역할이 갈린다. Model 구조와 feature 를 그대로 두고 새 data 로 다시 학습하면 SDO 이고, 구조나 feature 를 바꾸면 SDD 이다.

## 4. SDO Framework

SDO 의 체계는 operations spec 의 요소, behavior 의 항목, 운영 순환의 세 부분이다.

### 4.1 Spec Components

Operations spec 의 네 요소와 development spec 의 연결은 아래 Table 2 이다.

Table 2. Operations spec linked to the development spec

| #     | Component           | Development spec       | Operations spec         | Link                           |
| :---: | :-----------------: | :--------------------: | :---------------------: | :----------------------------: |
| 1     | Scope and Context   | 개발 범위와 목적       | 운영 범위와 환경        | Validated model 의 version     |
| 2     | Data Schema         | 학습 data 와 검증 data | 실시간 data 와 운영 log | Feature 의 이름과 dtype        |
| 3     | Behavior            | Model 구조와 algorithm | 운영 절차와 대응 정책   | 재학습에 쓰는 구조와 algorithm |
| 4     | Acceptance Criteria | Model 개발의 합격 기준 | 운영 상태의 합격 기준   | 검증에서 얻은 성능             |

Operations spec 은 특정 제품에 묶이지 않는 text 파일로 적고 version 을 관리한다. Link 열은 development spec 에서 정한 값을 operations spec 이 그대로 받는 항목이다. Development spec 이 바뀌면 link 열의 항목부터 operations spec 을 고친다. Acceptance criteria 는 지표, 한계값, 측정 기간을 함께 적어, operations agent 가 합격 여부를 계산할 수 있게 한다.

### 4.2 Behavior Items

AI/ML 시스템의 behavior 항목은 아래 Table 3 의 일곱 가지이다.

Table 3. Behavior items of an operations spec

| #     | Item                           | Content of the spec                     |
| :---: | :----------------------------: | :-------------------------------------: |
| 1     | Model deployment               | 배포할 model version 과 배포 승인 조건  |
| 2     | Model serving                  | 응답 시간과 오류율의 한계               |
| 3     | Data and model monitoring      | 지표, 측정 기간, 측정 간격              |
| 4     | Drift detection                | 기준 data, 비교 통계량, 한계값          |
| 5     | Retraining and revalidation    | 재학습의 실행 조건과 재검증의 합격 기준 |
| 6     | Model replacement and rollback | 교체 조건과 되돌아갈 model version      |
| 7     | Incident management            | 알림 대상과 담당자에게 넘기는 조건      |

항목마다 실행 방식을 담당자의 승인을 받고 실행하는 것과 승인 없이 실행하는 것 가운데 하나로 정한다. 재검증에 합격한 model 만 교체하고, 합격하지 못하면 운영 중인 model 을 유지하며 담당자에게 알린다.

### 4.3 Operations Cycle

Operations agent 는 아래 다섯 단계를 되풀이한다.

1. **Read**: 승인된 operations spec 의 현재 version 을 읽는다.
2. **Observe**: 실시간 data 와 운영 log 에서 지표를 계산한다.
3. **Compare**: 지표를 acceptance criteria 의 한계값과 비교한다.
4. **Act**: 한계를 벗어나면 behavior 에 적힌 대응을 실행하고, 적힌 대응이 없으면 담당자에게 알린다.
5. **Record**: 배포된 model 의 version, 관측값, 판정, 실행한 작업을 spec 의 version 과 함께 operational feedback 으로 기록한다.

담당자는 operational feedback 을 근거로 spec 을 고친다. 운영 절차나 한계값의 문제이면 operations spec 을, model 구조나 feature 의 문제이면 development spec 을 고친다.

## 5. Benchmarking

Benchmarking 은 운영 기준을 문서나 파일로 정해 쓰는 공개 사례를 SDO 의 체계와 대조한 것이다.

### 5.1 Cases

여섯 사례를 SDO 의 체계로 대조하면 아래 Table 4 이다. `-` 는 인용한 문서에서 확인되지 않은 항목이다.

Table 4. Public cases against the SDO framework

| #     | Case                    | Spec                   | Acceptance criteria               | Response                     | AI agent | Link to development              | Source                      |
| :---: | :---------------------: | :--------------------: | :-------------------------------: | :--------------------------: | :------: | :------------------------------: | :-------------------------: |
| 1     | Argo Rollouts           | AnalysisTemplate       | 측정값의 성공 조건                | 배포의 진행, 중단, 일시 정지 | -        | -                                | [[1](#ref-1)]               |
| 2     | OpenSLO                 | YAML 로 적은 SLO       | SLO                               | -                            | -        | -                                | [[2](#ref-2)]               |
| 3     | SageMaker Model Monitor | constraints.json       | Data 의 제약과 한계값             | 알림                         | -        | 학습 data 로 만든 baseline       | [[3](#ref-3)] [[4](#ref-4)] |
| 4     | Azure SRE Agent         | Incident response plan | -                                 | 장애 완화                    | 사용     | -                                | [[5](#ref-5)] [[6](#ref-6)] |
| 5     | Itential                | 승인된 spec            | 자동화 결과의 acceptance criteria | 승인된 정책 범위의 작업      | 사용     | As-built record                  | [[7](#ref-7)]               |
| 6     | AI-DLC Operations Agent | SLO 와 runbook         | SLO                               | 경보와 runbook               | 사용     | 다음 개발로 보내는 feedback 문서 | [[8](#ref-8)]               |

1 행부터 3 행은 기준을 파일로 정하지만 AI agent 의 사용은 확인되지 않고, 4 행부터 6 행은 AI agent 가 운영 작업을 맡는다. 3 행의 SageMaker Model Monitor 는 신규 고객을 받지 않는다 [[3](#ref-3)].

### 5.2 Findings

여섯 사례의 문서에서 재학습과 재검증의 조건을 spec 으로 정해 자동으로 실행하는 기능은 확인되지 않았다. SageMaker Model Monitor 에서도 재학습은 알림을 받은 사용자가 할 수 있는 조치이다 [[3](#ref-3)]. Table 3 의 5 행은 SDO 가 이 사례들에 더하는 항목이다.

사례에서 확인해 SDO 의 체계에 반영한 방법은 아래 Table 5 이다.

Table 5. Practices adopted from the cases

| #     | Case                    | Practice                                              | Place in SDO               |
| :---: | :---------------------: | :---------------------------------------------------: | :------------------------: |
| 1     | Argo Rollouts           | 지표, 측정 간격, 성공 조건을 한 파일에 기록           | Acceptance criteria        |
| 2     | OpenSLO                 | 특정 제품에 묶이지 않는 형식                          | Operations spec 의 형식    |
| 3     | SageMaker Model Monitor | 학습 data 에서 운영 기준을 도출                       | Development spec 과의 연결 |
| 4     | Azure SRE Agent         | 조건마다 승인 실행과 자율 실행을 선택                 | Behavior 의 실행 방식      |
| 5     | Itential                | 실제로 배포한 상태의 기록을 다음 변경의 기준으로 사용 | Record 단계                |
| 6     | AI-DLC Operations Agent | 운영 결과를 다음 개발의 근거로 전달                   | Operational feedback       |

## 6. Comparison with Related Technologies

기존 관련 기술과 SDO 를 비교하면 아래 Table 6 이다.

Table 6. Related technologies and SDO

| #     | Technology              | Core concept                        | Relation to SDO      | Difference of SDO                   | Source          |
| :---: | :---------------------: | :---------------------------------: | :------------------: | :---------------------------------: | :-------------: |
| 1     | GitOps                  | 선언한 목표 상태를 기반으로 한 운영 | 기술 기반            | Model 의 성능 기준과 재학습을 포함  | [[9](#ref-9)]   |
| 2     | Declarative operations  | 원하는 운영 상태의 정의             | Spec 의 표현 방식    | 대응 정책을 함께 정의               | [[10](#ref-10)] |
| 3     | PaC                     | 정책의 code 화                      | 운영 제약조건의 표현 | 운영 절차와 합격 기준을 포함        | [[11](#ref-11)] |
| 4     | IaC                     | Infrastructure 의 code 화           | 운영 환경의 구현     | Model 과 data 의 운영을 포함        | [[12](#ref-12)] |
| 5     | MLOps                   | ML 시스템의 개발과 운영의 통합      | 적용 분야            | 운영만 다루고 기준을 spec 으로 고정 | [[13](#ref-13)] |
| 6     | AIOps                   | AI 를 이용한 IT 운영의 자동화       | 운영 실행 수단       | AI 의 작업 범위를 spec 으로 제한    | [[14](#ref-14)] |
| 7     | Intent-based operations | 달성 방법 없이 목표와 결과만 선언   | 유사한 방법론        | 대응 정책까지 선언                  | [[15](#ref-15)] |
| 8     | SRE                     | 서비스 신뢰성의 관리                | 합격 기준의 표현     | Model 의 성능과 drift 를 포함       | [[16](#ref-16)] |

Relation 열과 difference 열은 각 출처의 정의를 SDO 의 정의와 대조한 이 문서의 판단이다. 7 행의 출처는 network 관리에 한정된 정의이다.

SDD 와 SDO 를 합친 SDE 는 DevOps 와 유사하다. 둘 다 개발과 운영을 하나의 순환으로 잇고, 운영 결과를 다시 개발에 반영한다. DevOps 의 중심은 조직의 문화와 일하는 방식이고 [[17](#ref-17)], SDE 의 중심은 spec 을 기준으로 한 agent 의 실행이다.

## References

<a id="ref-1"></a>
[1] Argo Project. [Analysis & Progressive Delivery](https://github.com/argoproj/argo-rollouts/blob/master/docs/features/analysis.md). GitHub.<br>
<a id="ref-2"></a>
[2] OpenSLO. [OpenSLO](https://github.com/OpenSLO/OpenSLO). GitHub.<br>
<a id="ref-3"></a>
[3] Amazon Web Services. [Data and model quality monitoring with Amazon SageMaker Model Monitor](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor.html). Amazon SageMaker AI Developer Guide.<br>
<a id="ref-4"></a>
[4] Amazon Web Services. [Schema for Constraints (constraints.json file)](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-byoc-constraints.html). Amazon SageMaker AI Developer Guide.<br>
<a id="ref-5"></a>
[5] Microsoft. [Incident Response Plans in Azure SRE Agent](https://learn.microsoft.com/en-us/azure/sre-agent/incident-response-plans). Microsoft Learn.<br>
<a id="ref-6"></a>
[6] Microsoft. [Run Modes in Azure SRE Agent](https://learn.microsoft.com/en-us/azure/sre-agent/run-modes). Microsoft Learn.<br>
<a id="ref-7"></a>
[7] Itential. [Spec-Driven Development - Agentic Autonomous Operations](https://www.itential.com/resource/guide/spec-driven-development/agentic-autonomous-operations/). Itential.<br>
<a id="ref-8"></a>
[8] AWS Labs. [Operations Agent](https://awslabs.github.io/aidlc-workflows/guide/agents/operations-agent/). AI-DLC Workflows.<br>
<a id="ref-9"></a>
[9] OpenGitOps. [GitOps Principles](https://opengitops.dev/). Version 1.0.0.<br>
<a id="ref-10"></a>
[10] The Kubernetes Authors. [Controllers](https://kubernetes.io/docs/concepts/architecture/controller/). Kubernetes Documentation.<br>
<a id="ref-11"></a>
[11] Open Policy Agent contributors. [Open Policy Agent (OPA)](https://www.openpolicyagent.org/docs/latest/). OPA Documentation.<br>
<a id="ref-12"></a>
[12] HashiCorp. [What is Terraform?](https://developer.hashicorp.com/terraform/intro). HashiCorp Developer.<br>
<a id="ref-13"></a>
[13] Kazmierczak, J., Salama, K., & Huerta, V. [MLOps: Continuous delivery and automation pipelines in machine learning](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning). Google Cloud Architecture Center.<br>
<a id="ref-14"></a>
[14] IBM. [What is AIOps?](https://www.ibm.com/think/topics/aiops). IBM Think.<br>
<a id="ref-15"></a>
[15] Clemm, A., Ciavaglia, L., Granville, L. Z., & Tantsura, J. (2022). [Intent-Based Networking - Concepts and Definitions](https://datatracker.ietf.org/doc/html/rfc9315). RFC 9315, IRTF.<br>
<a id="ref-16"></a>
[16] Jones, C., Wilkes, J., Murphy, N., & Smith, C. (2017). [Service Level Objectives](https://sre.google/sre-book/service-level-objectives/). *Site Reliability Engineering*, Google.<br>
<a id="ref-17"></a>
[17] Amazon Web Services. [What is DevOps?](https://aws.amazon.com/devops/what-is-devops/). AWS.

---

## Appendix A. Terminology

### A.1 Glossary

- **acceptance criteria**: 결과가 spec 을 만족하는지 가르는 조건.
- **as-built record**: 실제로 배포한 상태를 승인된 설계와 대조하여, 달라진 점과 그 이유를 적은 기록.
- **baseline**: 이후의 관측값과 비교하려고 기준 data 에서 미리 계산한 지표의 값.
- **benchmarking**: 공개된 사례를 같은 항목으로 대조하여, 갖춘 것과 빠진 것을 가리는 조사.
- **development agent**: Development spec 에 따라 설계, 구현, 검증을 실행하는 AI agent.
- **development spec**: Model 개발의 범위, data schema, 구조와 algorithm, 합격 기준을 적은 문서.
- **drift**: 운영 data 의 분포, 또는 feature 와 target 의 관계가 학습 data 와 달라지는 현상.
- **operational feedback**: 운영에서 관측한 결과 가운데 두 spec 을 고치는 근거가 되는 기록.
- **operations agent**: Operations spec 에 따라 배포, 모니터링, 유지보수를 실행하는 AI agent.
- **operations spec**: 운영의 범위, 실시간 data 와 log 의 schema, 운영 절차와 대응 정책, 합격 기준을 적은 문서.
- **revalidation**: 재학습한 model 이 합격 기준을 만족하는지 교체 전에 다시 검사하는 작업.
- **rollback**: 운영 중인 model 을 이전 version 으로 되돌리는 작업.
- **runbook**: 정해진 운영 상황에서 실행할 절차를 적은 문서나 script.
- **SDD**: Development spec 을 기준으로 AI agent 가 시스템을 설계, 구현, 검증하는 개발 방법론.
- **SDE**: SDD 와 SDO 를 묶어, 개발과 운영을 모두 spec 을 기준으로 수행하는 상위 방법론.
- **SLO**: 서비스 수준의 지표가 지켜야 할 목표값이나 범위.
- **spec**: 작업의 범위, data schema, 동작, 합격 기준을 적은 문서.
- **spec as source**: 구현과 운영이 어긋나면 spec 을 기준으로 판정하고, 변경도 spec 에 먼저 하는 원칙.
- **validated model**: Development spec 의 합격 기준을 만족한 model.

### A.2 Abbreviations

- **AI**: Artificial Intelligence
- **AI-DLC**: AI-Driven Development Life Cycle
- **AIOps**: Artificial Intelligence for IT Operations
- **DevOps**: Development and Operations
- **IaC**: Infrastructure as Code
- **IT**: Information Technology
- **ML**: Machine Learning
- **MLOps**: Machine Learning Operations
- **PaC**: Policy as Code
- **SDD**: Spec-Driven Development
- **SDE**: Spec-Driven Engineering
- **SDO**: Spec-Driven Operations
- **SLO**: Service Level Objective
- **SRE**: Site Reliability Engineering
- **YAML**: YAML Ain't Markup Language
