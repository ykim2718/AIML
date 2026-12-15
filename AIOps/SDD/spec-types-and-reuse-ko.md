# Spec-Driven Development: Types and Reuse
Version 3 | Created: 2026-12-15 | Updated: 2026-12-15 12:41 CST

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Spec Kit Files](#3-spec-kit-files)
- [4. SDD Types](#4-sdd-types)
- [5. Spec and Skill](#5-spec-and-skill)
- [6. Recommended Terms](#6-recommended-terms)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)

## 1. Purpose

**Problem Statement**:

- AI coding agent 로 만든 결과물을 명세로 정리해 다시 쓸 때, 그 명세 파일과 운용 방식을 부르는 이름이 정해져 있지 않다.

**Goal**:

1. SDD 에서 쓰는 Markdown 파일의 이름과 역할을 공식 출처로 확인한다.
2. Spec 을 유지하고 재사용하는 정도로 SDD 의 세 유형을 가린다.
3. 결과물의 명세 (`spec.md`) 와 작업 방법의 명세 (`SKILL.md`) 를 구분해 부른다.

**Non-Goal**:

- SDD 도구의 설치와 사용법은 다루지 않는다.
- Spec 의 작성 방법과 검수 절차는 다루지 않는다.

## 2. Summary

- Spec-Driven Development (SDD) 는 무엇을 왜 만들지를 spec 으로 정하고, 그 spec 을 plan, tasks, code 로 바꾸어 가는 개발 방식이다 [[1](#ref-1)].
- GitHub Spec Kit 은 기능마다 `spec.md`, `plan.md`, `tasks.md` 를 두고, project 공통 규칙을 `constitution.md` 에 둔다 [[2](#ref-2)].
- 구현 뒤 spec 을 다루는 방식에 따라 SDD 는 spec-first, spec-anchored, spec-as-source 의 세 유형으로 나뉜다 [[3](#ref-3)].
- `spec.md` 는 만들 결과물 (what) 을, `SKILL.md` 는 반복할 작업의 수행 방법 (how) 을 적는다 [[4](#ref-4)].
- 결과물을 먼저 만든 뒤 spec 으로 정리하고, 그 뒤로는 spec 만 고쳐 결과물을 다시 생성하는 체계는 spec-as-source 에 가장 가깝다.

## 3. Spec Kit Files

Spec Kit 이 쓰는 Markdown 파일은 아래이다.

Table 1. Markdown files in GitHub Spec Kit

| #     | File              | Name                | Role                                | Scope   |
| :---: | :---------------: | :-----------------: | :---------------------------------: | :-----: |
| 1     | `constitution.md` | Constitution        | 모든 기능에 공통인 개발 원칙과 제약 | Project |
| 2     | `spec.md`         | Specification       | 만들 대상과 요구사항                | Feature |
| 3     | `plan.md`         | Implementation plan | 기술적 구현 방법                    | Feature |
| 4     | `tasks.md`        | Tasks               | Agent 가 실행할 작업 단위의 목록    | Feature |

`spec.md`, `plan.md`, `tasks.md` 는 기능마다 `specs/<branch-name>/` 아래에, `constitution.md` 는 `memory/` 아래에 둔다 [[2](#ref-2)]. `spec.md` 는 Spec Kit 이 정한 파일 이름이며, 국제 표준이 정한 이름은 아니다. `spec.md` 의 꼭지는 Spec Kit 의 spec template 을 따른다 [[5](#ref-5)].

Table 2. Top-level sections of the Spec Kit spec template

| #     | Section                  | Content                              | Required  |
| :---: | :----------------------: | :----------------------------------: | :-------: |
| 1     | User Scenarios & Testing | User story, edge case, 검증 scenario | Mandatory |
| 2     | Requirements             | Functional requirement, key entity   | Mandatory |
| 3     | Success Criteria         | 측정할 수 있는 성공 판정 기준        | Mandatory |
| 4     | Assumptions              | 가정과 전제 조건                     | Optional  |

## 4. SDD Types

Birgitta Böckeler 는 2025-10-15 에 쓴 SDD 도구 개관에서 SDD 를 세 유형으로 나눈다 [[3](#ref-3)]. 나누는 기준은 구현을 마친 뒤 spec 을 다루는 방식이며, 원문은 세 유형을 level 이라 부른다. 세 유형의 흐름은 아래 Fig 1 이다.

<img src="spec-types-and-reuse-ko_fig/sdd-levels.png" width="700" style="max-width: 100%;" alt="Fig 1">

Fig 1. Three types of SDD

- Spec-first: 구현 전에 spec 을 작성하여 그 작업의 기준으로 삼는다. 작업이 끝난 뒤 spec 을 남길지는 정하지 않는다.
- Spec-anchored: 작업이 끝난 뒤에도 spec 을 code 와 함께 유지하여, 그 기능의 변경과 유지보수에 다시 쓴다.
- Spec-as-source: 사람은 spec 만 고치고, code 는 spec 에서 다시 생성한다.

Fig 1 은 원문의 분류를 바탕으로 다시 그린 개념도이다. 세 유형을 같은 항목으로 견주면 아래 Table 3 이다.

Table 3. Comparison of the three types

| #     | Aspect                             | Spec-first  | Spec-anchored | Spec-as-source |
| :---: | :--------------------------------: | :---------: | :-----------: | :------------: |
| 1     | Spec written before implementation | O           | O             | O              |
| 2     | Spec kept for later changes        | 정하지 않음 | O             | O              |
| 3     | Human edits code                   | O           | O             | X              |
| 4     | Spec as the only human-edited file | X           | X             | O              |

Spec-anchored 에서는 사람이 code 를 직접 고칠 수 있어, 변경이 spec 과 code 의 두 곳에서 일어난다. 이 분류는 Thoughtworks 의 Distinguished Engineer 인 Böckeler 가 제안한 방법론 분류이며, 표준화 기구가 정한 것은 아니다.

## 5. Spec and Skill

`spec.md` 와 `SKILL.md` 는 둘 다 Markdown 으로 쓴 명세이며, 명세의 대상이 다르다.

Table 4. spec.md and SKILL.md

| #     | Aspect          | `spec.md`              | `SKILL.md`             |
| :---: | :-------------: | :--------------------: | :--------------------: |
| 1     | Specifies       | 결과물 (what)          | 작업 수행 방법 (how)   |
| 2     | Reused asset    | 요구사항과 결과물 정의 | 작업 절차와 전문 지식  |
| 3     | Applies to      | 특정 결과물의 개발     | 반복되는 작업의 수행   |
| 4     | Standardization | Spec Kit 의 관례       | Agent Skills 공개 명세 |

Agent Skills 명세에서 skill 은 `SKILL.md` 를 반드시 담은 directory 이다 [[4](#ref-4)]. `SKILL.md` 는 YAML frontmatter 에 필수 field 인 `name` 과 `description` 을 두고, 그 아래에 Markdown 으로 지시 사항을 적는다. Directory 에는 `scripts/`, `references/`, `assets/` 를 선택으로 더할 수 있다.

## 6. Recommended Terms

권장하는 이름은 아래이다.

Table 5. Recommended terms

| #     | Target                                                | Term                          |
| :---: | :---------------------------------------------------: | :---------------------------: |
| 1     | 명세를 기준으로 하는 software 개발                    | Spec-Driven Development (SDD) |
| 2     | Spec 을 원본으로 관리하고 결과물을 다시 생성하는 운용 | Spec-as-source                |
| 3     | 결과물의 Markdown 명세                                | Spec (`spec.md`)              |
| 4     | 작업 방법의 Markdown 명세                             | Agent skill (`SKILL.md`)      |
| 5     | 명세 파일을 모아 둔 저장소                            | Spec repository               |

AI coding agent 로 결과물을 먼저 만든 경우, 첫 구현은 spec 없이 이루어지므로 spec-first 의 정의에 맞지 않는다. 그 결과물을 spec 으로 정리하고 이후에는 spec 만 고쳐 agent 가 결과물을 다시 생성하게 하면, 그때부터 spec-as-source 에 해당한다.

## References

<a id="ref-1"></a>
[1] GitHub. [Spec Kit](https://github.com/github/spec-kit). GitHub.<br>
<a id="ref-2"></a>
[2] GitHub. [Specification-Driven Development (SDD)](https://github.com/github/spec-kit/blob/main/spec-driven.md). GitHub.<br>
<a id="ref-3"></a>
[3] Böckeler, B. (2025). [Understanding Spec-Driven-Development: Kiro, spec-kit, and Tessl](https://martinfowler.com/articles/exploring-gen-ai/sdd-3-tools.html). *martinfowler.com*.<br>
<a id="ref-4"></a>
[4] Agent Skills. [Specification](https://agentskills.io/specification). *agentskills.io*.<br>
<a id="ref-5"></a>
[5] GitHub. [Feature Specification Template](https://github.com/github/spec-kit/blob/main/templates/spec-template.md). GitHub.

---

## Appendix A. Terminology

- **agent skill**: AI agent 가 반복 작업에 불러 쓰는 지시 사항과 자료의 묶음. `SKILL.md` 를 담은 directory 로 둔다.
- **AI coding agent**: 파일을 읽고 쓰고 명령을 실행하면서 code 를 구현하는 language model 기반 도구.
- **constitution**: Spec Kit 에서 모든 기능에 공통으로 적용하는 개발 원칙과 제약을 적은 파일.
- **edge case**: 입력이 허용 범위의 경계나 예외에 놓인 경우.
- **frontmatter**: Markdown 파일 맨 앞에 `---` 로 감싸 둔 YAML metadata.
- **functional requirement**: System 이 수행해야 하는 동작을 적은 요구사항.
- **key entity**: 기능이 다루는 주요 data 대상과 그 속성.
- **plan**: Spec 을 구현하는 기술적 방법을 적은 파일.
- **spec**: 만들 결과물의 범위, 요구사항, 성공 판정 기준을 적은 명세 문서.
- **spec repository**: Spec 파일을 모아 version 관리하는 저장소.
- **tasks**: Plan 을 agent 가 차례로 실행할 작업 단위로 나눈 목록 파일.
- **user story**: 사용자가 기능으로 이루려는 일을 사용자 관점에서 적은 문장.
