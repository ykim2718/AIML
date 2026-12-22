# Prompting techniques designed to help large language models (LLMs)
Version 6 | Created: 2025-10-20 | Updated: 2026-12-22 11:22 CST<br>
141 lines | Reading: ~10 min | Understanding: ~0.5 h (senior science and engineering undergraduate)

## Analysis of Advanced Reasoning Techniques in Large Language Models: Chain of Thought, Chain of Table, and Emergent Methodologies

\[Author\]

Gemini AI Research Department

\[Date\]

October 20, 2025

------------------------------------------------------------------------

#### **Abstract**

Large Language Models (LLMs) demonstrate exceptional capabilities but often struggle with complex, multi-step reasoning tasks when given simple prompts. This paper analyzes the evolution of prompt engineering techniques designed to elicit more robust and transparent reasoning. We examine the foundational **Chain of Thought (CoT)** methodology, which guides LLMs to articulate intermediate textual steps \[1\]. We then analyze **Chain of Table (CoTbl)**, a critical adaptation that applies this principle to structured tabular data via sequential operations \[2\]. Finally, this report situates these methods within a broader context of advanced frameworks, including **Self-Consistency (SC)** \[3\] and **Tree of Thoughts (ToT)** \[4\], which introduce mechanisms for consensus-based validation and exploratory, non-linear problem-solving.

------------------------------------------------------------------------

### **1. Introduction**

The performance of Large Language Models (LLMs) is highly dependent on the quality and structure of their prompts. For complex tasks requiring arithmetic, symbolic logic, or multi-step commonsense reasoning, a simple "Question -\> Answer" format often leads to failure \[1\]. The model attempts to "guess" the final answer in a single inference step, bypassing the intermediate logic required to arrive at a correct solution.

To address this gap, a family of advanced prompting techniques has emerged. These methods do not alter the model's architecture but rather guide its inference process to be more deliberate, structured, and transparent. The most pivotal of these is **Chain of Thought (CoT)**. This report analyzes the CoT framework, its specialized adaptation for tabular data (Chain of Table), and other emergent methodologies that build upon its principles.

------------------------------------------------------------------------

### **2. Foundational Technique: Chain of Thought (CoT)**

Chain of Thought (CoT) prompting is a technique that instructs an LLM to "show its work." Instead of providing just a final answer, the model generates a sequence of intermediate reasoning steps that logically lead to the conclusion \[1, 5\].

2.1 Mechanism

CoT decomposes a multi-step problem into a series of smaller, manageable steps. This allows the model to allocate computation to each step sequentially, mirroring a human-like reasoning process \[1\]. Key implementation methods include:

- **Few-Shot CoT:**
  - The prompt provides 1-3 examples of a problem.
  - Each example includes a detailed, step-by-step reasoning chain leading to the correct answer.
  - The LLM learns to emulate this reasoning pattern for new, similar queries \[6\].
- **Zero-Shot CoT:**
  - No examples are provided in the prompt.
  - A simple instructional phrase, such as "Let's think step by step," is appended to the user's query.
  - This trigger encourages the model to generate its own reasoning chain \[5\].

2.2 Analysis

The primary benefit of CoT is a significant improvement in accuracy for tasks requiring multi-step logic \[1\]. It also enhances transparency, allowing users to understand and debug the model's reasoning process \[1\]. However, its reliance on unstructured text limits its effectiveness for tasks requiring precise operations on structured data \[2\].

------------------------------------------------------------------------

### **3. Domain-Specific Adaptation: Chain of Table (CoTbl)**

Chain of Table (CoTbl) was developed to address CoT's limitations when reasoning over structured data like spreadsheets or database tables \[2\].

3.1 Mechanism

CoTbl adapts the step-by-step principle by replacing the chain of text with a chain of evolving tables. The LLM is guided to iteratively generate and apply tabular operations (e.g., filter, sort, group_by, add_column) to a table. Key steps involve:

- Receiving the initial query and table.
- Dynamically planning the next required tabular operation based on the query and current table state.
- Generating the arguments needed for that specific operation.
- Executing the operation, producing a new intermediate table.
- Repeating the planning and execution steps using the latest intermediate table until the final answer can be derived \[2, 7\].

3.2 Analysis

CoTbl forces the LLM to remain grounded in the data's structure by generating explicit, verifiable operations. This structured approach significantly reduces errors and "hallucinations" compared to applying free-text CoT to tabular data \[2\]. It provides an auditable trail of transformations, making it highly suitable for data analysis and complex querying tasks \[7\].

------------------------------------------------------------------------

### **4. Advanced and Related Methodologies**

The success of CoT spurred the development of more robust and complex reasoning frameworks.

4.1 Self-Consistency (SC)

Self-Consistency (SC) addresses the issue that a single CoT chain can still contain errors \[3\]. It works as an ensemble method:

- Generate **multiple** diverse reasoning paths (using CoT) for the same prompt, often by adjusting randomness during generation.
- Aggregate the final answers produced by each path.
- Select the **most frequent answer** (majority vote) as the final output \[3, 8\].

This improves robustness because correct reasoning paths are more likely to converge on the same answer, while errors tend to be more varied \[3\].

4.2 Tree of Thoughts (ToT)

Tree of Thoughts (ToT) is a more advanced framework that generalizes CoT from a single linear path to a branching tree structure \[4\]. This enables more deliberate exploration and strategic planning:

- **Generate Thoughts:** At each step, generate multiple potential "next steps" or intermediate thoughts (branches).
- **Evaluate States:** Use the LLM itself (or another mechanism) to evaluate the promise or viability of each branch towards solving the problem.
- **Search Algorithm:** Employ search strategies (like breadth-first or depth-first search) to systematically explore the "thought tree," allowing the model to **backtrack** from unpromising paths and pursue more fruitful ones \[4, 9\].

This approach allows for a more complex and human-like exploration of the problem space, especially beneficial for tasks without a clear, predetermined solution path \[9\].

------------------------------------------------------------------------

### **5. Comparative Analysis of Reasoning Techniques**

The choice of technique depends heavily on the nature of the task, the required accuracy, and the available computational resources.

**Table 1: Comparison of Advanced Reasoning Techniques**

| **Technique**              | **Core Mechanism**                                  | **Reasoning Path** | **Primary Use Case**                             | **Key Limitation**                                         |
|----------------------------|-----------------------------------------------------|--------------------|--------------------------------------------------|------------------------------------------------------------|
| **Chain of Thought (CoT)** | Generates intermediate textual steps.               | Linear, Single     | Arithmetic, commonsense, symbolic reasoning.     | Brittle; a single error breaks the chain.                  |
| **Chain of Table (CoTbl)** | Generates intermediate table operations.            | Linear, Single     | Structured data querying, table-based QA.        | High computational cost with large tables.                 |
| **Self-Consistency (SC)**  | Samples multiple CoT paths; takes majority vote.    | Parallel, Multiple | High-stakes, discrete-answer tasks (e.g., math). | Computationally expensive; less useful for creative tasks. |
| **Tree of Thoughts (ToT)** | Explores and evaluates multiple reasoning branches. | Branching (Tree)   | Complex planning, strategic, or creative tasks.  | Very high computational cost; complex to implement.        |

------------------------------------------------------------------------

### **6. Conclusion**

The evolution from standard prompting to advanced reasoning frameworks represents a significant leap in LLM capabilities. **Chain of Thought** provided the foundational insight that eliciting intermediate steps is key to unlocking complex reasoning. **Chain of Table** successfully adapted this principle for the critical, structured domain of data analysis.

Furthermore, techniques like **Self-Consistency** and **Tree of Thoughts** address the inherent limitations of a single, linear thought process. They introduce robustness through consensus (SC) and exploratory depth through parallel, evaluative reasoning (ToT). These methodologies, collectively, are moving LLMs from being simple "answer generators" to more deliberate, auditable, and powerful "problem solvers."

------------------------------------------------------------------------

### **Reference List**

\[1\] NVIDIA. (n.d.). *What is Chain of Thought (CoT) Prompting?* NVIDIA. Retrieved October 20, 2025, from [https://www.nvidia.com/en-us/glossary/cot-prompting/](https://www.nvidia.com/en-us/glossary/cot-prompting/)

\[2\] Google Research. (2024, March 11). *Chain-of-table: Evolving tables in the reasoning chain for table understanding*. Google Research Blog. Retrieved October 20, 2025, from [https://research.google/blog/chain-of-table-evolving-tables-in-the-reasoning-chain-for-table-understanding/](https://research.google/blog/chain-of-table-evolving-tables-in-the-reasoning-chain-for-table-understanding/)

\[3\] PromptHub. (n.d.). *Self-Consistency and Universal Self-Consistency Prompting*. Retrieved October 20, 2025, from [https://www.prompthub.us/blog/self-consistency-and-universal-self-consistency-prompting](https://www.prompthub.us/blog/self-consistency-and-universal-self-consistency-prompting)

\[4\] Emeritus. (2024, January 22). *Tree of Thoughts Prompting; How Does it Enhance AI Results?* Retrieved October 20, 2025, from [https://emeritus.org/blog/tree-of-thoughts-prompting/](https://emeritus.org/blog/tree-of-thoughts-prompting/)

\[5\] IBM. (n.d.). *What is chain of thought (CoT) prompting?* IBM. Retrieved October 20, 2025, from [https://www.ibm.com/think/topics/chain-of-thoughts](https://www.ibm.com/think/topics/chain-of-thoughts)

\[6\] Codecademy. (n.d.). *Chain of Thought Prompting Explained (with examples)*. Retrieved October 20, 2025, from [https://www.codecademy.com/article/chain-of-thought-cot-prompting](https://www.codecademy.com/article/chain-of-thought-cot-prompting)

\[7\] Relevance AI. (n.d.). *Master Chain-of-Table Prompting for Effective Data Analysis*. Retrieved October 20, 2025, from [https://relevanceai.com/prompt-engineering/master-chain-of-table-prompting-for-effective-data-analysis](https://relevanceai.com/prompt-engineering/master-chain-of-table-prompting-for-effective-data-analysis)

\[8\] Analytics Vidhya. (2024, July 12). *Self-Consistency in Prompt Engineering*. Retrieved October 20, 2025, from [https://www.analyticsvidhya.com/blog/2024/07/self-consistency-in-prompt-engineering/](https://www.analyticsvidhya.com/blog/2024/07/self-consistency-in-prompt-engineering/)

\[9\] IBM. (2025, July 15). *What is Tree Of Thoughts Prompting?* IBM. Retrieved October 20, 2025, from [https://www.ibm.com/think/topics/tree-of-thoughts](https://www.ibm.com/think/topics/tree-of-thoughts)
