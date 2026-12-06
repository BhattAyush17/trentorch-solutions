# Chain of Thought: Matching Numeric Answers

Intermediate | research-papers | agents | reasoning | prompting

### The problem, from first principles

Chain-of-thought accuracy is measured by comparing the extracted answer with the gold answer. Numbers should match by value, so that '1,000' and '1000' count as the same answer.

### From theory to code

Implement `answers_match(pred, gold)`, a tolerant comparison of two answer strings.

### Constraints

- Return a bool.

### Hints

<details>
<summary>Hint 1</summary>

Normalize by removing commas and case; compare as floats if both parse, otherwise compare the strings.

</details>
