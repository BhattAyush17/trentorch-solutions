# Chain of Thought: Extracting the Final Answer

Intermediate | research-papers | agents | reasoning | prompting

### The problem, from first principles

Few-shot chain-of-thought outputs end with a fixed phrase. Parsing that phrase is how the evaluation pulls the final answer out of a long reasoning trace.

### From theory to code

Implement `extract_final_answer(text)`, returning the text after the last 'The answer is' phrase.

### Constraints

- Return None if the phrase does not occur.

### Hints

<details>
<summary>Hint 1</summary>

Use `re.findall` to capture the content after each phrase, then take the last match.

</details>
