# Toolformer: Formatting an API Call

Beginner | research-papers | agents | tool-use | toolformer

### The problem, from first principles

Toolformer (Schick et al., 2023) teaches a language model to call tools by inserting API calls into its own text during training. Each annotation records the call, its arguments and the result, so the model learns when a call helps.

### From theory to code

Implement `format_api_call(name, args, result)`, returning the bracketed annotation.

### Constraints

- Use the ASCII arrow `->`.

### Hints

<details>
<summary>Hint 1</summary>

Concatenate the call with its arguments in parentheses, then the arrow and the result, inside brackets.

</details>
