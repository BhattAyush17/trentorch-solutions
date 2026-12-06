# Toolformer: Inserting a Call Into Text

Beginner | research-papers | agents | tool-use | toolformer

### The problem, from first principles

Toolformer does not change the language model's architecture. It inserts API annotations into the training text wherever a call would have helped predict the following words, creating a dataset of calls in context.

### From theory to code

Implement `insert_call(text, pos, call)`, splicing the call into the text at a position.

### Constraints

- `pos` is a character index in the text.

### Hints

<details>
<summary>Hint 1</summary>

Slice the text before and after `pos` and place the call between the two pieces.

</details>
