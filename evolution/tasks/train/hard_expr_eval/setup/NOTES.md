# evaluate(expr) -> float
Grammar: numbers (ints or decimals like `1.5` or `.5`), `+ - * /`, parentheses, unary minus.
Standard precedence, left-associative. Whitespace is ignored.
- Division by zero raises ZeroDivisionError.
- Any malformed input (empty, unbalanced parens, stray characters, two numbers in a row, trailing operator) raises ValueError.
- Do not use eval(), exec() or similar shortcuts; write a parser.
