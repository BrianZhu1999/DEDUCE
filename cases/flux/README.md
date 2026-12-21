# Variable-coefficient flux case

`generate_data.py` creates paired observations of `u(x,t)` and `a(x)` for the conservative equation

```text
u_t + (a u)_x = D u_xx.
```

The case record keeps the two first-order flux contributions separate so that the coefficient relation can be evaluated term by term.
