# Exploratory notebooks

These notebooks document early analysis of the private historical dataset. They
are **not** part of the supported training or serving pipeline and are not
executed in CI.

They require local copies of the private source data and may use packages that
are not in `requirements.txt`. Execution outputs have been cleared, hard-coded
credentials removed, and machine-specific paths replaced with environment
variables. Supply configuration through `.env` as described in `.env.example`.

Never commit notebook outputs or credentials. Clear outputs before committing a
notebook change:

```bash
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```
