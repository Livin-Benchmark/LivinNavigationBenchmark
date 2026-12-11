<!--
PR title (≤70 chars): [Scope] type: short description

  Scope : Task | Env | Config | scripts | utils | docker | docs
  Type  : feat | fix | update | refactor | docs | chore
  Example: [Task] feat: add a PointNav task
  Breaking change: prefix title with [BREAKING]

-->

## Summary

<!-- What changed and why. A few sentences is enough. -->

## Related issues

<!-- Fixes #123  ·  Relates to #456  ·  N/A -->

## Type of change

- [ ] Bug fix (non-breaking)
- [ ] New feature (non-breaking)
- [ ] Refactor (no intended behavior change)
- [ ] Docs / scripts / Docker / infra
- [ ] Breaking change _(describe migration impact in Summary)_

## How did you test this change?

<!-- For episodes, report runtime_completed, termination_reason and task_success separately. -->

**Commands**

```bash

```

**Result**

<!-- e.g. <episode>/result.json, smoke PASS, or "N/A — docs only" -->

## Checklist

- [ ] Title and commits follow `[Scope] type: description`
- [ ] `pre-commit run --all-files --show-diff-on-failure` passes
- [ ] No debug leftovers (`print`, `breakpoint`, commented-out code)
- [ ] Test section above is filled in

_Optional — keep only what applies:_

- [ ] **Task:** navigation task bundle validates; goals, reference and source version are recorded
- [ ] **Env / eval client:** episode reset and resource cleanup cover new state
- [ ] **Scripts / Docker:** `python scripts/eval_navigation.py --help` works; Docker PRs — `bash docker/smoke_docker.sh run`

---

Questions or blocked on review? Email [niechs2025@shanghaitech.edu.cn](mailto:niechs2025@shanghaitech.edu.cn).
