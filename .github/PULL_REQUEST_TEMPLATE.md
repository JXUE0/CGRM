## Summary

- What does this PR change and why?

## Verification

- [ ] `pytest tests/ -v` passes
- [ ] `cargo test --manifest-path cgrm-rs/Cargo.toml` passes
- [ ] Contract parity maintained across `src/cgrm/schema.py`, `src/cgrm/cgrm.gbnf`, and `cgrm-rs/src/schema.rs` (if schema changed)
- [ ] No large binary checkpoints (`*.pt`, `*.bin`, `*.csv.gz`) staged
