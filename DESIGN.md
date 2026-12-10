# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed? | Why |
|---|---|---|
| Q table | Saved | It is the learned state-action value function. |
| Visit counts for every state-action pair | Saved | The learning-rate schedule depends on previous visits. |
| Shop stock and day within the 100-day episode | Saved | They determine the next state and whether the episode truncates. |
| Environment demand RNG state | Saved | It preserves the exact next demand sample. |
| Agent exploration RNG state | Saved | It preserves the exact future epsilon-greedy choices. |
| Fee, seed, alpha, half-life, epsilon and gamma | Saved | They define the run and allow resume validation. |
| Current observation and total days | Saved | They make the checkpoint position explicit and support evaluation. |
| Legal-action mask and transition model | Recomputed | They are deterministic functions of the shop parameters. |
| Greedy policy, score, optimum, regret and hash | Recomputed | They are derived from Q and the shop model. |

Saving only the seed and number of days would make every resume replay all previous transitions. That costs time proportional to the full training history and is fragile if the code or random-number behaviour changes. It also does not preserve the visit counts, both RNG streams, or the current position inside an episode. The checkpoint stores sufficient state to continue directly and maintain bit-for-bit equivalence.

## 2. Tools and storage

- **Checkpoint:** Versioned JSON. It is inspectable and naturally supports the environment's JSON-round-trippable state. A NumPy binary archive would be smaller, but less transparent.
- **CLI:** Standard-library `argparse`; a third-party CLI package would add a dependency for three small commands.
- **Tests:** `pytest` and the instructor's own self-checks. Tests cover algorithm functions, resume equivalence, episode truncation, CLI errors and corrupted checkpoints.
- **Dependency pinning:** Exact NumPy and pytest versions in `requirements.txt`, with editable package installation.
- **CI:** GitHub Actions on Python 3.12 runs the same test suite on push and pull request.

## 3. Failure behaviour

| Failure | Behaviour | Test |
|---|---|---|
| Missing checkpoint | Non-zero exit and concise stderr message, without traceback | `test_missing_checkpoint_has_concise_error` |
| Truncated or invalid JSON | Rejected before evaluation or writing | `test_corrupt_checkpoint_is_rejected` |
| Invalid CLI argument | Non-zero exit with usage/error message | `test_invalid_arguments_are_rejected_without_traceback` |
| Resume fee/seed/settings mismatch | Rejected before replacing output | `test_resume_mismatch_does_not_overwrite_output` |
| Unsupported checkpoint version or invalid agent RNG state | Rejected with a concise error before evaluation | `test_checkpoint_rejects_unknown_version_and_invalid_rng` |

One limitation is that the JSON payload does not have a cryptographic checksum. A carefully modified but schema-valid checkpoint could be accepted. A canonical-payload digest could detect this, but would require another versioned field.

## 4. AI-use declaration

OpenAI ChatGPT (GPT-6) was used as a coding and review assistant to interpret the assignment, draft the learner, resumable checkpoint logic, CLI, evaluation, tests, README, DESIGN notes, dependency files and CI workflow. The student must review and understand the submitted implementation. The instructor's `lab08_core.py` is supplied course code and was kept unchanged.
