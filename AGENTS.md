# CY-Scout Agent Guidance

- Keep scientific claims conservative.
- Never call ML predictions mathematical proofs.
- Keep deterministic validation separate from ML prediction.
- Keep Foundry Local optional.
- Add tests for new core functionality.
- Keep real scientific datasets outside the repository.
- The standalone Colab notebook reads the user-provided ZIP from Google Drive.
- Keep synthetic fixtures under `tests/fixtures/` and scientifically meaningless.
- Reusable logic belongs in `src/cy_scout/`.
- Do not run training locally unless explicitly requested by the user.
- Always try to run `pytest` before finishing.
