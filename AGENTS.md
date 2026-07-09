# CY-Scout Agent Guidance

- Keep scientific claims conservative.
- Never call ML predictions mathematical proofs.
- Keep deterministic validation separate from ML prediction.
- Keep Foundry Local optional.
- Add tests for new core functionality.
- Keep fixture data synthetic and small.
- Do not overwrite raw data.
- Reusable logic belongs in `src/cy_scout/`.
- Notebooks are for demos and Colab training workflows.
- Do not run training locally unless explicitly requested by the user.
- Always try to run `pytest` before finishing.
