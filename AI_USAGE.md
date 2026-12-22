# AI Usage Disclosure

## 1. AI tools used

This project was developed using an AI-assisted workflow involving Claude Code, ChatGPT and human input.

| Participant | Role | Responsibility |
|---|---|---|
| Claude Code | Development and implementation | Code generation, data generation, model training, debugging, testing and documentation |
| ChatGPT | Separate AI reviewer and governance support | Reviewing reported work, questioning results, identifying gaps, suggesting improvements and checking assignment requirements |
| Human (Arushi) | Project owner and decision-maker | Providing requirements and feedback, reviewing findings, approving decisions and directing further work |

ChatGPT acted as a separate AI reviewer of Claude's reported work. Its review was based on shared reports, code excerpts and results, rather than independent execution of the complete repository.

## 2. Development workflow

```mermaid
flowchart TD
    A[Human: Requirements and instructions] --> B[Claude Code: Implementation and testing]
    B --> C[ChatGPT: Review and recommendations]
    C --> D[Human: Review and decision]
    D -->|Further changes required| B
    D -->|Approved| E[Next project stage]
```

This process was repeated during development and experimentation.

## 3. Claude Code usage

Claude Code was the primary implementation tool. The project records identify Claude Sonnet 5.5 in the VS Code extension.

It was used for:

- Synthetic data generation and exploratory data analysis.
- Data cleaning and feature engineering.
- Random Forest, XGBoost and LSTM implementation.
- Model training, experiments and validation.
- Performance evaluation, visualization and reporting.
- Debugging, automated testing and reproducibility checks.
- Preparing technical documentation.

## 4. ChatGPT usage

ChatGPT supported technical review and governance throughout the project. It was used for:

- Understanding the assignment requirements.
- Reviewing Claude's proposed approaches and reported results.
- Questioning unusual or inconsistent model performance.
- Identifying potential data leakage and validation concerns.
- Reviewing synthetic data realism and model limitations.
- Suggesting further experiments and improvements.
- Explaining technical concepts and supporting report drafting.
- Reviewing submission requirements and preparation.

ChatGPT provided recommendations; final decisions remained with the human project owner.

## 5. Human contributions

My responsibilities included:

- Defining project requirements and objectives.
- Providing instructions, feedback and decisions throughout development.
- Questioning unexpected results and requesting further investigation.
- Approving changes to synthetic data generation and validation.
- Setting performance targets and approving additional fleet experiments.
- Selecting the final model based on the reported experimental results.
- Authorizing the independent final-test evaluation.
- Reviewing and finalizing the technical report.

## 6. Verification and limitations

AI-generated work was reviewed rather than accepted automatically. Issues identified during development included incorrect cleaning calculations, insufficient fault-free disturbances, LSTM preprocessing and execution errors, inconsistent performance reporting and possible reliance on regular synthetic fault schedules.

These findings led to additional investigations, corrections and testing. The final model did not meet every internal performance target. The measured results and limitations are reported without changing the data to artificially improve performance.

## 7. Supporting records

- `docs/improvement/ai_activity_log.md`
- `phase3/registry/ai_activity.jsonl`
- `phase3/registry/decisions.jsonl`
- `phase3/registry/experiments.jsonl`
- `phase3/docs/submission_verification.md`

The data-generation prompts saved in the repository are condensed or reconstructed versions of the original instructions, not verbatim conversation transcripts. ChatGPT conversations are separate from the repository.

## 8. Declaration

AI assistants were used extensively for implementation, technical review, experimentation and documentation. The project followed a human-directed workflow in which AI tools provided assistance, while the human project owner supplied requirements, reviewed findings and made final decisions.
