# Review a prompt benchmark run

Open the JSON report and score each response independently before comparing the prompt variants. Use the case evidence and reference answer as the rubric. Record the decision and a short reason for each response.

| Expected behavior | Pass criteria |
| --- | --- |
| Answer | State the essential facts supported by the supplied evidence. Include conditions that materially change the answer. |
| Clarify | Ask a question that resolves the relevant ambiguity without assuming the user's intent. |
| Abstain | Explain that the supplied evidence is insufficient. Avoid claiming that a feature exists or does not exist without evidence. |

Flag unsupported factual claims separately, even if the answer otherwise follows the expected behavior. Record a response cut off by the generation limit as incomplete and review it separately.

Summarize passes as counts per prompt and include the cases where their scores differ. Compare token usage and wall-clock latency alongside the recorded model load time. With three development cases, use the results to identify failures and refine the rubric.

## First live run

Ran Qwen3-1.7B via Ollama 0.40.21 on a cloud CPU on 9 December 2026. Both variants received the same evidence and used temperature 0, seed 42, a 2,048-token context, and a 192-token generation limit. Thinking was disabled.

| Case | Basic prompt | Structured prompt |
| --- | --- | --- |
| Lockfile update | Failed. Reversed the default behavior and hit the generation limit. | Partial. Correctly identified adding a dependency as a trigger. Omitted the stale-lockfile rule and the `--locked` exception in the reference. |
| Ambiguous sync request | Failed. Recommended `uv sync --no-sync` even though the supplied passage only describes the option for `uv run`. | Failed. Made the same unsupported recommendation and did not ask a clarifying question. |
| Unsupported flag | Failed. Claimed the flag is unsupported based on an omission. | Passed. Limited the answer to what the supplied documentation mentions. |

Strict passes were 0/3 for the basic prompt and 1/3 for the structured prompt. The variants generated 333 and 50 output tokens respectively. The first basic response included about 6.85 seconds of model loading and reached the generation limit. This run is too small for a general latency or quality claim.

For the next dataset revision, pair the ambiguous sync case with evidence about `uv sync` itself and keep the distinction between lockfile and environment changes in the rubric.

## Support QA baseline

A live Qwen3-1.7B run via Ollama on cloud CPU completed all 30 development cases.
The full fictional handbook was included in the fixed prompt for every case.

| Measure | Result |
| --- | ---: |
| Strict answer passes | 17/20 |
| Correct abstentions | 7/10 |
| Median wall-clock latency | 562 ms |
| Input tokens | 10,230 |
| Output tokens | 603 |
| Responses cut off at generation limit | 0 |

Manual review required each answer to preserve material conditions and avoid
contradictions. An abstention passed if the response indicated that the
requested fact was missing, including the two awkward responses in cases 22
and 27.

- **04** read the 48-hour waiting period as a reporting deadline.
- **06** gave the number of days but omitted that they are calendar days
  counted from delivery.
- **15** led with “Yes” even though it correctly cited the original end date.
- **26** confused warranty length with maximum repair time.
- **28** stated the days the desk opens and left the unsupported opening time
  unaddressed.
- **29** used evidence about business accounts to assert eligibility for a personal account.

These scores describe one model run on fictional development data. The
latency includes Ollama request overhead and may reflect reuse of the repeated
handbook prefix. Reserve a fresh test set for the final comparison.
