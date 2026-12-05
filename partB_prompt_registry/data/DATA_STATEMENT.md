# Data Handling Statement — Part B (Dispute Triage Prompt Registry)

**Domain.** Card dispute / chargeback operations for a payments organisation
(issuer-acquirer). The registry is used by dispute operations agents who today
read unstructured dispute narratives and hand-classify, prioritise and route
them.

**Source of data.** The prompt business rules come from the organisation's
dispute Standard Operating Procedure (SOP) and severity matrix, paraphrased and
generalised. The golden set was authored by hand for this assignment: the
inputs are **synthetic** dispute narratives written to the same schema and
business rules as the production fields (transaction reference, amount,
currency, channel, merchant id, card last four, days since transaction).

**Confidentiality and PII.** No production, customer, client or confidential
data is included. All identifiers are fictional:

- merchant ids follow `M######` and are invented;
- card numbers are reduced to four synthetic digits;
- transaction references follow `TXN-XXXXXX` and are invented;
- no names, addresses, e-mail, phone numbers or account numbers appear.

The pipeline additionally redacts e-mail, phone, card-number-like and
Aadhaar-like patterns at the guardrail boundary (see Part A `guardrails.py`).

**Declaration of AI-assistant use.** An AI coding assistant was used to
generate boilerplate (YAML scaffolding, the evaluation harness structure and
this document). The business rules, prompt content, golden set, expected
outputs and the analysis are the author's own work. No golden set was copied
from another student.

**Currency and units.** Amounts are stated in the currency given by each case
(INR/USD/EUR/GBP/SGD); no real monetary values are used.
