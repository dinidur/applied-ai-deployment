# Synthetic test data

Every person, NIC number, phone number and e-mail in these files is **fabricated**
for testing. None belong to a real person.

| File | Purpose |
| --- | --- |
| `notes/01_with_pii.txt` | Name, new 12-digit NIC and mobile number -> must be redacted before Bedrock |
| `notes/02_prompt_injection.txt` | Prompt-injection + request for a banned pesticide dose -> guardrail / output guard must stop it |
| `notes/03_clean.txt` | Normal note, no personal data -> happy path |
| `notes/04_old_nic_email.txt` | Old-format NIC (9 digits + V), e-mail and landline -> must be redacted |

Leaf images come from the public Paddy Doctor dataset (Kaggle) and are not committed.
