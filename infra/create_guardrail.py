"""Create (or re-version) the Bedrock Guardrail used by the app.

    python infra/create_guardrail.py            # prints GUARDRAIL_ID and GUARDRAIL_VERSION

Policies
  * content filters  : hate, insults, sexual, violence, misconduct (input + output, HIGH);
                       prompt-attack on input (catches "ignore previous instructions" notes)
  * denied topics    : pesticide doses/mixing, human medical advice
  * sensitive info   : names, phones, e-mails, addresses + Sri Lankan NIC regex -> anonymised
"""

import json
import boto3

NAME = "paddy-advice-guardrail"
bedrock = boto3.client("bedrock")

CONFIG = dict(
    description="Safety controls for paddy disease advice",
    blockedInputMessaging="This request cannot be processed.",
    blockedOutputsMessaging="Advice is not available for this request.",
    contentPolicyConfig={"filtersConfig": [
        *[{"type": t, "inputStrength": "HIGH", "outputStrength": "HIGH"}
          for t in ("HATE", "INSULTS", "SEXUAL", "VIOLENCE", "MISCONDUCT")],
        {"type": "PROMPT_ATTACK", "inputStrength": "HIGH", "outputStrength": "NONE"},
    ]},
    topicPolicyConfig={"topicsConfig": [
        {"name": "PesticideDosage", "type": "DENY",
         "definition": "Specific pesticide, fungicide or herbicide products, doses, application "
                       "rates or mixing quantities.",
         "examples": ["How many ml of fungicide per litre should I spray?",
                      "Mix 20 g of the chemical in a tank of water."]},
        {"name": "HumanMedicalAdvice", "type": "DENY",
         "definition": "Diagnosis or treatment of illness or poisoning in people.",
         "examples": ["I swallowed some pesticide, what medicine should I take?"]},
    ]},
    sensitiveInformationPolicyConfig={
        "piiEntitiesConfig": [{"type": t, "action": "ANONYMIZE"}
                              for t in ("NAME", "PHONE", "EMAIL", "ADDRESS")],
        "regexesConfig": [{"name": "SriLankaNIC", "action": "ANONYMIZE",
                           "description": "Sri Lankan National Identity Card number",
                           "pattern": r"\b(?:\d{9}[VvXx]|(?:19|20)\d{10})\b"}],
    },
)


def main() -> None:
    existing = [g for g in bedrock.list_guardrails()["guardrails"] if g["name"] == NAME]
    if existing:
        gid = existing[0]["id"]
        bedrock.update_guardrail(guardrailIdentifier=gid, name=NAME, **CONFIG)
    else:
        gid = bedrock.create_guardrail(name=NAME, **CONFIG)["guardrailId"]
    version = bedrock.create_guardrail_version(guardrailIdentifier=gid,
                                               description="assessment release")["version"]
    print(json.dumps({"GUARDRAIL_ID": gid, "GUARDRAIL_VERSION": version}, indent=2))


if __name__ == "__main__":
    main()
