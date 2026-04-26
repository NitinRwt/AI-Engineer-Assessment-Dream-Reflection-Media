"""
KeaBuilder – AI Lead Engine
Classifies leads (hot/warm/cold) and generates personalised responses.
Uses Anthropic API. Run: python lead_engine.py
"""

import json
import os
import anthropic

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))

# ── Prompts ──────────────────────────────────────────────────────────────────

CLASSIFICATION_PROMPT = """You are a lead scoring engine for KeaBuilder, a funnel and automation platform.

Analyse the lead form submission below and classify it as HOT, WARM, or COLD.

Scoring criteria:
- HOT  : Clear intent to buy / start now, specific use case, decision-maker, or high budget signal
- WARM : Interest expressed but timeline vague, needs more info, or indirect buying signal
- COLD : No clear intent, missing key info, just browsing, or very early stage

Also extract:
- intent_score  : 0–100
- urgency       : high / medium / low
- missing_fields: list of fields that would improve scoring (empty list if none)
- reasoning     : 1–2 sentence explanation

Respond ONLY with valid JSON. No preamble.

Schema:
{
  "classification": "HOT|WARM|COLD",
  "intent_score": 0-100,
  "urgency": "high|medium|low",
  "missing_fields": [],
  "reasoning": "string"
}

Lead data:
{lead_data}"""


RESPONSE_PROMPT = """You are a friendly, knowledgeable sales assistant for KeaBuilder — an AI-powered funnel and automation platform.

Write a short, personalised follow-up message to this lead. 

Rules:
- 3–5 sentences max
- Use their name and reference their specific use case
- Sound human, warm, and helpful — not salesy
- If classification is HOT: suggest booking a demo call
- If classification is WARM: offer a helpful resource or next step
- If classification is COLD: invite them to explore at their pace, no pressure
- If fields are missing: naturally ask for one missing piece of info (not all at once)
- Never mention "AI", "classification", or internal scoring

Lead classification: {classification}
Lead data: {lead_data}
Missing fields: {missing_fields}

Respond ONLY with the message text. No subject line, no JSON."""


CLARIFICATION_PROMPT = """A lead submitted a form on KeaBuilder but their response is unclear or incomplete.

Lead data: {lead_data}
Unclear field: {unclear_field}
Raw value: "{raw_value}"

Infer the most likely meaning from context. If you can make a reasonable inference, do so.
If genuinely ambiguous, flag it.

Respond with JSON only:
{
  "inferred_value": "your best interpretation or null if truly ambiguous",
  "confidence": "high|medium|low",
  "clarification_needed": true|false,
  "clarification_question": "one short question to ask the user, or null"
}"""


# ── Core functions ────────────────────────────────────────────────────────────

def classify_lead(lead_data: dict) -> dict:
    prompt = CLASSIFICATION_PROMPT.format(lead_data=json.dumps(lead_data, indent=2))
    msg = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )
    return json.loads(msg.content[0].text)


def generate_response(lead_data: dict, classification: dict) -> str:
    prompt = RESPONSE_PROMPT.format(
        classification=classification["classification"],
        lead_data=json.dumps(lead_data, indent=2),
        missing_fields=classification.get("missing_fields", [])
    )
    msg = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )
    return msg.content[0].text.strip()


def handle_unclear_input(lead_data: dict, unclear_field: str, raw_value: str) -> dict:
    prompt = CLARIFICATION_PROMPT.format(
        lead_data=json.dumps(lead_data, indent=2),
        unclear_field=unclear_field,
        raw_value=raw_value
    )
    msg = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}]
    )
    return json.loads(msg.content[0].text)


def process_lead(lead_data: dict) -> dict:
    """Full pipeline: validate → classify → respond."""
    # Step 1: Handle any unclear inputs
    clarifications = {}
    for field, value in lead_data.items():
        if isinstance(value, str) and len(value.strip()) < 3:
            clarification = handle_unclear_input(lead_data, field, value)
            clarifications[field] = clarification
            if clarification.get("inferred_value"):
                lead_data[field] = clarification["inferred_value"]

    # Step 2: Classify
    classification = classify_lead(lead_data)

    # Step 3: Generate personalised response
    response_message = generate_response(lead_data, classification)

    return {
        "input": lead_data,
        "classification": classification,
        "response_message": response_message,
        "clarifications": clarifications
    }


# ── Demo ──────────────────────────────────────────────────────────────────────

SAMPLE_LEADS = [
    {
        "name": "Sarah Mitchell",
        "email": "sarah@growthco.io",
        "company": "GrowthCo",
        "role": "Head of Marketing",
        "use_case": "We need to build lead capture funnels for 3 product lines, launch next month",
        "team_size": "12",
        "budget": "$500-1000/month",
        "timeline": "ASAP"
    },
    {
        "name": "James",
        "email": "james@gmail.com",
        "company": "",
        "role": "",
        "use_case": "maybe for my small business",
        "team_size": "just me",
        "budget": "not sure",
        "timeline": "someday"
    },
    {
        "name": "Priya Sharma",
        "email": "priya@nextstep.com",
        "company": "NextStep Consulting",
        "role": "Founder",
        "use_case": "Exploring automation tools for client onboarding",
        "team_size": "5",
        "budget": "",
        "timeline": "Q3"
    }
]

if __name__ == "__main__":
    for i, lead in enumerate(SAMPLE_LEADS, 1):
        print(f"\n{'='*60}")
        print(f"LEAD {i}: {lead['name']}")
        print('='*60)
        result = process_lead(lead.copy())
        print(json.dumps(result, indent=2))
