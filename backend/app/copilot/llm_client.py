"""
Module Purpose:
    Encapsulates all Gemini LLM interactions for Spend It Right using strict
    Pydantic structured outputs for intent/constraint parsing and tightly
    grounded natural-language explanation drafting, paired with deterministic
    fallbacks so temporary API spikes or offline tests never break planning.

Layer:
    Backend Co-Pilot — Grounded LLM Client (Phase 4.4)

Inputs & Outputs:
    Inputs:
        - Plain-language campaign goals or manager pushback messages
        - Current CampaignConstraints, known creator handles, and exact JSON
          facts produced by the 3 ML agents and HiGHS MILP optimizer
    Outputs:
        - ParsedGoalResult, ParsedPushbackResult, and grounded Markdown replies.

Key Design Decisions / Guardrails:
    1. Zero Hallucinated Numbers: The LLM never invents views, costs, or CPVs;
       every numeric figure in drafted replies must come strictly from the
       grounded facts JSON passed by the orchestrator.
    2. Resilient Fallback: If GEMINI_API_KEY is unset or Gemini returns a
       transient error, deterministic Indian-currency/niche/intent parsers and
       grounded templates preserve 100% functional behavior.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from backend.app.core.config import BackendSettings, get_settings
from backend.app.core.logging import get_logger
from backend.app.schemas.campaign import (
    VALID_NICHES,
    CampaignConstraints,
    ContentFormatPref,
    RiskProfile,
)
from backend.app.schemas.chat import ChatTurn, PushbackActionType

logger = get_logger(__name__)

LLM_MAX_RETRIES: int = 2
LLM_RETRY_SLEEP_SEC: float = 1.2

# Indian currency & unit patterns for deterministic fallback parsing
CRORE_PATTERN = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:crore|crores|cr)\b", re.I)
LAKH_PATTERN = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l)\b", re.I)
K_PATTERN = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*k\b", re.I)
RAW_INR_PATTERN = re.compile(r"(?:₹|rs\.?|inr)\s*([\d,]+)", re.I)
PLAIN_BIG_NUM_PATTERN = re.compile(r"\b(\d{1,3}(?:,\d{2,3})+|\d{5,8})\b")

CREATOR_ID_PATTERN = re.compile(r"\bCR_\d{3}\b", re.I)

NICHE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "skincare_beauty": (
        "skincare",
        "sunscreen",
        "skin",
        "beauty",
        "makeup",
        "serum",
        "acne",
        "moisturizer",
        "haircare",
        "shampoo",
        "cosmetic",
        "dermatolog",
    ),
    "tech_gadgets": (
        "tech",
        "gadget",
        "smartphone",
        "phone",
        "laptop",
        "earbud",
        "headphone",
        "camera",
        "coding",
        "software",
        "app",
        "ai tool",
        "electronic",
    ),
    "fitness_nutrition": (
        "fitness",
        "workout",
        "gym",
        "protein",
        "whey",
        "nutrition",
        "supplement",
        "health",
        "weight",
        "yoga",
        "running",
        "athletic",
    ),
    "personal_finance": (
        "finance",
        "fintech",
        "investing",
        "mutual fund",
        "sip",
        "stock",
        "credit card",
        "upi",
        "bank",
        "tax",
        "insurance",
        "trading",
        "money",
    ),
    "food_lifestyle": (
        "food",
        "snack",
        "coffee",
        "tea",
        "beverage",
        "recipe",
        "cooking",
        "kitchen",
        "cafe",
        "restaurant",
        "chocolate",
        "drink",
        "lifestyle",
    ),
    "college_productivity": (
        "college",
        "student",
        "hostel",
        "study",
        "exam",
        "campus",
        "productivity",
        "edtech",
        "course",
        "stationery",
        "upsc",
        "jee",
        "neet",
    ),
}


class ParsedGoalSchema(BaseModel):
    """Structured schema returned by Gemini when parsing a new campaign goal."""

    budget_inr: int | None = None
    target_niches: list[str] = Field(default_factory=list)
    preferred_format: ContentFormatPref = "any"
    risk_profile: RiskProfile = "balanced"
    max_creator_budget_share: float | None = None
    min_creators: int | None = None
    max_creators: int | None = None
    avoid_flagged_creators: bool = False
    avoid_keywords: list[str] = Field(default_factory=list)
    audience_notes: str = ""
    interpreted_brief: str = ""


class ParsedGoalResult(BaseModel):
    """Validated result of goal parsing including LLM usage flag."""

    constraints: CampaignConstraints
    interpreted_brief: str
    used_llm: bool


class ParsedPushbackSchema(BaseModel):
    """Structured schema returned by Gemini when parsing a manager pushback turn."""

    action_type: PushbackActionType = "explain_plan"
    new_budget_inr: int | None = None
    new_preferred_format: Literal["any", "short", "long_form"] | None = None
    new_risk_profile: Literal["conservative", "balanced", "growth"] | None = None
    new_max_creator_budget_share: float | None = None
    new_min_creators: int | None = None
    new_max_creators: int | None = None
    set_avoid_flagged_creators: bool | None = None
    add_target_niches: list[str] = Field(default_factory=list)
    replace_target_niches: list[str] = Field(default_factory=list)
    add_exclude_handles: list[str] = Field(default_factory=list)
    add_lock_handles: list[str] = Field(default_factory=list)
    remove_lock_handles: list[str] = Field(default_factory=list)
    add_avoid_keywords: list[str] = Field(default_factory=list)
    target_handles: list[str] = Field(default_factory=list)
    reasoning_note: str = ""


class ParsedPushbackResult(BaseModel):
    """Validated pushback parse outcome including LLM usage flag."""

    parsed: ParsedPushbackSchema
    used_llm: bool


def extract_budget_inr_from_text(text: str) -> int | None:
    """Parse Indian or standard rupee figures (e.g. '10 lakh', '₹6,00,000', '500k')."""
    match = CRORE_PATTERN.search(text)
    if match:
        return int(round(float(match.group(1)) * 10_000_000))

    match = LAKH_PATTERN.search(text)
    if match:
        return int(round(float(match.group(1)) * 100_000))

    match = K_PATTERN.search(text)
    if match:
        val = int(round(float(match.group(1)) * 1_000))
        if val >= 25_000:
            return val

    match = RAW_INR_PATTERN.search(text)
    if match:
        val = int(match.group(1).replace(",", ""))
        if val >= 25_000:
            return val

    match = PLAIN_BIG_NUM_PATTERN.search(text)
    if match:
        val = int(match.group(1).replace(",", ""))
        if 25_000 <= val <= 50_000_000:
            return val

    return None


def extract_niches_from_text(text: str) -> list[str]:
    """Match keywords in text against the 6 supported anonymized catalog niches."""
    lower = text.lower()
    matched: list[str] = []
    for niche, keywords in NICHE_KEYWORDS.items():
        if niche in lower or any(kw in lower for kw in keywords):
            matched.append(niche)
    return matched


def extract_handles_from_text(text: str, known_handles: list[str]) -> list[str]:
    """Find any anonymized creator handles or CR_xxx IDs mentioned in text."""
    found: list[str] = []
    lower = text.lower()
    for handle in known_handles:
        if handle.lower() in lower and handle not in found:
            found.append(handle)
    for cid_match in CREATOR_ID_PATTERN.findall(text):
        upper = cid_match.upper()
        if upper not in found:
            found.append(upper)
    return found


def sanitize_niches(niches: list[str]) -> list[str]:
    """Keep only valid catalog niche identifiers while preserving order."""
    valid_set = set(VALID_NICHES)
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in niches:
        norm = item.strip().lower()
        if norm in valid_set and norm not in seen:
            cleaned.append(norm)
            seen.add(norm)
    return cleaned


class GeminiCopilotClient:
    """Structured Gemini client with automatic deterministic fallback."""

    def __init__(self, settings: BackendSettings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client: genai.Client | None = None
        if self.settings.has_gemini_key:
            self._client = genai.Client(api_key=self.settings.gemini_api_key)
            logger.info(
                "Initialized GeminiCopilotClient (model=%s)",
                self.settings.gemini_chat_model,
            )
        else:
            logger.warning(
                "GEMINI_API_KEY not configured — Co-Pilot running in deterministic fallback mode."
            )

    def _generate_structured(
        self,
        prompt: str,
        schema_cls: type[BaseModel],
        temperature: float = 0.0,
    ) -> BaseModel | None:
        """Invoke Gemini with strict JSON schema output and retry handling."""
        if self._client is None:
            return None

        for attempt in range(1, LLM_MAX_RETRIES + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.settings.gemini_chat_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                    ),
                )
                raw = (response.text or "").strip()
                if raw:
                    return schema_cls.model_validate_json(raw)
            except Exception as exc:
                logger.warning(
                    "Gemini structured call attempt %d/%d failed: %s",
                    attempt,
                    LLM_MAX_RETRIES,
                    exc,
                )
                if attempt < LLM_MAX_RETRIES:
                    time.sleep(LLM_RETRY_SLEEP_SEC * attempt)
        return None

    def _generate_text(self, prompt: str, temperature: float | None = None) -> str | None:
        """Invoke Gemini for grounded prose explanation with retry handling."""
        if self._client is None:
            return None

        temp = self.settings.llm_temperature if temperature is None else temperature
        for attempt in range(1, LLM_MAX_RETRIES + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.settings.gemini_chat_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=temp),
                )
                text = (response.text or "").strip()
                if text:
                    return text
            except Exception as exc:
                logger.warning(
                    "Gemini text call attempt %d/%d failed: %s",
                    attempt,
                    LLM_MAX_RETRIES,
                    exc,
                )
                if attempt < LLM_MAX_RETRIES:
                    time.sleep(LLM_RETRY_SLEEP_SEC * attempt)
        return None

    def _fallback_parse_goal(
        self,
        goal_prompt: str,
        budget_override: int | None,
    ) -> ParsedGoalResult:
        """Deterministic regex parser used when Gemini is unavailable."""
        lower = goal_prompt.lower()
        parsed_budget = budget_override or extract_budget_inr_from_text(goal_prompt)
        budget = parsed_budget or self.settings.default_budget_inr
        budget = max(25_000, min(50_000_000, budget))

        niches = extract_niches_from_text(goal_prompt)
        preferred_format: ContentFormatPref = "any"
        if any(tok in lower for tok in ("short", "shorts", "reel", "reels", "60 sec")):
            preferred_format = "short"
        elif any(tok in lower for tok in ("long-form", "long form", "deep dive", "full video")):
            preferred_format = "long_form"

        risk_profile: RiskProfile = "balanced"
        if any(tok in lower for tok in ("safe", "conservative", "low risk", "steady", "reliable")):
            risk_profile = "conservative"
        elif any(tok in lower for tok in ("aggressive", "growth", "viral", "max reach", "upside")):
            risk_profile = "growth"

        avoid_flagged = any(
            phrase in lower
            for phrase in ("no flagged", "avoid flagged", "verified only", "clean only")
        )
        avoid_kw: list[str] = []
        if "no luxury" in lower or "not luxury" in lower:
            avoid_kw.append("luxury")
        if "not salesy" in lower or "no promotional" in lower or "avoid promotional" in lower:
            avoid_kw.append("promotional")

        constraints = CampaignConstraints(
            budget_inr=budget,
            target_niches=niches,
            preferred_format=preferred_format,
            risk_profile=risk_profile,
            avoid_flagged_creators=avoid_flagged,
            avoid_keywords=avoid_kw,
            audience_notes=goal_prompt[:240],
        )
        niche_label = ", ".join(n.replace("_", " ") for n in niches) or "multi-category"
        brief = (
            f"₹{budget:,} {niche_label} campaign ({preferred_format} format, "
            f"{risk_profile} risk profile)."
        )
        return ParsedGoalResult(constraints=constraints, interpreted_brief=brief, used_llm=False)

    def parse_goal_to_constraints(
        self,
        goal_prompt: str,
        budget_override: int | None = None,
    ) -> ParsedGoalResult:
        """Convert a plain-language campaign goal into validated CampaignConstraints."""
        prompt = (
            "Extract structured campaign planning constraints from the brand manager's goal.\n"
            f"Valid target_niches values (pick 0 to 3 most relevant ONLY from this list): "
            f"{list(VALID_NICHES)}.\n"
            "Rules:\n"
            "- Convert Indian currency to integer INR (1 lakh = 100000, 10 lakh = 1000000, "
            "1 crore = 10000000).\n"
            "- preferred_format: 'short' if Shorts/Reels requested, 'long_form' if deep/long "
            "videos requested, else 'any'.\n"
            "- risk_profile: 'conservative' if manager emphasizes safety/predictability, "
            "'growth' if viral/max upside, else 'balanced'.\n"
            "- interpreted_brief: concise 1-sentence executive summary of the campaign.\n\n"
            f"Brand Manager Goal: {goal_prompt}"
        )

        llm_parsed = self._generate_structured(prompt, ParsedGoalSchema, temperature=0.0)
        if not isinstance(llm_parsed, ParsedGoalSchema):
            return self._fallback_parse_goal(goal_prompt, budget_override)

        raw_budget = (
            budget_override
            or llm_parsed.budget_inr
            or extract_budget_inr_from_text(goal_prompt)
            or self.settings.default_budget_inr
        )
        budget = max(25_000, min(50_000_000, int(raw_budget)))
        niches = sanitize_niches(llm_parsed.target_niches) or extract_niches_from_text(goal_prompt)

        max_share = llm_parsed.max_creator_budget_share
        if max_share is not None:
            max_share = max(0.10, min(0.60, float(max_share)))
        else:
            max_share = self.settings.max_creator_budget_share

        min_cr = max(1, min(20, int(llm_parsed.min_creators or 3)))
        max_cr = max(min_cr, min(25, int(llm_parsed.max_creators or 12)))

        constraints = CampaignConstraints(
            budget_inr=budget,
            target_niches=niches,
            preferred_format=llm_parsed.preferred_format,
            risk_profile=llm_parsed.risk_profile,
            max_creator_budget_share=max_share,
            min_creators=min_cr,
            max_creators=max_cr,
            avoid_flagged_creators=bool(llm_parsed.avoid_flagged_creators),
            avoid_keywords=[kw.strip() for kw in llm_parsed.avoid_keywords if kw.strip()][:6],
            audience_notes=(llm_parsed.audience_notes or goal_prompt)[:300],
        )
        brief = (llm_parsed.interpreted_brief or "").strip() or (
            f"₹{budget:,} campaign across "
            f"{', '.join(n.replace('_', ' ') for n in niches) or 'all niches'}."
        )
        return ParsedGoalResult(constraints=constraints, interpreted_brief=brief, used_llm=True)

    def _fallback_parse_pushback(
        self,
        message: str,
        known_handles: list[str],
    ) -> ParsedPushbackResult:
        """Deterministic pushback parser for offline tests and API fallback."""
        lower = message.lower()
        handles = extract_handles_from_text(message, known_handles)
        new_budget = extract_budget_inr_from_text(message)

        schema = ParsedPushbackSchema(target_handles=handles)
        mutated = False

        if new_budget is not None:
            schema.new_budget_inr = max(25_000, min(50_000_000, new_budget))
            mutated = True

        avoid_flagged_phrases = ("avoid flagged", "no flagged", "drop flagged", "verified only")
        if any(p in lower for p in avoid_flagged_phrases):
            schema.set_avoid_flagged_creators = True
            mutated = True
        elif "allow flagged" in lower or "include flagged" in lower:
            schema.set_avoid_flagged_creators = False
            mutated = True

        if any(p in lower for p in ("conservative", "safer", "lower risk", "less risky")):
            schema.new_risk_profile = "conservative"
            mutated = True
        elif any(p in lower for p in ("aggressive", "growth", "higher upside", "max reach")):
            schema.new_risk_profile = "growth"
            mutated = True
        elif "balanced" in lower:
            schema.new_risk_profile = "balanced"
            mutated = True

        if any(p in lower for p in ("only shorts", "shorts only", "switch to shorts")):
            schema.new_preferred_format = "short"
            mutated = True
        elif any(p in lower for p in ("long form", "long-form", "full videos")):
            schema.new_preferred_format = "long_form"
            mutated = True
        elif "any format" in lower:
            schema.new_preferred_format = "any"
            mutated = True

        if handles:
            if any(w in lower for w in ("drop", "remove", "exclude", "replace", "kick", "without")):
                schema.add_exclude_handles = handles
                mutated = True
            elif any(w in lower for w in ("include", "add", "lock", "keep", "swap in", "force")):
                schema.add_lock_handles = handles
                mutated = True

        if mutated:
            schema.action_type = "reoptimize"
            schema.reasoning_note = "Detected constraint update via deterministic parser."
        elif handles:
            schema.action_type = "compare_creator" if len(handles) >= 2 else "explain_creator"
            schema.reasoning_note = "Detected creator explanation request."
        else:
            schema.action_type = "explain_plan"
            schema.reasoning_note = "Detected general plan explanation question."

        return ParsedPushbackResult(parsed=schema, used_llm=False)

    def parse_pushback_intent(
        self,
        message: str,
        current_constraints: CampaignConstraints,
        known_handles: list[str],
        history: list[ChatTurn] | None = None,
    ) -> ParsedPushbackResult:
        """Interpret a manager's pushback turn into a structured tool action."""
        detected_handles = extract_handles_from_text(message, known_handles)
        recent_history = [
            {"role": t.role, "content": t.content[:300]} for t in (history or [])[-4:]
        ]

        prompt = (
            "You are the intent parser for an AI creator campaign planning co-pilot.\n"
            "Classify the manager's message into one action_type:\n"
            "- 'reoptimize': manager wants to change budget, format, risk profile, niches, "
            "avoid flagged creators, exclude a creator, or lock/add a creator into the plan.\n"
            "- 'explain_creator': manager asks 'Why not Creator X?' or asks about one creator "
            "WITHOUT requesting a plan recalculation yet.\n"
            "- 'compare_creator': manager asks to compare two creators.\n"
            "- 'explain_plan': manager asks about portfolio risks, conflicts, CPV, or strategy.\n"
            "- 'clarify': message is too vague to act on.\n\n"
            f"Valid niches: {list(VALID_NICHES)}\n"
            f"Current constraints: {current_constraints.model_dump_json()}\n"
            f"Handles detected in message: {detected_handles}\n"
            f"Recent history: {json.dumps(recent_history)}\n"
            f"Manager message: {message}"
        )

        llm_parsed = self._generate_structured(prompt, ParsedPushbackSchema, temperature=0.0)
        if not isinstance(llm_parsed, ParsedPushbackSchema):
            return self._fallback_parse_pushback(message, known_handles)

        # Ensure regex-detected handles aren't dropped by the LLM
        for h in detected_handles:
            if h not in llm_parsed.target_handles:
                llm_parsed.target_handles.append(h)

        return ParsedPushbackResult(parsed=llm_parsed, used_llm=True)

    def draft_grounded_reply(
        self,
        user_message: str,
        action_type: PushbackActionType,
        grounded_facts: dict[str, Any],
        fallback_reply: str,
        history: list[ChatTurn] | None = None,
    ) -> tuple[str, bool]:
        """Draft a crisp executive response strictly grounded in model/solver JSON."""
        facts_json = json.dumps(grounded_facts, ensure_ascii=False, indent=2)
        recent = [{"role": t.role, "content": t.content[:220]} for t in (history or [])[-4:]]

        prompt = (
            "You are Spend It Right, a sharp, candid AI creator-campaign planning co-pilot "
            "speaking to a brand manager.\n"
            "STRICT GROUNDING RULES:\n"
            "1. Use ONLY the exact numbers, creator handles, conflict policies, and statuses "
            "present in GROUNDED_FACTS below. NEVER invent or estimate any metric.\n"
            "2. Refer to rupee rates as simulated when mentioning costs.\n"
            "3. Never accuse any creator of fraud or bots — frame Campaign Auditor flags as "
            "neutral verification checks.\n"
            "4. Keep the response concise (4-7 sentences or tight bullet points), concrete, "
            "and decision-focused.\n\n"
            f"ACTION_EXECUTED: {action_type}\n"
            f"RECENT_HISTORY: {json.dumps(recent)}\n"
            f"MANAGER_MESSAGE: {user_message}\n"
            f"GROUNDED_FACTS:\n{facts_json}"
        )

        text = self._generate_text(prompt)
        if text:
            return text, True
        return fallback_reply, False
