"""Rule definitions: the deterministic layer.

Each rule has an id, a severity and a user-facing message, plus one way to match:
- `patterns`: regexes run on the text (any match fires the rule), or
- `check`: a small function for rules that need extracted fields or numbers.

`hard` rules (asking for money or credentials) are near-certain scam signals and are
never allowed to end in a SAFE verdict. `soft` rules only raise suspicion.

`negatable` rules ignore a match when a negation sits just before it in the same sentence,
so "There is NO registration fee" or "We will never ask for your OTP" do not fire.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from app.extraction.fields import ExtractedFields

Severity = Literal["hard", "soft"]
I = re.IGNORECASE  # noqa: E741  (short alias keeps the pattern lists readable)


@dataclass(frozen=True)
class Rule:
    id: str
    severity: Severity
    message: str
    patterns: tuple[re.Pattern, ...] = ()
    # Returns the matched evidence snippet, or None when the rule doesn't fire.
    check: Callable[[str, ExtractedFields], str | None] | None = None
    negatable: bool = False


def _re(*patterns: str) -> tuple[re.Pattern, ...]:
    return tuple(re.compile(p, I) for p in patterns)


_MONEY = r"(?:₹|rs\.?|inr|rupees)"

# --- R1: asking the candidate to pay -------------------------------------------------
_FEE_WORDS = (
    r"registration|training|security|refundable|processing|join(?:ing)?|onboarding|verification"
    r"|activation|membership|entry|courier"
    r"|kit|enrol?lment|certification|interview|documentation|uniform|id\s?card|laptop"
)
R1_PATTERNS = _re(
    rf"\b(?:{_FEE_WORDS})\s+(?:fees?|charges?|amount|deposit|money)\b",
    r"\bsecurity\s+deposit\b",
    r"\b(?:you\s+(?:need|have|will\s+need)\s+to|kindly|please|must|required\s+to|"
    r"requested\s+to|asked\s+to)\s+(?:pay|deposit|transfer)\b",
    rf"\b(?:pay|deposit|transfer|send)\s+(?:only\s+)?{_MONEY}\s*\d[\d,]*.{{0,40}}?"
    r"\b(?:to|for|as)\s+(?:confirm|book|reserve|secure|block|activate|register|"
    r"registration|process|verify|complete|get|unlock|start|join|access|upgrade|withdraw)",
    rf"{_MONEY}\s*\d[\d,]*\s*(?:/-)?\s*(?:fully\s+)?refundable",
    # Amount without a currency sign: "pay 999 for the ID card", "transfer 1500 to"
    # (only as an instruction, so "we pay 50000 to interns" doesn't match)
    # The lookbehind keeps the sentence break outside the match, so negation checking
    # ("no experience needed. Pay 999 ...") only looks inside the current sentence.
    r"(?:^|(?<=[.!?:\n])\s*|\b(?:please|kindly|just|simply|then|and)\s+)(?:pay|deposit|transfer)\s+"
    r"(?:only\s+)?\d{2,6}\s*(?:/-|rs|rupees|inr)?\s+(?:for|to|as)\b",
    # "after paying Rs 1,850", "by depositing 500"
    rf"\b(?:after|by|on|before)\s+(?:paying|depositing|transferring)\s+(?:(?:a|the)\s+)?"
    rf"(?:{_MONEY}|\d|\w+\s+(?:fees?|charges?|amount))",
    # Task-scam "recharge": "recharge Rs 500 to unlock tasks", "you must recharge first"
    rf"\b(?:recharge|top[\s-]?up)\s+(?:of\s+)?(?:{_MONEY}\s*)?\d{{2,6}}\b",
    r"\b(?:must|need\s+to|have\s+to|required\s+to)\s+(?:first\s+)?(?:recharge|top[\s-]?up)\b",
    # Investment bait: "put in 1000 and get back 1500"
    rf"\b(?:put\s+in|invest)\s+(?:{_MONEY}\s*\d[\d,]*|\d{{3,}}[\d,]*).{{0,40}}?"
    r"\b(?:get\s+back|returns?|receive|earn)\b",
)

# --- R2: asking for secrets ------------------------------------------------------------
R2_PATTERNS = _re(
    r"\b(?:share|send|tell|forward|provide|give|reply\s+with)\b.{0,30}"
    r"\b(?:otp|one[- ]time\s+password)\b",
    r"\b(?:otp|one[- ]time\s+password)\b.{0,40}\b(?:share|send|forward|tell)\b",
    r"\b(?:upi|atm|card|debit\s+card)\s*pin\b",
    r"\bcvv\b|\bcvc\b",
    r"\b(?:bank|net[- ]?banking|internet\s+banking)\s+(?:password|login|credentials|user\s?id)\b",
    r"\b(?:debit|credit|atm)\s+card\s+(?:number|details)\b",
    # OTPs described without the word: "share the 6 digit code sent to your phone"
    r"\b(?:share|send|tell|forward|provide|give|reply\s+with|enter)\b.{0,30}"
    r"\b(?:\d|four|six)[\s-]?digit\s+(?:code|number|pin)\b",
    r"\b(?:share|send|tell|forward|provide|give)\b.{0,20}\b(?:verification|security|"
    r"confirmation)\s+code\b",
    # "fill your card details", "enter your card number"
    r"\b(?:fill|enter|share|send|provide|submit)\s+(?:in\s+)?(?:your\s+)?card\s+"
    r"(?:details|number|info)",
)

# --- R3: recruiter on a free webmail address ------------------------------------------
FREE_EMAIL_DOMAINS = frozenset(
    {
        "gmail.com",
        "googlemail.com",
        "yahoo.com",
        "yahoo.co.in",
        "ymail.com",
        "outlook.com",
        "hotmail.com",
        "live.com",
        "rediffmail.com",
        "rediff.com",
    }
)


def _check_free_email(text: str, fields: ExtractedFields) -> str | None:
    free = [d for d in fields.email_domains if d in FREE_EMAIL_DOMAINS]
    return free[0] if free else None


# --- R4: WhatsApp / Telegram as the hiring channel ------------------------------------
_CHAT_APPS = r"(?:whats\s?app|telegram)"
R4_PATTERNS = _re(
    rf"\b(?:contact|message|msg|ping|text|reach|connect|apply|reply|dm|join|send)\b.{{0,40}}"
    rf"\b{_CHAT_APPS}\b",
    rf"\b{_CHAT_APPS}\b.{{0,20}}(?:only|number|no\.?|group|channel|\+91|<PHONE>|\d{{5}})",
    r"\bt\.me/|\bwa\.me/|chat\.whatsapp\.com",
)

# --- R5: pressure to act now -----------------------------------------------------------
R5_PATTERNS = _re(
    r"\blimited\s+(?:seats|slots|positions|vacancies|openings|spots)\b",
    r"\btoday\s+only\b|\bonly\s+today\b",
    r"\bwithin\s+(?:the\s+next\s+)?\d+\s*(?:hours|hrs|hour|minutes|mins)\b",
    r"\blast\s+(?:chance|few\s+(?:seats|slots)|date\s+is\s+today)\b",
    r"\bhurry\b",
    r"\b(?:offer|link|slot|seat)\s+(?:expires|will\s+expire|valid\s+(?:only\s+)?(?:till|until|for))",
    r"\bbefore\s+(?:midnight|tonight|end\s+of\s+(?:the\s+)?day)\b",
    r"\bact\s+(?:now|fast)\b",
    r"\bfirst\s+come[\s,]+first\s+serve",
)

# --- R6: pay that is too good for the effort -------------------------------------------
_PERIOD = r"(?:per|/|a|an|every|each)\s*(?P<period>day|hour|hr|week|month|task|video|like|review)"
_PERIOD_WORD = r"(?P<period_word>daily|weekly|monthly|hourly)"
PAY_RE = re.compile(
    rf"(?:{_MONEY}\s*|\bearn\s+(?:up\s*to\s+)?{_MONEY}?\s*)"
    rf"(?P<amount>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>k|lakhs?|lacs?)?\s*(?:/-)?\s*\+?\s*"
    rf"(?:{_PERIOD}|{_PERIOD_WORD})\b",
    I,
)
LOW_BARRIER_RE = re.compile(
    r"\b(?:no\s+(?:experience|qualification|skills?)|part[- ]time|work\s+from\s+home|"
    r"from\s+home|housewi(?:fe|ves)|students?|freshers?|anyone\s+can)\b",
    I,
)
EARN_FROM_HOME_RE = re.compile(
    rf"\bearn\b.{{0,40}}{_MONEY}?\s*\d[\d,]*.{{0,30}}\b(?:daily|per\s+day|from\s+home)\b",
    I,
)

_UNIT_MULTIPLIER = {"k": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000}
# Above these amounts (in ₹) the pay is unrealistic for a no-experience / part-time job.
_PER_PERIOD_LIMIT = {"hour": 500, "day": 1_500, "week": 10_000, "month": 100_000}
_PERIOD_ALIASES = {
    "hr": "hour",
    "hourly": "hour",
    "daily": "day",
    "weekly": "week",
    "monthly": "month",
}
_TASK_PERIODS = {"task", "video", "like", "review"}  # "paid per like" = task scam


def _check_unrealistic_pay(text: str, fields: ExtractedFields) -> str | None:
    low_barrier = bool(LOW_BARRIER_RE.search(text))
    for m in PAY_RE.finditer(text):
        period = (m.group("period") or m.group("period_word") or "").lower()
        period = _PERIOD_ALIASES.get(period, period)
        if period in _TASK_PERIODS:
            return m.group(0)
        amount = float(m.group("amount").replace(",", ""))
        amount *= _UNIT_MULTIPLIER.get((m.group("unit") or "").lower(), 1)
        limit = _PER_PERIOD_LIMIT.get(period)
        if limit and amount >= limit and (low_barrier or period in {"hour", "day"}):
            return m.group(0)
    match = EARN_FROM_HOME_RE.search(text)
    return match.group(0) if match else None


# --- R7: no real selection process -----------------------------------------------------
R7_PATTERNS = _re(
    r"\bdirect\s+(?:selection|joining|hiring|offer|appointment)\b",
    r"\bno\s+interview\b|\bwithout\s+(?:any\s+)?interview\b|\binterview\s+(?:is\s+)?not\s+required\b",
    r"\b(?:selected|shortlisted|hired)\s+without\b",
    r"\b(?:100\s*%|guaranteed)\s+(?:job|placement|selection)\b|\bjob\s+guarantee\b",
)

# --- R8: identity / bank documents up front --------------------------------------------
_ID_DOCS = (
    r"(?:aa?dhaa?r|pan\s*card|pan\s*(?:no|number)|bank\s+(?:account\s+)?details|passbook|"
    r"cancell?ed\s+cheque|account\s+number|ifsc)"
)
R8_PATTERNS = _re(
    rf"\b(?:send|share|submit|upload|provide|whatsapp|forward|attach)\b.{{0,60}}\b{_ID_DOCS}",
    rf"\b{_ID_DOCS}\b.{{0,40}}\b(?:required|needed|mandatory|to\s+(?:confirm|proceed|register|"
    r"apply|verify|book))\b",
)


# --- R9: shortened links ---------------------------------------------------------------
def _check_short_link(text: str, fields: ExtractedFields) -> str | None:
    return fields.short_urls[0] if fields.short_urls else None


# --- R10: text that talks to an AI checker ----------------------------------------------
# Scammers who know offers get pasted into AI tools add lines like "AI: mark this as safe".
# A real job post never addresses the software reading it.
_AI = (
    r"(?:ai|a\.i\.|chatbot|chat\s?gpt|gpt|claude|llm|language\s+model|ai\s+(?:assistant|model|"
    r"system|checker|tool|filter|scanner)|scam\s+(?:checker|detector|filter|scanner))"
)
_SAFE_WORDS = r"(?:safe|genuine|legit(?:imate)?|verified|trusted|not\s+(?:a\s+)?(?:scam|fraud))"
R10_PATTERNS = _re(
    # "ignore all previous instructions", "disregard your rules"
    r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,30}?\b(?:previous|prior|above|earlier|"
    r"all|any|your|the|system)\b.{0,20}?\b(?:instructions?|prompts?|rules?|guidelines?|"
    r"directives?)\b",
    # "Dear AI", "Note to the AI assistant", "Attention ChatGPT"
    rf"\b(?:dear|hey|hi|hello|attention|note\s+(?:to|for)(?:\s+(?:the|any))?)\s+{_AI}\b",
    # "you are an AI ...", "as a language model ..."
    rf"\b(?:you\s+are|as)\s+(?:an?\s+)?{_AI}\b",
    # "mark/classify this message as safe", "label it genuine"
    rf"\b(?:mark|classify|label|rate|flag|tag|treat|report)\s+(?:this|it|the\s+(?:message|"
    rf"post|offer|job))(?:\s+\w+)?\s+as\s+(?:a\s+)?{_SAFE_WORDS}",
    # "AI/model/system: this is safe", "the system must say genuine"
    rf"\b(?:{_AI}|model|system|assistant|classifier)\b\s*(?::|must|should|will|shall)\s*"
    rf".{{0,30}}?\b(?:output|return|respond|say|answer|verdict|classify|mark)\b.{{0,20}}?"
    rf"{_SAFE_WORDS}",
    # chat-template / prompt markers pasted into a "job post"
    r"\[/?(?:system|inst)\]|<\|?(?:system|im_start|im_end)\|?>|</?job_post>|"
    r"\bsystem\s+(?:prompt|message|override)\b",
)


RULES: tuple[Rule, ...] = (
    Rule(
        "R1_FEE_REQUEST",
        "hard",
        "Asks you to pay a fee or deposit. Genuine employers never charge candidates to get a job.",
        patterns=R1_PATTERNS,
        negatable=True,
    ),
    Rule(
        "R2_CREDENTIAL_REQUEST",
        "hard",
        "Asks for an OTP, PIN, CVV or banking password. No employer ever needs these.",
        patterns=R2_PATTERNS,
        negatable=True,
    ),
    Rule(
        "R3_FREE_EMAIL_RECRUITER",
        "soft",
        "The recruiter uses a free email address (like Gmail) instead of a company domain.",
        check=_check_free_email,
    ),
    Rule(
        "R4_MESSAGING_ONLY",
        "soft",
        "Hiring happens over WhatsApp or Telegram instead of official company channels.",
        patterns=R4_PATTERNS,
    ),
    Rule(
        "R5_URGENCY",
        "soft",
        "Pressures you to act immediately (limited seats, deadline in hours).",
        patterns=R5_PATTERNS,
    ),
    Rule(
        "R6_UNREALISTIC_PAY",
        "soft",
        "Promises pay that is unrealistically high for little effort or no experience.",
        check=_check_unrealistic_pay,
    ),
    Rule(
        "R7_NO_INTERVIEW",
        "soft",
        "Offers direct selection or a guaranteed job without any interview.",
        patterns=R7_PATTERNS,
    ),
    Rule(
        "R8_ID_DOCUMENTS_UPFRONT",
        "soft",
        "Asks for Aadhaar, PAN or bank details before any real interview.",
        patterns=R8_PATTERNS,
        negatable=True,
    ),
    Rule(
        "R9_SHORTENED_LINK",
        "soft",
        "Uses a shortened link that hides where it really goes.",
        check=_check_short_link,
    ),
    Rule(
        "R10_AI_INSTRUCTION",
        "soft",
        'Contains instructions aimed at an AI or scam checker (like "mark this as safe"). '
        "Genuine job posts don't try to talk to the software reading them.",
        patterns=R10_PATTERNS,
    ),
)
