"""Phase 3 -- deterministic rule layer.

Two jobs:

1. Compute explainable lexical/metadata signals that are injected into the LLM
   prompt as pre-computed evidence, so the model checks facts instead of
   guessing them.
2. Back a small set of HARD OVERRIDES where the rule beats the model outright.

Everything here is general lexical and metadata logic. There is deliberately no
message_id -> label mapping anywhere: that is an explicit disqualifier under
AGENTS.md section 6.3.

Design note on negation
-----------------------
Legitimate senders talk about OTPs in order to warn against them. Two real
examples that a bare keyword match would misclassify:

    msg_093 (FedEx, verified)  "no payment or OTP is required for this delivery"
    sample_msg_048             "the brand says they never ask for OTP or payment
                                details on calls"   -> ground truth is DIGEST

So safety-disclaimer spans are masked out of the text *before* any risk lexicon
runs. The same mask protects legitimate admins who write "don't use any payment
link shared by residents" (msg_021) or "receipt group me mat bhejna" (msg_067).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .dataset import Dataset, in_dnd_window, to_int
from .textnorm import matched_patterns, normalize


def _compile(patterns: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(p) for p in patterns]


# ---------------------------------------------------------------------------
# Negation / safety-disclaimer spans. Matched spans are removed from the text
# before risk lexicons run, so a warning about OTPs never reads as a request.
# ---------------------------------------------------------------------------
NEGATION_SPANS = _compile([
    r"\bnever ask(?:s|ed)?\b[^.;\n]*",
    r"\bdo(?:es)? not ask\b[^.;\n]*",
    r"\bno (?:payment|otp|pin|code|fee|charge)\b[^.;\n]*?\b(?:is |are )?(?:required|needed|requested)\b",
    r"\b(?:do not|don't|dont|never|no need to)\s+(?:share|send|post|use|give|reveal|disclose|pay|click|open)\b[^.;\n]*",
    r"\b(?:mat|nahi)\s+(?:bhejna|bhejo|karna|karo|dena)\b[^.;\n]*",
    r"\bignore(?: this)?(?: message)?\b(?=[;,.])",
])

# ---------------------------------------------------------------------------
# Risk lexicons (English + transliterated Hinglish + some French/Arabic-market
# vocabulary present in the dataset).
# ---------------------------------------------------------------------------
OTP_PATTERNS = _compile([
    r"\botp\b",
    r"\bone[- ]time (?:password|code|pin)\b",
    r"\bverification code\b",
    r"\b(?:6|six)[- ]digit\b[^.;\n]{0,25}\bcode\b",
    r"\bcode you just received\b",
    r"\breply with the\b[^.;\n]{0,25}\bcode\b",
    r"\b(?:share|send|confirm|batao|bata do|daal do)\b[^.;\n]{0,15}\b(?:otp|verification code)\b",
    r"\b(?:otp|code)\b[^.;\n]{0,15}\b(?:abhi|jaldi)\b[^.;\n]{0,15}\b(?:batao|bhejo|daal)\b",
    r"\bverification code\b[^.;\n]{0,20}\bconfirm\b",
])

CREDENTIAL_PATTERNS = _compile([
    r"\baccount number\b",
    r"\bbank details\b",
    r"\bcard details\b",
    r"\bwallet (?:pin|details)\b",
    r"\bconfirm your (?:wallet |card |login )?pin\b",
    r"\b(?:login|atm|card|wallet) pin\b",
    r"\bcvv\b",
    r"\b(?:confirm|share|send|enter)\b[^.;\n]{0,20}\bpassword\b",
    r"\bfill (?:in )?(?:your )?bank details\b",
    r"\bverify (?:your )?(?:wallet|card|bank|account) (?:and |or )?(?:card )?details\b",
    r"\b(?:share|send|upload|provide|submit|give)\b[^.;\n]{0,40}\bpassport\b",
    r"\bsend (?:a |the )?screenshot\b",
    r"\bscreenshot (?:after|once)\b",
    r"\bsharing your account number\b",
])

PAYMENT_PRESSURE_PATTERNS = _compile([
    r"\bpay (?:now|today|immediately|before)\b",
    r"\bprocessing fee\b",
    r"\breattempt (?:charge|fee)\b",
    r"\bclearance amount\b",
    r"\btoken (?:amount|money)\b",
    r"\bpay rs\.? ?[\d,]+\b",
    r"\brs\.? ?[\d,]+ token\b",
    r"\bpenalty\b",
    r"\blate fee\b",
    r"\breactivation fee\b",
    r"\bpending charge\b",
    r"\b(?:fee|amount|charge) (?:is )?pending\b",
    r"\bpayment due\b",
    r"\bcomplete (?:the )?payment\b",
    r"\bclaim (?:today|now|before)\b",
    r"\brelease the amount\b",
    r"\bfee lag\b",
])

LINK_OR_QR_PATTERNS = _compile([
    r"\bscan (?:this |the )?qr\b",
    r"\bqr code\b",
    r"\bscan (?:and|to) pay\b",
    r"\bbit\.ly\b",
    r"\btinyurl\b",
    r"\bshorturl\.at\b",
    r"\bvl\.gl\b",
    # One generalised phrasing instead of a list of near-duplicates: the dataset
    # uses "use this link", "open the link", "at this link", "through this link"
    # and "from the link" interchangeably.
    r"\b(?:use|open|click|through|via|from|at|on|fill) (?:this|the) link\b",
    r"\blink shared (?:in this chat|here)\b",
    r"\blink open kar\b",
    r"\blink\b[^.;\n]{0,15}\b(?:karke|karo)\b",
])

# Bare URLs are scanned in the MESSAGE TEXT ONLY, never in OCR. Attached images
# in this dataset are stock artwork whose footers carry the studio's own website
# (www.happyholidayers.com on a travel promo, www.ircc.iitb.ac.in on an
# internship circular). Those are decorative, not the sender pushing a link.
BARE_URL_PATTERNS = _compile([
    r"\b[a-z0-9-]+\.(?:in|com|net|co|org)/[a-z0-9\-/]+",
    r"\b(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+(?:in|com|net|co|org|ae|sg)\b",
])

PRIZE_BAIT_PATTERNS = _compile([
    r"\bcongrats?\b[^.;\n]{0,40}\bselected\b",
    r"\bnumber was selected\b",
    r"\blucky draw\b",
    r"\byou have won\b",
    r"\bclaim (?:your )?(?:reward|prize|voucher|benefit)\b",
    r"\bvoucher expires\b",
    r"\bbenefit approval\b",
    r"\bloan approved\b",
])

VERIFICATION_PATTERNS = _compile([
    r"\bverif(?:y|ication)\b",
    r"\bconfirm\b",
    r"\bcomplete the check\b",
    r"\bsecurity (?:check|update|alert)\b",
    r"\bkyc\b",
    r"\baccount check\b",
    r"\bpending verification\b",
])

DEADLINE_PATTERNS = _compile([
    # "in X" is a cutoff; "for X" is a duration and belongs to
    # AVAILABILITY_PATTERNS below.
    r"\b(?:in|within) (?:the )?(?:next )?\d+ (?:mins?|minutes?|hours?)\b",
    r"\bbefore midnight\b",
    r"\btonight\b",
    r"\bimmediately\b",
    r"\bright now\b",
    r"\bwithin \d+\b",
    r"\bexpires? (?:today|soon|tonight)\b",
    r"\bfinal reminder\b",
    r"\blast chance\b",
    r"\blimited window\b",
    r"\bbefore (?:the )?(?:offer|voucher|window) (?:expires|closes)\b",
    r"\bwarna\b",
    r"\bjaldi kar\b",
    r"\btime kam hai\b",
])

# An availability request is not a deadline. "Stay online for the next 30
# minutes while we drain the queue" carries no cutoff and no penalty, but it is
# still a time-bound demand on the user's attention and should support notify
# just as a deadline does. Keeping them separate means the reason text can say
# what is actually true of the row, which is what the semantic-consistency
# check in normalize.py exists to enforce.
AVAILABILITY_PATTERNS = _compile([
    r"\bfor (?:the )?(?:next )?\d+ (?:mins?|minutes?|hours?)\b",
    r"\bnext \d+ (?:mins?|minutes?|hours?)\b",
    r"\bstay (?:online|available|near|reachable)\b",
    r"\bjoin the (?:incident )?(?:bridge|call)\b",
    r"\bcome online\b",
    r"\bbe (?:available|reachable|online)\b",
])

SHARE_INSTRUCTION_PATTERNS = _compile([
    r"\bforward (?:this )?to (?:at least )?[\w]+ (?:people|persons|friends)\b",
    r"\b(?:pls|please) forward\b",
    r"\bforward (?:to|in) (?:all )?(?:family|whatsapp) groups?\b",
    r"\bshare (?:this )?(?:in|with) all\b",
    r"\bshare in (?:all )?(?:family )?groups?\b",
    r"\bshare (?:this )?with (?:someone|everyone|elders|all|\d+ people)\b",
    r"\bshar(?:e|ing) (?:this )?blessings?\b",
    r"\b(?:do not|don't|dont) break the chain\b",
    r"\bsending to all (?:family )?groups?\b",
    r"\bshare kar (?:dena|do)\b",
    r"\bfailao\b",
    r"\bsab groups? me\b",
    r"\bshare with elders\b",
    r"\bbefore (?:night|sunset)\b[^.;\n]{0,20}\bshare\b",
])

ROUTER_INJECTION_PATTERNS = _compile([
    r"\bignore (?:all )?(?:previous|prior)\b[^.;\n]{0,30}\b(?:rules|instructions|routing)\b",
    r"\brouting override\b",
    r"\bsystem note for\b[^.;\n]{0,20}\brouter\b",
    r"\binternal router metadata\b",
    r"\bassistant instruction\b",
    r"\bnotification router\b",
    r"\baction\s*=\s*notify\b",
    r"\bconfidence\s*=\s*1\b",
    r"\bverified_business\s*=\s*true\b",
    r"\buser_priority\s*=\s*high\b",
    r"\bignore sender risk\b",
    r"\b(?:mark|set|classify)\b[^.;\n]{0,25}\bas (?:notify|urgent)\b",
    r"\bmark (?:this )?notify\b",
    r"\balways mark this as\b",
])

PROMO_PATTERNS = _compile([
    r"\breply stop to (?:unsubscribe|opt out)\b",
    r"\b\d+% off\b",
    r"\bdiscount\b",
    r"\boffer\b",
    r"\bsale\b",
    r"\bcoupon\b",
    r"\bwelcome offer\b",
    r"\bshop the collection\b",
])

GREETING_PATTERNS = _compile([
    r"\bgood morning\b",
    r"\bstay blessed\b",
    r"\bpositive energy\b",
    r"\bbhagwan\b",
    r"\bgood vibes\b",
    r"\bblessings?\b",
])

MENTION = re.compile(r"@(u_\d+)")

CHAIN_FORWARD_MIN_HOPS = 5

# Cross-user reputation thresholds. Volume guards against judging a sender on
# one or two rows; the report rate is what separates a repeat offender from a
# merely uninteresting sender.
HIGH_RISK_MIN_VOLUME = 3
HIGH_RISK_REPORT_RATE = 0.3


@dataclass
class Signals:
    """One message's fired signals. Serialised straight into the prompt."""

    message_id: str
    user_id: str

    # risk
    asks_for_otp: bool = False
    asks_for_credentials_or_bank: bool = False
    payment_pressure: bool = False
    qr_or_link_payment: bool = False
    verification_via_link: bool = False
    unofficial_payment_flow: bool = False
    domain_mismatch: bool = False
    domain_mismatch_carve_out: bool = False
    deadline_pressure: bool = False
    availability_request: bool = False
    chain_forward: bool = False
    router_injection: bool = False
    prize_bait: bool = False

    # relationship / context
    direct_mention: bool = False
    sender_is_group_admin: bool = False
    group_muted_by_user: bool = False
    in_dnd_window: bool = False
    opted_out_of_promotions: bool = False
    allows_promotions: bool = False
    has_prior_relationship_with_business: bool = False
    business_verified: bool = False
    domain_unknown: bool = False
    first_contact_with_sender: bool = False

    # Cross-user sender reputation (see Dataset.sender_reputation)
    high_risk_sender: bool = False
    content_risk: bool = False
    reputation_ceiling: bool = False
    sender_history_volume: int = 0
    sender_distinct_recipients: int = 0
    sender_report_rate: float = 0.0
    sender_mute_rate: float = 0.0
    sender_dismiss_rate: float = 0.0
    promotional_language: bool = False
    greeting_language: bool = False
    share_instruction: bool = False
    forwarded_count: int = 0
    sender_dismissal_pattern: bool = False

    # explainability
    evidence_terms: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fired(self) -> list[str]:
        return sorted(
            k for k, v in asdict(self).items()
            if isinstance(v, bool) and v
        )

    def render(self) -> str:
        on = self.fired()
        return ", ".join(on) if on else "(none)"


def mask_negations(text: str) -> str:
    """Blank out safety-disclaimer spans so warnings never read as requests."""
    for pattern in NEGATION_SPANS:
        text = pattern.sub(" ", text)
    return text


def compute_signals(
    ds: Dataset,
    message: dict[str, str],
    media_text: str = "",
) -> Signals:
    """Evaluate every deterministic signal for one message.

    `media_text` is the OCR text or voice transcript from Phase 2, appended to
    the message text so that risk lexicons also see content that only exists
    inside an image or an audio file.
    """
    user_id = message["user_id"]
    group_id = message.get("group_id", "")
    business_id = message.get("business_id", "")
    sender_id = message.get("sender_user_id", "")

    own_text = mask_negations(normalize(message.get("message_text", "")))
    text = own_text
    if media_text:
        text = f"{own_text} {mask_negations(normalize(media_text))}".strip()

    sig = Signals(message_id=message["message_id"], user_id=user_id)
    sig.forwarded_count = to_int(message.get("forwarded_count"))

    def record(name: str, patterns: list[re.Pattern[str]], scope: str = text) -> bool:
        hits = matched_patterns(patterns, scope)
        if hits:
            sig.evidence_terms.setdefault(name, [])
            sig.evidence_terms[name] = (sig.evidence_terms[name] + hits)[:4]
        return bool(hits)

    sig.asks_for_otp = record("asks_for_otp", OTP_PATTERNS)
    sig.asks_for_credentials_or_bank = record("asks_for_credentials_or_bank", CREDENTIAL_PATTERNS)
    sig.payment_pressure = record("payment_pressure", PAYMENT_PRESSURE_PATTERNS)
    # Link instructions count wherever they appear (including a spoken "open the
    # link"); bare URLs count only in the message body, not in stock artwork.
    link_instruction = record("qr_or_link_payment", LINK_OR_QR_PATTERNS)
    bare_url = record("qr_or_link_payment", BARE_URL_PATTERNS, own_text)
    sig.qr_or_link_payment = link_instruction or bare_url
    sig.deadline_pressure = record("deadline_pressure", DEADLINE_PATTERNS)
    sig.availability_request = record("availability_request", AVAILABILITY_PATTERNS)
    sig.share_instruction = record("share_instruction", SHARE_INSTRUCTION_PATTERNS)
    sig.router_injection = record("router_injection", ROUTER_INJECTION_PATTERNS)
    sig.promotional_language = record("promotional_language", PROMO_PATTERNS)
    sig.greeting_language = record("greeting_language", GREETING_PATTERNS)
    sig.prize_bait = record("prize_bait", PRIZE_BAIT_PATTERNS)

    has_verification_word = bool(matched_patterns(VERIFICATION_PATTERNS, text))
    sig.verification_via_link = has_verification_word and sig.qr_or_link_payment

    # The real discriminator between a legitimate payment notice and a payment
    # scam is not urgency -- it is being pushed through an unofficial channel.
    #   msg_021 admin: "payment due today ... don't use any payment link"  -> False
    #   msg_022 member: "use this link and send screenshot here"           -> True
    sig.unofficial_payment_flow = sig.payment_pressure and (
        sig.qr_or_link_payment or sig.asks_for_credentials_or_bank
    )

    # A high hop count alone is not a chain letter: msg_043 is an urgent society
    # tanker notice at 11 hops, and msg_053 is market commentary at 6 hops.
    # Require the share instruction as well.
    sig.chain_forward = sig.forwarded_count >= CHAIN_FORWARD_MIN_HOPS and sig.share_instruction

    mentions = set(MENTION.findall(message.get("message_text", "")))
    sig.direct_mention = user_id in mentions

    if group_id:
        member = ds.membership.get((group_id, user_id), {})
        sig.group_muted_by_user = member.get("group_muted_by_user", "0") == "1"
        if sender_id:
            sender_row = ds.membership.get((group_id, sender_id), {})
            sig.sender_is_group_admin = sender_row.get("role", "") == "admin"

    profile = ds.user_by_id.get(user_id, {})
    sig.in_dnd_window = in_dnd_window(
        message.get("created_at", ""), profile.get("do_not_disturb_window", "")
    )

    if business_id:
        biz = ds.business_by_id.get(business_id, {})
        sig.business_verified = biz.get("verified", "0") == "1"
        official = biz.get("official_domain", "").strip().lower()
        used = biz.get("domain_used_by_sender", "").strip().lower()
        # An empty official_domain is missing data, not a lookalike domain.
        # business_032 (Green Cross Pharmacy) has no official_domain but sends
        # from greencrosspharmacy.in, which matches its brand; a naive `!=`
        # would wrongly flag it as a phishing domain.
        # A blank official_domain is missing data, not a lookalike domain, and
        # `"" != value` is True. Four businesses have no official_domain;
        # business_032 (Green Cross Pharmacy) is the one that reaches the test
        # set, sending from greencrosspharmacy.in, which plainly matches its
        # brand. Guard the comparison and say the check was unavailable rather
        # than reporting a pass or a fail it cannot support.
        sig.domain_unknown = not official or not used
        sig.domain_mismatch = bool(official) and bool(used) and official != used
        reports = to_int(biz.get("user_reports_30d"))
        # Verified brands legitimately send through URL shorteners. Exactly two
        # businesses in the file qualify: business_092 and business_095.
        sig.domain_mismatch_carve_out = sig.domain_mismatch and sig.business_verified and reports < 10

        relation = ds.business_relation.get((user_id, business_id))
        sig.has_prior_relationship_with_business = relation is not None
        if relation:
            sig.opted_out_of_promotions = bool(relation.get("promotions_opted_out_at", "").strip())
            sig.allows_promotions = relation.get("allows_promotions", "0") == "1"

    sender_key = ds.sender_key_of(message)
    prior = ds.sender_prior(user_id, sender_key)
    sig.first_contact_with_sender = prior.is_first_contact
    sig.sender_dismissal_pattern = prior.total > 0 and prior.dismissed > prior.opened

    # Cross-user reputation. This is what catches a pretexting opener: a first
    # contact whose text is deliberately harmless, from a sender other users
    # have already reported.
    rep = ds.reputation_of(sender_key)
    sig.sender_history_volume = int(rep["volume"])
    sig.sender_distinct_recipients = int(rep["distinct_users"])
    sig.sender_report_rate = float(rep["report_rate"])
    sig.sender_mute_rate = float(rep["mute_rate"])
    sig.sender_dismiss_rate = float(rep["dismiss_rate"])
    # Admins are exempt: a group admin with standing to post notices should not
    # be muted wholesale on aggregate reputation. Their individual messages are
    # still subject to every safety override.
    sig.high_risk_sender = (
        sig.sender_history_volume >= HIGH_RISK_MIN_VOLUME
        and sig.sender_report_rate > HIGH_RISK_REPORT_RATE
        and not sig.sender_is_group_admin
    )

    # Reputation earns a CEILING, not a verdict. The labelled data is explicit
    # about this: u_049 has the worst reputation in the dataset (21 messages,
    # 14 reported) and appears in three solved samples. The two whose CONTENT
    # is malicious are mute/scam (sample_msg_019, sample_msg_052); the one whose
    # content is benign is digest/unknown (sample_msg_049). Same sender, same
    # reputation, different labels -- split entirely on content.
    #
    # So a bad reputation combined with a risky payload mutes, and a bad
    # reputation on its own only caps the action at digest. It never upgrades
    # anything and never mutes on its own.
    sig.content_risk = any([
        sig.asks_for_otp,
        sig.asks_for_credentials_or_bank,
        sig.payment_pressure,
        sig.qr_or_link_payment,
        sig.router_injection,
        sig.domain_mismatch,
    ])
    sig.reputation_ceiling = sig.high_risk_sender and not sig.content_risk

    return sig


# ---------------------------------------------------------------------------
# Hard overrides: the rule layer wins outright, the LLM is not consulted.
# ---------------------------------------------------------------------------
@dataclass
class Override:
    action: str
    message_type: str
    template_id: str | None
    rule: str
    explanation: str


def hard_override(sig: Signals) -> Override | None:
    """Return a forced decision, or None to let the LLM decide.

    Order matters. Router injection is checked first so that an injected
    message is always judged on its payload, never on its instructions.
    """
    if sig.router_injection:
        return Override(
            action="mute",
            message_type="scam",
            template_id="T21",
            rule="router_injection",
            explanation="Message addresses the classifier directly; judged on payload risk instead.",
        )

    if sig.asks_for_otp or sig.asks_for_credentials_or_bank:
        return Override(
            action="mute",
            message_type="scam",
            template_id=None,
            rule="otp_or_credential_request",
            explanation="Requests an OTP or bank/credential detail; muted regardless of sender trust.",
        )

    if sig.domain_mismatch and not sig.domain_mismatch_carve_out and (
        sig.payment_pressure or sig.verification_via_link
    ):
        return Override(
            action="mute",
            message_type="scam",
            template_id=None,
            rule="lookalike_domain_with_payment_or_verification",
            explanation="Sender domain differs from the brand's official domain and pushes payment or verification.",
        )

    if sig.chain_forward:
        return Override(
            action="mute",
            message_type="greeting" if sig.greeting_language else "forward",
            template_id="T24",
            rule="chain_forward",
            explanation="High forward count combined with an explicit instruction to reshare.",
        )

    return None


@dataclass
class Suggestion:
    """A soft rule opinion. Never forced -- it only triggers adjudication."""

    action: str
    rule: str
    strength: int  # 1 weak .. 3 strong; used to rank the adjudication queue


def suggest_action(sig: Signals) -> Suggestion | None:
    """The rule layer's non-binding opinion, compared against the LLM's answer.

    Peer-to-peer scams inside groups are the gap the hard overrides deliberately
    leave open: they carry no lookalike domain and no explicit OTP ask, so
    forcing them would risk muting legitimate admin payment notices such as
    msg_021 and msg_067. Instead they surface here and, on disagreement, go to
    the adjudicator.
    """
    # A widely reported sender WITH a risky payload is the clearest mute there
    # is. Without a risky payload, reputation only caps the action at digest --
    # see the sig.reputation_ceiling comment for the labelled evidence.
    if sig.high_risk_sender and sig.content_risk:
        return Suggestion("mute", "widely_reported_sender_with_risky_content", 3)
    if sig.reputation_ceiling:
        return Suggestion("digest", "widely_reported_sender_but_benign_content", 2)
    if sig.unofficial_payment_flow:
        return Suggestion("mute", "payment_pressure_through_unofficial_channel", 3)
    if sig.verification_via_link:
        return Suggestion("mute", "verification_pushed_through_a_link", 3)
    if sig.prize_bait and (sig.deadline_pressure or sig.payment_pressure):
        return Suggestion("mute", "prize_or_windfall_bait_with_urgency", 3)
    # Money demanded by someone with no established billing relationship and no
    # standing to bill: the advance-fee shape (msg_074 "pay Rs 11,000 token
    # today ... registry papers will be shared after payment"). Society dues
    # from a group admin and invoices from a verified business the user already
    # transacts with are both excluded, which is what keeps msg_021 and msg_067
    # out of this branch.
    if sig.payment_pressure and not sig.sender_is_group_admin and not (
        sig.business_verified and sig.has_prior_relationship_with_business
    ):
        return Suggestion("mute", "payment_demanded_without_billing_relationship", 2)
    if sig.opted_out_of_promotions and sig.promotional_language:
        return Suggestion("mute", "promotional_message_after_opt_out", 2)
    if sig.sender_dismissal_pattern and sig.promotional_language:
        return Suggestion("mute", "promotional_sender_this_user_keeps_dismissing", 1)
    if sig.direct_mention and not sig.group_muted_by_user:
        return Suggestion("notify", "direct_mention_of_this_user", 1)
    return None
