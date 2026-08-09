"""Phase 1 -- the per-user context bundle (no LLM involved).

Free-tier quota is the binding constraint on this build, so the unit of work is
the USER, not the message. Everything expensive and shared -- the profile, the
DND window, the notification-load stats, the full interaction history, the
business relationships -- is rendered once per user instead of once per message.
Across 110 messages and 32 users that is a 3.4x saving on the costly half of
every prompt, and it is also what makes near-duplicate messages sent to
different users directly comparable inside a single context.

Only fields that could plausibly change a decision are included. Noise costs
accuracy as well as tokens.

All message text, OCR text and transcripts are wrapped in <untrusted_content>
delimiters. The system prompt states that anything inside those tags is data to
be classified and never an instruction to obey.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import (
    HISTORY_RECENT_KEEP,
    HISTORY_RENDER_CAP,
    HISTORY_SIMILAR_KEEP,
    HISTORY_TEXT_TRUNCATE,
)
from .dataset import Dataset, to_int
from .rules import Signals, compute_signals
from .textnorm import normalize, rank_by_similarity

UNTRUSTED_OPEN = "<untrusted_content>"
UNTRUSTED_CLOSE = "</untrusted_content>"


def _wrap(text: str) -> str:
    """Wrap third-party content so the model treats it strictly as data."""
    cleaned = (text or "").replace(UNTRUSTED_OPEN, "").replace(UNTRUSTED_CLOSE, "")
    cleaned = cleaned.replace("\\n", " ").replace("\n", " ").strip()
    return f"{UNTRUSTED_OPEN}{cleaned}{UNTRUSTED_CLOSE}"


def _truncate(text: str, limit: int = HISTORY_TEXT_TRUNCATE) -> str:
    flat = (text or "").replace("\\n", " ").replace("\n", " ").strip()
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


@dataclass
class MessageContext:
    """One incoming message plus everything computed for it."""

    message: dict[str, str]
    signals: Signals
    media: dict[str, Any] | None = None
    evidence_candidates: list[tuple[str, float]] = field(default_factory=list)

    @property
    def message_id(self) -> str:
        return self.message["message_id"]


@dataclass
class UserBundle:
    user_id: str
    contexts: list[MessageContext]
    text: str

    @property
    def message_ids(self) -> list[str]:
        return [c.message_id for c in self.contexts]


def _select_history(
    ds: Dataset, user_id: str, query: str
) -> tuple[list[dict[str, str]], bool]:
    """Most-recent-first history, capped, keeping recent + most-similar rows."""
    rows = ds.history_by_user.get(user_id, [])
    if len(rows) <= HISTORY_RENDER_CAP:
        return rows, False

    recent = rows[:HISTORY_RECENT_KEEP]
    remainder = rows[HISTORY_RECENT_KEEP:]
    ranked = rank_by_similarity(query, [r.get("message_text", "") for r in remainder])
    picked_idx = sorted(i for i, _ in ranked[:HISTORY_SIMILAR_KEEP])
    selected = recent + [remainder[i] for i in picked_idx]
    # Restore recency order so the model reads a consistent timeline.
    selected.sort(key=lambda r: (r.get("created_at", ""), r.get("message_id", "")), reverse=True)
    return selected, True


def _render_history_row(ds: Dataset, row: dict[str, str]) -> str:
    ev = ds.event_for(row["message_id"])
    if row.get("business_id"):
        origin = f"business/{row['business_id']}"
    elif row.get("group_id"):
        origin = f"group/{row['group_id']}/{row.get('sender_user_id') or '?'}"
    else:
        origin = f"personal/{row.get('sender_user_id') or '?'}"
    date = (row.get("created_at", "") or "")[:10]
    media = f" media={row['media_type']}:{row['media_id']}" if row.get("media_type") else ""
    return (
        f"  {row['message_id']} | {date} | {origin} | fw={row.get('forwarded_count', '0')}{media} | "
        f"opened={ev['opened']} replied={ev['replied']} dismissed={ev['dismissed']} reported={ev['reported']} | "
        f"{_wrap(_truncate(row.get('message_text', '')))}"
    )


def _render_user_block(ds: Dataset, user_id: str, contexts: list[MessageContext]) -> str:
    profile = ds.user_profile(user_id)
    lines: list[str] = []
    lines.append(f"USER {user_id}")
    lines.append(
        f"  quiet_hours(DND): {profile['do_not_disturb_window'] or 'none'}\n"
        f"  last_30d: opened={profile['messages_opened_30d']} replied={profile['messages_replied_30d']} "
        f"dismissed={profile['notifications_dismissed_30d']} reported={profile['messages_reported_30d']}\n"
        f"  dismissal_rate={profile['dismissal_rate']} report_rate={profile['report_rate']}\n"
        f"  notification_load_14d: mean_sent_per_day={profile['daily_notifications_mean']} "
        f"mean_dismissed_per_day={profile['daily_dismissed_mean']}"
    )

    # Business relationships
    relations = [r for r in ds.user_business if r["user_id"] == user_id]
    if relations:
        lines.append("\n  BUSINESS RELATIONSHIPS (from user_business_history.csv):")
        for r in sorted(relations, key=lambda x: x["business_id"]):
            biz = ds.business_by_id.get(r["business_id"], {})
            opted_out = r.get("promotions_opted_out_at", "").strip()
            lines.append(
                f"    {r['business_id']} ({biz.get('brand_name', '?')}) | {r['why_user_knows_account']} | "
                f"last_activity={r['last_activity_at']} | allows_promotions={r['allows_promotions']}"
                + (f" | OPTED_OUT_AT={opted_out}" if opted_out else "")
                + f" | activity_180d={r['activity_count_180d']} opened_30d={r['messages_opened_30d']} "
                f"dismissed_30d={r['messages_dismissed_30d']} replied_30d={r['messages_replied_30d']}"
            )

    # Sender priors, limited to senders present in this user's incoming batch.
    sender_keys = sorted({ds.sender_key_of(c.message) for c in contexts})
    if sender_keys:
        lines.append("\n  SENDER PRIORS (this user's history with the senders in today's batch):")
        for key in sender_keys:
            lines.append(f"    {ds.sender_prior(user_id, key).render()}")

    # Interaction history
    query = " ".join(c.message.get("message_text", "") for c in contexts)
    rows, truncated = _select_history(ds, user_id, query)
    total = len(ds.history_by_user.get(user_id, []))
    header = f"\n  INTERACTION HISTORY ({len(rows)} of {total} rows, most recent first"
    header += ", truncated to recent + most-similar)" if truncated else ")"
    lines.append(header)
    lines.append("  legend: dismissed==muted_after_message in this dataset; opened==1-dismissed")
    if rows:
        lines.extend(_render_history_row(ds, r) for r in rows)
    else:
        lines.append("  (no history for this user)")

    return "\n".join(lines)


def _render_message_block(ds: Dataset, ctx: MessageContext) -> str:
    m = ctx.message
    lines: list[str] = []
    lines.append(f"MESSAGE {m['message_id']}")
    lines.append(
        f"  conversation_type={m['conversation_type']} created_at={m['created_at']} "
        f"forwarded_count={m.get('forwarded_count', '0')} in_dnd_window={ctx.signals.in_dnd_window}"
    )

    if m.get("group_id"):
        g = ds.group_by_id.get(m["group_id"], {})
        member = ds.membership.get((m["group_id"], m["user_id"]), {})
        sender_role = ds.membership.get((m["group_id"], m.get("sender_user_id", "")), {}).get("role", "not_a_member")
        lines.append(
            f"  group={m['group_id']} name={g.get('group_name', '?')!r} type={g.get('group_type', '?')} "
            f"members={g.get('member_count', '?')} messages_30d={g.get('messages_30d', '?')}"
        )
        lines.append(
            f"  sender={m.get('sender_user_id', '?')} sender_role_in_group={sender_role}"
        )
        lines.append(
            f"  receiving_user_in_group: role={member.get('role', '?')} "
            f"muted={member.get('group_muted_by_user', '?')} "
            f"read_30d={member.get('messages_read_30d', '?')} replies_30d={member.get('replies_sent_30d', '?')} "
            f"dismissed_30d={member.get('notifications_dismissed_30d', '?')}"
        )
    elif m.get("sender_user_id"):
        lines.append(f"  sender={m['sender_user_id']} (direct personal thread)")

    if m.get("business_id"):
        b = ds.business_by_id.get(m["business_id"], {})
        official = b.get("official_domain", "") or "(missing)"
        lines.append(
            f"  business={m['business_id']} brand={b.get('brand_name', '?')!r} category={b.get('category', '?')} "
            f"verified={b.get('verified', '?')}"
        )
        if ctx.signals.domain_unknown:
            # Cannot be checked, which is different from passing the check.
            # Fall back to the two fields that are populated.
            lines.append(
                f"  official_domain=(NOT RECORDED) domain_used_by_sender="
                f"{b.get('domain_used_by_sender', '') or '(missing)'} "
                f"domain_match=CANNOT BE CHECKED -- this brand has no official_domain on file, "
                f"so a domain difference cannot be inferred. Judge the sender on "
                f"user_reports_30d={b.get('user_reports_30d', '?')} and "
                f"sender_domain_age_days={b.get('domain_used_by_sender_age_days', '?')} instead."
            )
        else:
            lines.append(
                f"  official_domain={official} domain_used_by_sender={b.get('domain_used_by_sender', '') or '(missing)'} "
                f"domain_match={'NO' if ctx.signals.domain_mismatch else 'yes'}"
                + (" [KNOWN-GOOD SHORTENER: verified brand, low reports]" if ctx.signals.domain_mismatch_carve_out else "")
            )
        lines.append(
            f"  account_age_days={b.get('account_age_days', '?')} "
            f"sender_domain_age_days={b.get('domain_used_by_sender_age_days', '?')} "
            f"user_reports_30d={b.get('user_reports_30d', '?')}"
        )
        relation = ds.business_relation.get((m["user_id"], m["business_id"]))
        lines.append(
            f"  user_relationship_with_business: "
            + (f"{relation['why_user_knows_account']} (last_activity={relation['last_activity_at']})"
               if relation else "NONE on record")
        )

    if m.get("media_type"):
        lines.append(f"  media: type={m['media_type']} id={m.get('media_id', '')}")
        if ctx.media:
            sender_brand = ""
            if m.get("business_id"):
                sender_brand = ds.business_by_id.get(m["business_id"], {}).get("brand_name", "")
            lines.append(_render_media(m["media_type"], ctx.media, sender_brand))
        else:
            lines.append("    (media not yet processed)")

    # Cross-user reputation for this sender, across all 40 users in the history.
    sig = ctx.signals
    if sig.sender_history_volume:
        flag = "  <-- WIDELY REPORTED SENDER" if sig.high_risk_sender else ""
        lines.append(
            f"  sender_reputation_across_all_users: {sig.sender_history_volume} past message(s) "
            f"to {sig.sender_distinct_recipients} recipient(s) | reported_rate={sig.sender_report_rate} "
            f"muted_rate={sig.sender_mute_rate} dismissed_rate={sig.sender_dismiss_rate}{flag}"
        )
    else:
        lines.append("  sender_reputation_across_all_users: no prior history anywhere in the dataset")

    text = m.get("message_text", "").strip()
    lines.append(f"  text: {_wrap(text) if text else '(empty - content is in the attached media)'}")
    if ctx.evidence_candidates:
        ranked = " ".join(f"{mid}({score:.2f})" for mid, score in ctx.evidence_candidates)
        lines.append(f"  closest_history_by_wording: {ranked}")
    lines.append(f"  fired_signals: {ctx.signals.render()}")
    if ctx.signals.evidence_terms:
        terms = "; ".join(f"{k}={v}" for k, v in sorted(ctx.signals.evidence_terms.items()))
        lines.append(f"  matched_terms: {terms}")
    return "\n".join(lines)


def _render_media(media_type: str, media: dict[str, Any], sender_brand: str = "") -> str:
    if media_type == "voice":
        return "\n".join([
            f"    transcript: {_wrap(media.get('transcript', ''))}",
            f"    english_gloss: {_wrap(media.get('english_gloss', ''))}",
            f"    language={media.get('language', '?')} summary={media.get('one_line_summary', '')!r}",
            f"    audio_flags: payment_request={media.get('contains_payment_request')} "
            f"otp_or_credential_request={media.get('contains_otp_or_credential_request')} "
            f"urgency={media.get('contains_urgency_language')}",
        ])

    out = [
        f"    ocr_text: {_wrap(media.get('ocr_text', '')) if media.get('ocr_text') else '(no text in image)'}",
        f"    visual_type={media.get('visual_type', '?')} brand_in_image={media.get('brand_claimed', '') or 'none'}",
        f"    image_flags: qr={media.get('contains_qr')} payment_request={media.get('contains_payment_request')} "
        f"urgency={media.get('contains_urgency_language')}",
        f"    summary={media.get('one_line_summary', '')!r}",
    ]
    # Attached images in this dataset are generic stock artwork only loosely
    # themed to the message: a Target promo carries an Amazon banner, a Shopee
    # pickup carries a JioMart bag, a fire-alarm notice carries a missing-person
    # poster. A brand difference between image and sender is therefore normal
    # and is NOT evidence of fraud. Say so explicitly rather than letting the
    # model infer impersonation from it.
    claimed = (media.get("brand_claimed") or "").strip().lower()
    if claimed and sender_brand and claimed not in sender_brand.lower() and sender_brand.lower() not in claimed:
        out.append(
            f"    note: image artwork is branded {media.get('brand_claimed')!r} while the sender is "
            f"{sender_brand!r}. Stock imagery is used throughout this dataset -- treat this as "
            "decorative, NOT as impersonation evidence. Judge risk from the text and OCR content."
        )
    return "\n".join(out)


def build_user_bundle(
    ds: Dataset,
    user_id: str,
    messages: list[dict[str, str]],
    media_cache: dict[str, dict[str, Any]] | None = None,
) -> UserBundle:
    """Assemble the full rendered context for one user's whole batch."""
    media_cache = media_cache or {}
    contexts: list[MessageContext] = []
    for m in messages:
        media = media_cache.get(m.get("media_id", "")) if m.get("media_id") else None
        media_text = ""
        if media:
            media_text = " ".join(
                str(media.get(k, "") or "")
                for k in ("ocr_text", "transcript", "english_gloss", "one_line_summary")
            )
        # Rank this user's history by wording similarity to the incoming
        # message. In the solved samples the labelled evidence id is almost
        # always the closest prior message by wording, so surfacing the top
        # candidates turns evidence selection into a check rather than a search.
        history = ds.history_by_user.get(user_id, [])
        query = " ".join([m.get("message_text", ""), media_text]).strip()
        candidates: list[tuple[str, float]] = []
        if history and query:
            ranked = rank_by_similarity(query, [h.get("message_text", "") for h in history])
            candidates = [
                (history[idx]["message_id"], score) for idx, score in ranked[:3] if score > 0.02
            ]
        contexts.append(
            MessageContext(
                message=m,
                signals=compute_signals(ds, m, media_text),
                media=media,
                evidence_candidates=candidates,
            )
        )

    parts = [
        _render_user_block(ds, user_id, contexts),
        "",
        f"INCOMING MESSAGES TO ROUTE FOR {user_id} ({len(contexts)}):",
        "",
    ]
    parts.extend(_render_message_block(ds, c) + "\n" for c in contexts)
    return UserBundle(user_id=user_id, contexts=contexts, text="\n".join(parts).rstrip() + "\n")


def build_all_bundles(
    ds: Dataset,
    media_cache: dict[str, dict[str, Any]] | None = None,
    only_users: list[str] | None = None,
) -> list[UserBundle]:
    bundles = []
    for user_id, msgs in sorted(ds.messages_by_user.items()):
        if only_users and user_id not in only_users:
            continue
        bundles.append(build_user_bundle(ds, user_id, msgs, media_cache))
    return bundles
