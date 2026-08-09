#!/usr/bin/env python3
"""Join dataset/*.csv + runs/decisions.json + cache/media_cache.json into one
compact JSON the static WhatsApp-replica frontend (in hf/) can render with zero
server-side code.

    python webapp/build_data.py    # writes hf/data.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.dataset import Dataset, parse_ts  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent.parent / "hf" / "data.json"

# ----------------------------------------------------------------- name pool
FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Reyansh", "Krishna", "Ishaan",
    "Rohan", "Kabir", "Aryan", "Dhruv", "Sai", "Karan", "Rahul", "Nikhil",
    "Ananya", "Diya", "Saanvi", "Aadhya", "Myra", "Ira", "Anika", "Kiara",
    "Priya", "Neha", "Pooja", "Riya", "Sneha", "Meera", "Isha", "Tara",
    "Arnav", "Yash", "Dev", "Vikram", "Aman", "Rajat", "Sameer", "Varun",
    "Kavya", "Naina", "Simran", "Alia", "Zara", "Nandini", "Aisha", "Lavanya",
    "Manav", "Siddharth", "Harsh", "Farhan", "Imran", "Ayaan", "Kunal", "Raghav",
]
LAST_NAMES = [
    "Sharma", "Mehra", "Verma", "Gupta", "Kapoor", "Malhotra", "Nair", "Iyer",
    "Rao", "Reddy", "Menon", "Bose", "Sen", "Chatterjee", "Joshi", "Deshpande",
    "Patil", "Shah", "Bhatia", "Chawla", "Khanna", "Saxena", "Agarwal", "Bansal",
    "Pillai", "Krishnan", "Subramaniam", "Ghosh", "Mukherjee", "Rana",
]

AVATAR_PALETTE = [
    "#F694C1", "#8ED1B0", "#F6B26B", "#8AB4F8", "#D7A9E3",
    "#F0C36D", "#7FC8C4", "#E8927C", "#A6C1EE", "#C9A66B",
    "#F4A6A6", "#93C9A0", "#B39CD0", "#F7C59F", "#87BBA2",
]


def name_for(user_id: str, index: int) -> str:
    first = FIRST_NAMES[index % len(FIRST_NAMES)]
    last = LAST_NAMES[(index * 7 + 3) % len(LAST_NAMES)]
    return f"{first} {last}"


def initials_of(name: str) -> str:
    parts = [p for p in name.split() if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def color_for(key: str) -> str:
    h = sum(ord(c) for c in key)
    return AVATAR_PALETTE[h % len(AVATAR_PALETTE)]


def time_label(ts) -> str:
    if ts is None:
        return ""
    return ts.strftime("%H:%M")


def date_label(ts) -> str:
    if ts is None:
        return ""
    return ts.strftime("%b %d, %Y")


def main() -> None:
    ds = Dataset()

    decisions_path = REPO_ROOT / "runs" / "decisions.json"
    decisions_raw = json.loads(decisions_path.read_text(encoding="utf-8"))
    decisions_by_id = {d["message_id"]: d for d in decisions_raw}

    media_cache_path = REPO_ROOT / "cache" / "media_cache.json"
    if media_cache_path.exists():
        media_cache = json.loads(media_cache_path.read_text(encoding="utf-8"))
    else:
        media_cache = {}
        print(f"warning: {media_cache_path} not found (cache/ was removed after the submission run) — "
              "image/voice OCR and transcript fields will be blank in a fresh regeneration. "
              "hf/data.json as committed already has this data baked in from before cache/ was dropped.")

    image_path_by_id = {r["image_id"]: r["file_path"] for r in ds.images}
    voice_path_by_id = {r["voice_note_id"]: r["file_path"] for r in ds.voice_notes}

    # ---- deterministic display names for every u_XXX id seen anywhere ----
    all_user_ids = sorted({r["user_id"] for r in ds.users} | {r["user_id"] for r in ds.messages} | {r["user_id"] for r in ds.history})
    all_sender_ids: set[str] = set()
    for r in ds.messages + ds.history:
        sid = r.get("sender_user_id")
        if sid:
            all_sender_ids.add(sid)
    all_person_ids = sorted(set(all_user_ids) | all_sender_ids)
    person_name = {uid: name_for(uid, i) for i, uid in enumerate(all_person_ids)}

    def media_block(row: dict) -> dict | None:
        media_type = (row.get("media_type") or "").strip()
        media_id = (row.get("media_id") or "").strip()
        if not media_type or not media_id:
            return None
        cache_entry = media_cache.get(media_id, {})
        block = {"type": media_type, "id": media_id}
        if media_type == "image":
            block["path"] = image_path_by_id.get(media_id, "")
            block["ocr_text"] = cache_entry.get("ocr_text", "")
            block["summary"] = cache_entry.get("one_line_summary", "")
            block["visual_type"] = cache_entry.get("visual_type", "")
            block["contains_qr"] = cache_entry.get("contains_qr", False)
            block["contains_payment_request"] = cache_entry.get("contains_payment_request", False)
            block["contains_urgency_language"] = cache_entry.get("contains_urgency_language", False)
            block["brand_claimed"] = cache_entry.get("brand_claimed", "")
        elif media_type == "voice":
            block["path"] = voice_path_by_id.get(media_id, "")
            block["transcript"] = cache_entry.get("transcript", "")
            block["gloss"] = cache_entry.get("english_gloss", "")
            block["summary"] = cache_entry.get("one_line_summary", "")
            block["language"] = cache_entry.get("language", "")
            block["contains_otp_or_credential_request"] = cache_entry.get("contains_otp_or_credential_request", False)
            block["contains_payment_request"] = cache_entry.get("contains_payment_request", False)
            block["contains_urgency_language"] = cache_entry.get("contains_urgency_language", False)
        return block

    def contact_for(row: dict) -> tuple[str, str, dict]:
        """Returns (conv_key, kind, contact_meta) for a message row."""
        ctype = row.get("conversation_type", "")
        if ctype == "group":
            gid = row["group_id"]
            g = ds.group_by_id.get(gid, {})
            meta = {
                "id": gid, "kind": "group",
                "name": g.get("group_name", gid),
                "subtitle": f'{g.get("member_count", "?")} members · {g.get("group_type", "").replace("_", " ")}',
                "color": color_for(gid), "initials": initials_of(g.get("group_name", gid)),
                "verified": False,
            }
            return gid, "group", meta
        if ctype == "business":
            bid = row["business_id"]
            b = ds.business_by_id.get(bid, {})
            meta = {
                "id": bid, "kind": "business",
                "name": b.get("display_name", bid),
                "subtitle": (b.get("category", "") or "").replace("_", " ").title() or "Business",
                "color": color_for(bid), "initials": initials_of(b.get("display_name", bid)),
                "verified": b.get("verified") == "1",
            }
            return bid, "business", meta
        sid = row.get("sender_user_id", "") or "unknown"
        nm = person_name.get(sid, sid)
        meta = {
            "id": sid, "kind": "personal",
            "name": nm, "subtitle": "",
            "color": color_for(sid), "initials": initials_of(nm),
            "verified": False,
        }
        return sid, "personal", meta

    # ---------------------------------------------------------- per-user data
    users_out: dict[str, dict] = {}
    for row in ds.users:
        uid = row["user_id"]
        profile = ds.user_profile(uid)
        new_rows = ds.messages_by_user.get(uid, [])
        hist_rows = ds.history_by_user.get(uid, [])
        if not new_rows:
            continue  # only device-owners with routed traffic are worth switching to

        convs: dict[str, dict] = {}

        def ensure_conv(row):
            key, kind, meta = contact_for(row)
            conv_key = f"{kind}:{key}"
            if conv_key not in convs:
                convs[conv_key] = {**meta, "conv_key": conv_key, "messages": []}
            return convs[conv_key]

        for row in sorted(hist_rows, key=lambda r: r.get("created_at", "")):
            conv = ensure_conv(row)
            ts = parse_ts(row.get("created_at", ""))
            ev = ds.event_for(row["message_id"])
            conv["messages"].append({
                "message_id": row["message_id"], "is_new": False,
                "ts": row.get("created_at", ""), "time": time_label(ts), "date": date_label(ts),
                "text": row.get("message_text", ""), "sender_user_id": row.get("sender_user_id", ""),
                "sender_name": person_name.get(row.get("sender_user_id", ""), ""),
                "forwarded_count": int(row.get("forwarded_count") or 0),
                "media": media_block(row), "event": ev, "decision": None,
            })

        for row in new_rows:
            conv = ensure_conv(row)
            ts = parse_ts(row.get("created_at", ""))
            d = decisions_by_id.get(row["message_id"])
            decision = None
            if d:
                decision = {
                    "action": d["action"], "message_type": d["message_type"],
                    "reason": d["reason"], "confidence": d["confidence"],
                    "evidence_message_ids": d.get("evidence_message_ids", []),
                    "override_rule": d.get("override_rule", ""),
                    "source": d.get("source", "llm"),
                    "template_id": d.get("template_id", ""),
                    "adjudicated": d.get("adjudicated", False),
                    "adjudicator_note": d.get("adjudicator_note", ""),
                    "rationale_internal": d.get("rationale_internal", ""),
                    "signals_relied_on": d.get("signals_relied_on", []),
                    "signals": d.get("signals", {}),
                }
            conv["messages"].append({
                "message_id": row["message_id"], "is_new": True,
                "ts": row.get("created_at", ""), "time": time_label(ts), "date": date_label(ts),
                "text": row.get("message_text", ""), "sender_user_id": row.get("sender_user_id", ""),
                "sender_name": person_name.get(row.get("sender_user_id", ""), ""),
                "forwarded_count": int(row.get("forwarded_count") or 0),
                "media": media_block(row), "event": None, "decision": decision,
            })

        for conv in convs.values():
            conv["messages"].sort(key=lambda m: (m["ts"], m["message_id"]))

        conv_list = sorted(convs.values(), key=lambda c: c["messages"][-1]["ts"] if c["messages"] else "", reverse=True)

        # quick per-user stats used for hero-candidate scoring & profile chip
        actions = [m["decision"]["action"] for c in conv_list for m in c["messages"] if m.get("decision")]
        overrides = sum(1 for c in conv_list for m in c["messages"] if m.get("decision") and m["decision"]["override_rule"])
        has_image = any(m.get("media") and m["media"]["type"] == "image" for c in conv_list for m in c["messages"])
        has_voice = any(m.get("media") and m["media"]["type"] == "voice" for c in conv_list for m in c["messages"])
        has_scam = any(m.get("decision") and m["decision"]["message_type"] in ("scam", "spam") for c in conv_list for m in c["messages"])

        users_out[uid] = {
            "user_id": uid, "name": person_name.get(uid, uid),
            "initials": initials_of(person_name.get(uid, uid)), "color": color_for(uid),
            "profile": profile,
            "conversations": conv_list,
            "stats": {
                "distinct_actions": len(set(actions)), "n_new": len(new_rows),
                "n_overrides": overrides, "has_image": has_image, "has_voice": has_voice,
                "has_scam": has_scam, "n_convs": len(conv_list),
            },
        }

    # ------------------------------------------------------- evidence lookup
    evidence_lookup: dict[str, dict] = {}
    for row in ds.history:
        ts = parse_ts(row.get("created_at", ""))
        ev = ds.event_for(row["message_id"])
        evidence_lookup[row["message_id"]] = {
            "message_id": row["message_id"], "text": row.get("message_text", ""),
            "date": date_label(ts), "sender_name": person_name.get(row.get("sender_user_id", ""), ""),
            "event": ev,
        }

    # ----------------------------------------------------------- hero pick
    def score(u: dict) -> tuple:
        s = u["stats"]
        return (s["distinct_actions"], s["n_overrides"] > 0, s["has_image"], s["has_voice"], s["has_scam"], s["n_convs"])

    ranked = sorted(users_out.values(), key=score, reverse=True)
    hero_uid = ranked[0]["user_id"] if ranked else None

    payload = {
        "meta": {
            "rank": 18, "total_participants": 1983,
            "action_accuracy": 0.933, "type_accuracy": 0.967, "joint_accuracy": 0.900,
            "exact_reason": 0.767, "mean_confidence_error": 0.0067,
            "routing_calls": 32, "raw_message_count": 110, "cost_usd": 0,
            "semantic_contradictions_caught": 15,
            "hero_user_id": hero_uid,
        },
        "users": users_out,
        "evidence": evidence_lookup,
    }

    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
    print("hero candidates:")
    for u in ranked[:6]:
        print(f'  {u["user_id"]:>6} {u["name"]:<18} score={score(u)} convs={u["stats"]["n_convs"]} new={u["stats"]["n_new"]}')


if __name__ == "__main__":
    main()
