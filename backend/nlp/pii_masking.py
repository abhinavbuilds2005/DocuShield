"""
DocuShield AI — Deterministic PII Masking & Output Boundary Sanitizer

Provides deterministic, field-aware, and idempotent PII redaction for:
- Aadhaar numbers (12-digit format)
- PAN numbers (10-character alphanumeric format)
- Driving Licence numbers (state-coded Indian DL formats)
- Personal names & father's name
- Dates of birth
- Unstructured text (OCR full text, raw QR text, and validation details)

All masking functions are strictly idempotent: running them multiple times on
already-masked strings produces identical output without corrupting text.
Internal forensic analysis runs on unmasked values; this module is applied
at the serialization / response boundary.
"""

import copy
import re
from typing import Any, Dict, Optional


def mask_aadhaar(val: Any) -> Any:
    """
    Masks 12-digit Aadhaar number to standard privacy format: XXXX XXXX 1234.
    Preserves already-masked values.
    """
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s or "XXXX" in s or "••••" in s:
        return s
    
    # 1. 12 consecutive digits or grouped as 4-4-4 (with spaces or dashes)
    return re.sub(
        r"\b(\d{4})[\s-]?(\d{4})[\s-]?(\d{4})\b",
        r"XXXX XXXX \3",
        s
    )


def mask_pan(val: Any) -> Any:
    """
    Masks Indian PAN (5 alpha + 4 numeric + 1 alpha) to ABCDE****F format.
    Preserves already-masked values.
    """
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s or "****" in s or "••••" in s:
        return s
    
    # Standard PAN pattern: 5 uppercase letters + 4 digits + 1 uppercase letter
    return re.sub(
        r"\b([A-Z]{5})(\d{4})([A-Z])\b",
        r"\1****\3",
        s
    )


def mask_driving_license(val: Any) -> Any:
    """
    Masks Indian Driving Licence number (e.g. BR0120190012345 or DL-1420110012345).
    Keeps state code and RTO digits, masks remaining serial digits with asterisks.
    Preserves already-masked values.
    """
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s or "*" in s or "••••" in s:
        return s
    
    # Match standard DL format: 2-letter state code + optional dash/space + 2 digits + remaining characters
    def _repl_dl(m: re.Match) -> str:
        prefix = m.group(1)
        suffix = m.group(2)
        # Mask all alphanumeric characters in suffix with asterisks, preserving dashes/spaces
        masked_suffix = re.sub(r"[A-Za-z0-9]", "*", suffix)
        return prefix + masked_suffix

    return re.sub(
        r"\b([A-Z]{2}[-\s]?[0-9]{2})([-\s]?[0-9A-Za-z]{7,13})\b",
        _repl_dl,
        s
    )


def mask_name(val: Any) -> Any:
    """
    Masks personal name (e.g. 'Aarav Sharma' -> 'A**** S*****').
    Only applied to verified personal name fields.
    Preserves empty, unknown, non-person values, and already-masked names.
    """
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s or s.lower() in ("not detected", "unknown", "—", "none", "n/a"):
        return s
    if "*" in s or "••••" in s:
        return s

    tokens = s.split()
    if not tokens:
        return s

    masked_tokens = []
    for tok in tokens:
        if len(tok) <= 1:
            masked_tokens.append(tok)
        else:
            masked_tokens.append(tok[0] + "*" * (len(tok) - 1))
    return " ".join(masked_tokens)


def mask_dob(val: Any) -> Any:
    """
    Masks date of birth (e.g. '15/08/1990' -> '**/**/1990').
    Preserves year for readability and age validation context, redacting day and month.
    Preserves already-masked values.
    """
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s or s.lower() in ("not detected", "unknown", "—", "none", "n/a"):
        return s
    if "*" in s or "XX" in s or "••" in s:
        return s

    # Match DD/MM/YYYY, DD-MM-YYYY, or DD.MM.YYYY
    m = re.match(r"^(\d{1,2})([./-])(\d{1,2})\2(\d{2,4})$", s)
    if m:
        sep = m.group(2)
        year = m.group(4)
        return f"**{sep}**{sep}{year}"


    # Match YYYY/MM/DD
    m_iso = re.match(r"^(\d{4})([./-])(\d{1,2})\2(\d{1,2})$", s)
    if m_iso:
        year = m_iso.group(1)
        sep = m_iso.group(2)
        return f"{year}{sep}**{sep}**"

    return s


def mask_passport(val: Any) -> Any:
    """
    Masks passport number (e.g. 'A1234567' -> 'A*****67', 'AN499565' -> 'A*****65').
    """
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s or "*" in s or "••••" in s:
        return s
    if len(s) >= 7 and re.match(r"^[A-Z0-9]{1,2}[0-9]{6,7}$", s.upper()):
        return s[0] + "*" * (len(s) - 3) + s[-2:]
    return s


def mask_epic(val: Any) -> Any:
    """Masks Indian Voter ID / EPIC number (e.g. 'WBD1234567' -> 'WBD****567')."""
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s or "*" in s or "••••" in s:
        return s
    return re.sub(r"\b([A-Z]{3})(\d{4})(\d{3})\b", r"\1****\3", s)


def mask_mrz(val: Any) -> Any:
    """Masks personal name, document number, and DOB inside ICAO MRZ lines while keeping format header."""
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s or s.lower() in ("not detected", "unknown", "—", "none", "n/a"):
        return s

    def _mask_line(line: str) -> str:
        clean = line.strip()
        if len(clean) < 20 or "<" not in clean:
            return mask_pii_text(clean)
        if clean.startswith(("P<", "V<", "I<", "A<", "C<")) and len(clean) >= 5:
            return clean[:5] + re.sub(r"[A-Z0-9]", "*", clean[5:])
        # Line 2: keep nationality (pos 10:13) and sex (pos 20) if TD3-like, mask document/DOB/expiry digits
        return re.sub(r"[A-Z0-9]", "*", clean)

    if "|" in s:
        return " | ".join(_mask_line(part) for part in s.split("|"))
    return _mask_line(s)


def _mask_any_id(val: Any) -> Any:
    """Applies all structured ID maskers (Aadhaar, PAN, DL, Passport, EPIC) for generic ID fields."""
    if not isinstance(val, str):
        return val
    s = mask_aadhaar(val)
    s = mask_pan(s)
    s = mask_driving_license(s)
    s = mask_epic(s)
    s = mask_passport(s)
    return s


def _mask_field_by_label(field_label: str, val: Any) -> Any:
    """Dispatches field-appropriate PII masking based on field key/label."""
    label = (field_label or "").lower()
    if label in ("aadhaar_number", "aadhaar", "national_id") or "aadhaar" in label or "national id" in label:
        return mask_aadhaar(val)
    if label in ("id_number",):
        return _mask_any_id(val)
    if label in ("pan_number", "pan") or "pan" in label:
        return mask_pan(val)
    if label in ("licence_number", "license_number", "driving_license_number", "dl_number") or any(k in label for k in ("licence", "license", "dl")):
        return mask_driving_license(val)
    if label in ("passport_number", "passport") or "passport" in label:
        return mask_passport(val)
    if label in ("epic_number", "voter_id") or "epic" in label or "voter" in label:
        return mask_epic(val)
    if label == "mrz":
        return mask_mrz(val)
    if label in ("name", "father_name", "mother_name", "spouse_name", "holder_name", "full_name", "elector_name", "relation_name") or "name" in label:
        return mask_name(val)
    if label in ("dob", "date_of_birth", "birth_date", "dob_or_age") or "dob" in label or "birth" in label:
        return mask_dob(val)
    return mask_pii_text(val)


def mask_pii_text(text: Any) -> Any:
    """
    Scans freeform text (such as OCR full text, QR payloads, or explanation notes)
    and replaces Aadhaar, PAN, and DL patterns with masked representations.
    Idempotent.
    """
    if not isinstance(text, str) or not text:
        return text

    # 1. Aadhaar numbers (12-digit grouped or contiguous)
    text = re.sub(
        r"\b(\d{4})[\s-](\d{4})[\s-](\d{4})\b",
        r"XXXX XXXX \3",
        text
    )
    # Match standalone 12 digits (not preceded by word char or dash)
    text = re.sub(
        r"(?<![A-Za-z0-9])(\d{4})(\d{4})(\d{4})(?![A-Za-z0-9])",
        r"XXXX XXXX \3",
        text
    )

    # 2. PAN numbers
    text = re.sub(
        r"\b([A-Z]{5})(\d{4})([A-Z])\b",
        r"\1****\3",
        text
    )

    # 3. Driving Licence numbers
    def _repl_dl_text(m: re.Match) -> str:
        prefix = m.group(1)
        suffix = m.group(2)
        masked_suffix = re.sub(r"[A-Za-z0-9]", "*", suffix)
        return prefix + masked_suffix

    text = re.sub(
        r"\b([A-Z]{2}[-\s]?[0-9]{2})([-\s]?[0-9A-Za-z]{7,13})\b",
        _repl_dl_text,
        text
    )

    # 4. Voter ID / EPIC numbers (3 uppercase letters + 7 digits)
    text = re.sub(r"\b([A-Z]{3})(\d{4})(\d{3})\b", r"\1****\3", text)

    # 5. ICAO MRZ lines embedded in freeform text
    text = re.sub(
        r"\b([PVIAC]<[A-Z]{3})([A-Z0-9<]{15,})",
        lambda m: m.group(1) + re.sub(r"[A-Z0-9]", "*", m.group(2)),
        text
    )

    return text


def _sanitize_field_list(items: Any) -> None:
    """In-place PII scrubbing for lists of field check dicts."""
    if not isinstance(items, list):
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        label = str(item.get("field", ""))
        if "value" in item:
            item["value"] = _mask_field_by_label(label, item.get("value"))
        if "raw_value" in item:
            item["raw_value"] = _mask_field_by_label(label, item.get("raw_value"))
        if "details" in item:
            item["details"] = mask_pii_text(item["details"])


def sanitize_screening_response(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Field-aware public response sanitizer applied at the API output boundary.
    Deep-copies the result to prevent mutating internal structures, and scrubs
    PII strictly from designated leaf fields while preserving all status codes,
    scores, metadata, and structural keys.
    """
    if not isinstance(result, dict):
        return result

    sanitized = copy.deepcopy(result)

    # 1. Sanitize schema_fields
    if isinstance(sanitized.get("schema_fields"), dict):
        for field_name, field_data in sanitized["schema_fields"].items():
            if not isinstance(field_data, dict) or "value" not in field_data:
                continue
            field_data["value"] = _mask_field_by_label(field_name, field_data.get("value"))
            if "raw_value" in field_data:
                field_data["raw_value"] = _mask_field_by_label(field_name, field_data.get("raw_value"))

    # 2. Sanitize structural_checks.field_details
    if isinstance(sanitized.get("structural_checks"), dict):
        _sanitize_field_list(sanitized["structural_checks"].get("field_details"))

    # 3. Sanitize signals.nlp_validation
    if isinstance(sanitized.get("signals"), dict):
        nlp_sig = sanitized["signals"].get("nlp_validation")
        if isinstance(nlp_sig, dict):
            if "extracted_full_text" in nlp_sig:
                nlp_sig["extracted_full_text"] = mask_pii_text(nlp_sig["extracted_full_text"])
            _sanitize_field_list(nlp_sig.get("field_checks"))
            if isinstance(nlp_sig.get("reasons"), list):
                nlp_sig["reasons"] = [mask_pii_text(r) for r in nlp_sig["reasons"]]

    # 4. Sanitize qr_analysis and qr_extracted_number
    if sanitized.get("qr_extracted_number"):
        sanitized["qr_extracted_number"] = mask_pii_text(sanitized["qr_extracted_number"])

    if isinstance(sanitized.get("qr_analysis"), dict):
        qr = sanitized["qr_analysis"]
        if qr.get("extracted_number"):
            qr["extracted_number"] = mask_pii_text(qr["extracted_number"])
        if qr.get("raw_text"):
            qr["raw_text"] = mask_pii_text(qr["raw_text"])

    # 5. Sanitize list-based explanation/trigger fields
    for list_key in ("critical_mismatches", "critical_triggers", "tampering_signals"):
        if isinstance(sanitized.get(list_key), list):
            sanitized[list_key] = [mask_pii_text(x) for x in sanitized[list_key]]

    # 6. Sanitize validation_rules, why_this_verdict, flagged_regions, forensic_decision_debug
    if isinstance(sanitized.get("validation_rules"), list):
        for rule in sanitized["validation_rules"]:
            if isinstance(rule, dict) and "details" in rule:
                rule["details"] = mask_pii_text(rule["details"])

    if isinstance(sanitized.get("why_this_verdict"), dict):
        why = sanitized["why_this_verdict"]
        for k in ("cautions", "detected_anomalies", "critical_evidence", "positive_checks"):
            if isinstance(why.get(k), list):
                why[k] = [mask_pii_text(x) for x in why[k]]
        if isinstance(why.get("detector_explanations"), dict):
            for det in why["detector_explanations"].values():
                if isinstance(det, dict) and "explanation" in det:
                    det["explanation"] = mask_pii_text(det["explanation"])

    if isinstance(sanitized.get("flagged_regions"), list):
        for reg in sanitized["flagged_regions"]:
            if isinstance(reg, dict) and "reason" in reg:
                reg["reason"] = mask_pii_text(reg["reason"])

    if isinstance(sanitized.get("forensic_decision_debug"), dict):
        dbg = sanitized["forensic_decision_debug"]
        for k in ("triggered_signals", "cautions", "weak_or_uncertain_signals"):
            if isinstance(dbg.get(k), list):
                dbg[k] = [mask_pii_text(x) for x in dbg[k]]
        if isinstance(dbg.get("checksum_result"), dict):
            _sanitize_field_list(dbg["checksum_result"].get("fields"))
        if isinstance(dbg.get("regex_field_validation_result"), dict):
            _sanitize_field_list(dbg["regex_field_validation_result"].get("failed_fields"))

    # 7. Sanitize field_crop_extractions and field_crop_ocr_metadata if present
    for crop_key in ("field_crop_extractions", "field_crop_ocr_metadata"):
        if isinstance(sanitized.get(crop_key), dict):
            for c_data in sanitized[crop_key].values():
                if isinstance(c_data, dict) and "text" in c_data:
                    c_data["text"] = mask_pii_text(c_data["text"])

    return sanitized
