"""Fast deterministic field normalization, Soundex phonetics, and MinHash/LSH signatures.

Zero LLM calls — designed for horizontal vectorization / Spark / DuckDB / Polars scale.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from enterprise_er.data_febrl import PatientRecord


_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_NON_DIGIT = re.compile(r"[^0-9]")
_STREET_MAP = {
    "st": "street",
    "str": "street",
    "rd": "road",
    "ave": "avenue",
    "av": "avenue",
    "blvd": "boulevard",
    "dr": "drive",
    "ln": "lane",
    "ct": "court",
    "tce": "terrace",
}


def soundex(name: str) -> str:
    """Standard American Soundex phonetic code (4 chars)."""
    s = re.sub(r"[^a-z]", "", name.lower())
    if not s:
        return ""
    mapping = {
        "b": "1", "f": "1", "p": "1", "v": "1",
        "c": "2", "g": "2", "j": "2", "k": "2", "q": "2", "s": "2", "x": "2", "z": "2",
        "d": "3", "t": "3",
        "l": "4",
        "m": "5", "n": "5",
        "r": "6",
    }
    first = s[0]
    digits: list[str] = []
    prev = mapping.get(first, "")
    for ch in s[1:]:
        code = mapping.get(ch, "")
        if code and code != prev:
            digits.append(code)
        prev = code
    return (first + "".join(digits) + "000")[:4]


def normalize_text(value: str, expand_street: bool = False) -> str:
    clean = _NON_ALNUM.sub(" ", (value or "").lower()).strip()
    tokens = clean.split()
    if expand_street:
        tokens = [_STREET_MAP.get(tok, tok) for tok in tokens]
    return " ".join(tokens)


def normalize_digits(value: str) -> str:
    return _NON_DIGIT.sub("", value or "")


def _minhash_bands(text: str, n_bands: int = 2) -> list[str]:
    """Deterministic character 3-gram MinHash LSH band signatures."""
    padded = f"  {text}  "
    shingles = {padded[i : i + 3] for i in range(max(1, len(padded) - 2))}
    if not shingles:
        return [""] * n_bands
    sigs: list[str] = []
    for b in range(n_bands):
        salt = f"b{b}:".encode("utf-8")
        min_h = min(hashlib.blake2b(salt + sh.encode("utf-8"), digest_size=4).hexdigest() for sh in shingles)
        sigs.append(min_h[:5])
    return sigs


@dataclass(frozen=True)
class NormalizedRecord:
    rec_id: str
    entity_id: str
    given_name: str
    surname: str
    address_1: str
    suburb: str
    postcode: str
    state: str
    date_of_birth: str
    soc_sec_id: str
    # Blocking keys
    given_soundex: str
    surname_soundex: str
    dob_year: str
    dob_month: str
    postcode_prefix: str
    ssn_last4: str
    lsh_sig_0: str
    lsh_sig_1: str

    def blocking_value(self, field: str) -> str:
        return str(getattr(self, field, ""))


def normalize_record(rec: PatientRecord) -> NormalizedRecord:
    gn = normalize_text(rec.given_name)
    sn = normalize_text(rec.surname)
    addr = normalize_text(f"{rec.street_number} {rec.address_1}", expand_street=True)
    suburb = normalize_text(rec.suburb)
    pc = normalize_digits(rec.postcode)
    state = normalize_text(rec.state)
    dob = normalize_digits(rec.date_of_birth)
    ssn = normalize_digits(rec.soc_sec_id)

    lsh = _minhash_bands(f"{gn} {sn} {addr}".strip(), n_bands=2)
    return NormalizedRecord(
        rec_id=rec.rec_id,
        entity_id=rec.entity_id,
        given_name=gn,
        surname=sn,
        address_1=addr,
        suburb=suburb,
        postcode=pc,
        state=state,
        date_of_birth=dob,
        soc_sec_id=ssn,
        given_soundex=soundex(gn),
        surname_soundex=soundex(sn),
        dob_year=dob[:4] if len(dob) >= 4 else "",
        dob_month=dob[4:6] if len(dob) >= 6 else "",
        postcode_prefix=pc[:3] if len(pc) >= 3 else pc,
        ssn_last4=ssn[-4:] if len(ssn) >= 4 else "",
        lsh_sig_0=lsh[0],
        lsh_sig_1=lsh[1],
    )
