"""
pgdb.fields
-------------------
Canonical field types for a pgdb schema file. One type = one Postgres
column shape, plus which tier enforces it:

  * DB tier    — a real Postgres type/constraint (STRING, INT, REFERENCE, ...).
  * app tier   — no DB guarantee; checked in pgdb.validation before every
                 write (EMAIL, PHONE, SELECT). SELECT is deliberately NOT a
                 Postgres ENUM or CHECK constraint — options are a business
                 rule, not a storage-engine rule, and the project's own call
                 was to keep that in the validation layer so options can
                 change without a migration.

This module is Postgres-shaped on purpose (docs/arc.MD §3.4 addendum: pgdb
+ relay are one opinionated pair, not a generic multi-backend abstraction).
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import uuid as _uuid
from dataclasses import dataclass
from typing import Any

#: lowercase, digits, and _ only, starting with a letter — a field name is
#: a physical Postgres column identifier. The admin UI's FieldEditor
#: sanitizes to this same shape live as a user types; this is the defense-
#: in-depth check for a hand-edited schema/patch JSON file, which bypasses
#: that UI entirely.
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

# "data" was shorthand used in early schema drafts for STRING; accepted as a
# permanent alias so nothing written that way breaks.
TYPE_ALIASES = {"DATA": "STRING"}

# canonical type -> Postgres type template. TABLE has no column shape at all
# — it's handled entirely in pgdb.model (a TABLE field generates a whole
# separate child table, not a column on this one).
_SQL_TEMPLATES: dict[str, str] = {
    "STRING": "VARCHAR({length})",
    "TEXT": "TEXT",
    "BOOLEAN": "BOOLEAN",
    "INT": "INTEGER",
    # BIGINT: a 64-bit whole number, for counters and byte sizes that pass INT's
    # 2,147,483,647 ceiling. FLOAT is a double (8 bytes, about 15 digits): the
    # earlier 4-byte REAL kept only about 7, so 16777217 came back as 16777216.
    "BIGINT": "BIGINT",
    "FLOAT": "DOUBLE PRECISION",
    "DECIMAL": "NUMERIC({precision},{scale})",
    "DATE": "DATE",
    "TIME": "TIME",
    "DATETIME": "TIMESTAMPTZ",
    "JSON": "JSONB",
    "EMAIL": "VARCHAR({length})",
    "PHONE": "VARCHAR({length})",
    "SELECT": "VARCHAR({length})",
    "REFERENCE": "UUID",
    "UUID": "UUID",
    # FILE/MULTIFILE (docs/filer-attachment-storage-proposal.md) — deliberately
    # NOT relational: no `target` required (unlike REFERENCE/TABLE), no DB-level
    # foreign key. A FILE column stores a `filer` FilerFile.file_id (a fixed-
    # shape opaque handle, not a UUID) — pgdb only owns the column shape;
    # whether the value resolves to a real, servable file is validated at the
    # relay-hook layer (filer's own after_save/validate hooks), the same
    # "DB tier only enforces shape, app tier enforces meaning" split SELECT's
    # options list already uses. MULTIFILE is a plain JSONB array of
    # {"label": ..., "fileid": ...} objects, structurally identical to JSON —
    # its element shape is likewise an app-tier concern, not a DDL one.
    "FILE": "VARCHAR(32)",
    "MULTIFILE": "JSONB",
}

RELATIONAL_TYPES = frozenset({"REFERENCE", "TABLE"})
APP_VALIDATED_TYPES = frozenset({"EMAIL", "PHONE", "SELECT", "TABLE"})
CANONICAL_TYPES = frozenset(_SQL_TEMPLATES) | {"TABLE"}

DEFAULT_STRING_LENGTH = 255
DEFAULT_DECIMAL_PRECISION = 18
DEFAULT_DECIMAL_SCALE = 2

#: A field name is a physical column name. 50 characters is the project's limit
#: (Postgres's own is 63 and cuts silently, so a stricter limit leaves room and
#: keeps names readable).
MAX_FIELD_NAME_LENGTH = 50

#: The longest VARCHAR Postgres accepts.
MAX_STRING_LENGTH = 10_485_760

#: A field id: two capital letters and two digits (AA01, BC12) — its identity
#: for ever, so a typo must not silently become a new field.
FIELD_ID_RE = re.compile(r"^[A-Z]{2}[0-9]{2}$")

_LENGTH_TYPES = frozenset({"STRING", "EMAIL", "PHONE", "SELECT"})
_BOOL_WORDS = frozenset({"true", "false", "t", "f", "yes", "no", "y", "n", "on", "off", "1", "0"})
_INT_LIMITS = {"INT": 2_147_483_647, "BIGINT": 9_223_372_036_854_775_807}
_NOW_DEFAULTS = frozenset({"now", "now()", "current_timestamp", "today", "current_date"})


class FieldError(ValueError):
    """A field declaration in a schema file is invalid — always a hard
    `arc pgdb plan`/`migrate` failure, never silently coerced."""


def normalize_type(raw: str, *, where: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise FieldError(f"{where}: 'type' must be a non-empty string.")
    upper = raw.strip().upper()
    upper = TYPE_ALIASES.get(upper, upper)
    if upper not in CANONICAL_TYPES:
        raise FieldError(
            f"{where}: unknown type '{raw}' — expected one of "
            f"{sorted(CANONICAL_TYPES)} (aliases: {TYPE_ALIASES})."
        )
    return upper


@dataclass(frozen=True)
class Field:
    """One declared field, already normalized from raw schema-file JSON.

    `id` is the stable identity (e.g. "AA01") — diffing and rename-detection
    key off THIS, never off `name`. Renaming a field in a schema file (same
    id, new name) becomes a non-destructive RENAME COLUMN; changing the id
    is indistinguishable from dropping one field and adding another, on
    purpose — that's the escape hatch for "this really is a different field".
    """

    id: str
    name: str
    type: str
    required: bool = False
    unique: bool = False
    primary_key: bool = False  # UUID only (enforced in parse_field below); only valid
    # on a "system": true schema (enforced in pgdb.model,
    # which is where "exactly one per schema" is checked too
    # — needs every field at once, not just this one).
    length: int | None = None
    precision: int | None = None
    scale: int | None = None
    default: Any = None
    options: tuple[str, ...] | None = None  # SELECT only — a fixed choice list
    list: bool = True  # UI-only (admin's Data Browser table/list view, docs/
    # admin-ui-ux-review.md #4) — NOT a DDL/storage concern,
    # pgdb.ddl never reads this. Default True so every
    # already-authored schema keeps showing every column
    # unless a plugin explicitly opts a field OUT (e.g. a
    # verbose JSON/MULTIFILE blob that's fine in the row
    # editor but clutters a table view of many rows).
    group: str | None = None  # UI-only, same posture as `list` above — never read
    # by pgdb.ddl, purely a hint for admin's Row Editor
    # to section a long field list (docs/admin-ui-ux-review.md,
    # the same gap already named at §3.2/§7.1). None means
    # "ungrouped" — a schema that never sets this renders
    # exactly as before, one flat list, no section headers.
    target: str | None = None  # REFERENCE / TABLE only — table this points to
    target_field: str | None = None  # REFERENCE only — which field on `target` this
    # points at. None = the implicit PK ("id") — the
    # only option TABLE fields ever have. When set,
    # this field's REAL physical column type is the
    # TARGET field's type, not the plain "UUID" this
    # class's own sql_type() below always returns for
    # REFERENCE — that resolution needs every plugin's
    # schemas at once, so it can't happen on a single
    # Field in isolation; see pgdb.migrate.resolve_ref_columns.

    def is_column(self) -> bool:
        """False only for TABLE — it generates a child table, not a column
        on this one, so it never appears in this table's own DDL."""
        return self.type != "TABLE"

    def sql_type(self) -> str:
        """The type THIS field alone can determine. For a REFERENCE field
        with target_field set, this is deliberately NOT the field's real
        physical column type (that's resolved cross-schema, see
        target_field's docstring above) — callers that care about the real
        type for such a field must go through
        pgdb.migrate.resolve_ref_columns instead of calling this directly."""
        if not self.is_column():
            raise FieldError(f"field '{self.name}' (TABLE) has no column type.")
        template = _SQL_TEMPLATES[self.type]
        if self.type == "STRING" or self.type in ("EMAIL", "PHONE", "SELECT"):
            return template.format(length=self.length or DEFAULT_STRING_LENGTH)
        if self.type == "DECIMAL":
            if not self.precision:
                raise FieldError(
                    f"field '{self.name}' (DECIMAL) requires 'precision' "
                    f"(and optionally 'scale', default 0)."
                )
            return template.format(precision=self.precision, scale=self.scale or 0)
        return template

    def options_list(self) -> list[str]:
        if self.type != "SELECT":
            return []
        return list(self.options or ())


def parse_field(raw: dict, *, table: str, index: int) -> Field:
    """Parse+validate one raw field dict from a schema file into a Field."""
    where = f"schema '{table}', field #{index + 1}"

    field_id = raw.get("id")
    if not field_id or not isinstance(field_id, str):
        raise FieldError(
            f"{where}: missing required string key 'id' (a stable field identity, e.g. \"AA01\")."
        )
    if not FIELD_ID_RE.match(field_id):
        raise FieldError(
            f"{where}: field id '{field_id}' is invalid — an id is two capital letters and "
            f"two digits, for example \"AA01\". The id is the field's identity for ever."
        )
    name = raw.get("name")
    if not name or not isinstance(name, str):
        raise FieldError(f"{where} ('{field_id}'): missing required string key 'name'.")
    if not _NAME_RE.match(name):
        raise FieldError(
            f"{where} ('{field_id}'): field name '{name}' is invalid — lowercase letters, "
            f"digits, and underscore only, starting with a letter (e.g. 'order_date')."
        )

    if len(name) > MAX_FIELD_NAME_LENGTH:
        raise FieldError(
            f"{where} ('{field_id}'): field name '{name}' is {len(name)} characters long — "
            f"at most {MAX_FIELD_NAME_LENGTH} are allowed."
        )

    where = f"schema '{table}', field '{name}' ({field_id})"
    ftype = normalize_type(raw.get("type", ""), where=where)

    required = bool(raw.get("required", raw.get("req", False)))
    unique = bool(raw.get("unique", False))
    primary_key = bool(raw.get("primary_key", False))
    list_in_view = bool(raw.get("list", True))
    group = raw.get("group")
    if group is not None and (not isinstance(group, str) or not group.strip()):
        raise FieldError(f"{where}: 'group', when given, must be a non-empty string.")
    length = raw.get("length")
    precision = raw.get("precision")
    scale = raw.get("scale")
    default = raw.get("default")
    options = raw.get("options")
    target = raw.get("target")
    target_field = raw.get("target_field")

    if primary_key and ftype != "UUID":
        raise FieldError(f"{where}: 'primary_key' is only valid for type UUID (got {ftype}).")
    if ftype == "DECIMAL":
        # An unspecified precision / scale gets the defaults: NUMERIC(18,2).
        # Only a precision (10) keeps two decimals (10,2); only a scale (4) keeps
        # precision 18 (18,4).
        precision = DEFAULT_DECIMAL_PRECISION if precision is None else precision
        scale = DEFAULT_DECIMAL_SCALE if scale is None else scale
        for label, value in (("precision", precision), ("scale", scale)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise FieldError(f"{where}: '{label}' must be a whole number, 0 or more (got {value!r}).")
        if precision < 1 or scale > precision:
            raise FieldError(
                f"{where}: DECIMAL needs a precision of at least 1 and a scale that is not larger "
                f"than it (got precision {precision}, scale {scale})."
            )
    if ftype == "SELECT":
        if (
            not isinstance(options, list)
            or not options
            or not all(isinstance(o, str) and o for o in options)
        ):
            raise FieldError(
                f"{where}: type SELECT requires 'options' as a non-empty JSON array of strings."
            )
        options = tuple(options)
    elif options is not None:
        raise FieldError(f"{where}: 'options' is only valid for type SELECT.")
    if length is not None and ftype in _LENGTH_TYPES:
        if isinstance(length, bool) or not isinstance(length, int) or not 1 <= length <= MAX_STRING_LENGTH:
            raise FieldError(
                f"{where}: 'length' must be a whole number from 1 to {MAX_STRING_LENGTH:,} "
                f"(got {length!r})."
            )
    if ftype in RELATIONAL_TYPES and not target:
        raise FieldError(
            f"{where}: type {ftype} requires 'target' (the table/child-schema it points to)."
        )
    if target_field is not None:
        if ftype != "REFERENCE":
            raise FieldError(
                f"{where}: 'target_field' is only valid for type REFERENCE (got {ftype}) "
                f"— a TABLE field always links via the implicit parent/id relationship."
            )
        if not isinstance(target_field, str) or not target_field.strip():
            raise FieldError(f"{where}: 'target_field', when given, must be a non-empty string.")
        target_field = target_field.strip()
        if target_field == "id":
            target_field = None  # "id" IS the default — normalize away the redundancy
            # so every other file only ever has to handle one case
            # ("None means id"), not two spellings of it.

    validate_default(default, ftype=ftype, length=length, options=options, where=where)

    return Field(
        id=field_id,
        name=name,
        type=ftype,
        required=required,
        unique=unique,
        primary_key=primary_key,
        length=length,
        precision=precision,
        scale=scale,
        default=default,
        options=options,
        target=target,
        target_field=target_field,
        list=list_in_view,
        group=group,
    )


def validate_default(
    default: Any, *, ftype: str, length: int | None, options: Any, where: str
) -> None:
    """A declared default must be something the column can hold: the right
    kind of value for the type, within the length, and (SELECT) one of the
    options. Caught when the file is loaded, instead of as a Postgres error in
    the middle of a migration. Strings that Postgres itself reads as the type
    ("1" for an INT, "true" for a BOOLEAN) are accepted, because schema files
    written that way already exist."""
    if default is None:
        return

    def bad(why: str) -> None:
        raise FieldError(f"{where}: default {default!r} is not valid for a {ftype} field — {why}.")

    if ftype in _LENGTH_TYPES or ftype in ("TEXT", "FILE"):
        if not isinstance(default, str):
            bad("it must be text")
        limit = {"TEXT": None, "FILE": 32}.get(ftype, length or DEFAULT_STRING_LENGTH)
        if limit is not None and len(default) > limit:
            bad(f"it is {len(default)} characters long and the length is {limit}")
        if ftype == "SELECT" and default not in (options or ()):
            bad(f"it must be one of the options {list(options or ())}")
    elif ftype == "BOOLEAN":
        ok = isinstance(default, bool) or (
            isinstance(default, int) and default in (0, 1)
        ) or (isinstance(default, str) and default.strip().lower() in _BOOL_WORDS)
        if not ok:
            bad("use true or false")
    elif ftype in _INT_LIMITS:
        try:
            if isinstance(default, bool) or isinstance(default, float):
                raise ValueError
            number = int(default) if isinstance(default, (int, str)) else None
            if number is None or abs(number) > _INT_LIMITS[ftype]:
                raise ValueError
        except ValueError:
            bad(f"use a whole number within {ftype}'s range")
    elif ftype in ("FLOAT", "DECIMAL"):
        try:
            if isinstance(default, bool) or not isinstance(default, (int, float, str)):
                raise ValueError
            float(default)
        except ValueError:
            bad("use a number")
    elif ftype in ("DATE", "DATETIME"):
        if not isinstance(default, str):
            bad("use an ISO date or one of now / today")
        if default.strip().lower() not in _NOW_DEFAULTS:
            try:
                if ftype == "DATE":
                    _dt.date.fromisoformat(default.strip())
                else:
                    _dt.datetime.fromisoformat(default.strip().replace("Z", "+00:00"))
            except ValueError:
                bad("use an ISO date (2026-01-31 / 2026-01-31T10:00:00) or one of now / today")
    elif ftype == "TIME":
        try:
            _dt.time.fromisoformat(str(default).strip())
        except ValueError:
            bad("use a time such as 09:30:00")
    elif ftype in ("JSON", "MULTIFILE"):
        if isinstance(default, str):
            try:
                json.loads(default)
            except ValueError:
                bad("a text default must itself be valid JSON")
        elif not isinstance(default, (dict, list, int, float, bool)):
            bad("use JSON (an object, a list, a number or valid JSON text)")
    elif ftype in ("UUID", "REFERENCE"):
        try:
            _uuid.UUID(str(default))
        except ValueError:
            bad("use a UUID")
    elif ftype == "TABLE":
        bad("a child-table field has no column, so it cannot have a default")
