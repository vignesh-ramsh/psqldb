"""
pgdb.model
-------------------
Loads one plugin's `schemas/*.json` directory into TableSchema objects.

Convention (business-plugin side): a plugin declares its own tables under
`plugins/<name>/schemas/<Table Name>.json` — one file per table, filename
(slugified) becomes the physical table name. A business plugin's register()
calls `arc.pgdb.register_model(path_to_its_schemas_dir)` — see
pgdb.migrate.ModelRegistry — which is how pgdb discovers what to diff
and apply, without ever importing a business plugin's Python code to do it.

System-field injection (never declared by a business plugin):
  * normal table:  id, created_at, updated_at, created_by, updated_by, _state
  * child table:   id, parent, idx, created_at, updated_at, created_by,
                    updated_by, _state — each child row tracks its own
                    creation/update independently of the parent row; there
                    is no inheritance from the parent's own audit fields.
  * `"system": true` table: none of the above injected — the file declares
    every field itself, exactly like pgdb's own _trash/_field_registry/
    _patch_history (which are raw SQL, not schema files, but the same
    "fully self-declared" idea). The ONE additional thing "system": true
    grants (on top of the exemption above, unchanged) is permission for the
    table's name to keep a leading `_` (see slugify_table_name below) —
    reserved otherwise for pgdb's own internal tables.

`_state` exists on every table (child tables included) because the soft-
delete trigger (pgdb.ddl.SOFT_DELETE_TRIGGER_SQL) cascades a child's
`_state` to 99 the same way it does the parent's — it needs the column to
exist everywhere it might fire.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from dataclasses import field as dc_field
from functools import cached_property
from pathlib import Path
from typing import Any

from . import schema_spec
from .fields import Field, FieldError, parse_field
from .schema_spec import CodecError

_logger = logging.getLogger("pgdb")
_SLUG_RE = re.compile(r"[^a-z0-9_]+")
POSTGRES_IDENTIFIER_LIMIT = 63  # NAMEDATALEN - 1; Postgres silently truncates past this


class SchemaError(ValueError):
    """A schema file itself (not one field in it) is invalid."""


# An index/unique_together "key" — same shape fields._NAME_RE already
# enforces on a field name, applied here too: both end up interpolated
# straight into a quoted SQL identifier by pgdb.ddl (CREATE INDEX
# "{key}" / CONSTRAINT "{key}"), never as a parameter. A key containing a
# literal `"` breaks out of that identifier position; a schema file is
# normally developer-authored, but save_schema_file (admin's Schema
# Builder) accepts arbitrary `content` from an HTTP caller, so this is a
# real, reachable input, not just a defensive-programming nicety.
_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _check_key(key: Any, kind: str, path: Path) -> None:
    if not isinstance(key, str) or not _KEY_RE.match(key):
        raise SchemaError(
            f"{path}: {kind} key {key!r} must be a plain identifier matching "
            f"[a-z][a-z0-9_]* (lowercase letters, digits, underscore, starting "
            f"with a letter)."
        )
    if len(key) > POSTGRES_IDENTIFIER_LIMIT:
        raise SchemaError(
            f"{path}: {kind} key {key!r} is longer than Postgres's "
            f"{POSTGRES_IDENTIFIER_LIMIT}-character identifier limit — Postgres "
            f"would silently truncate it, risking a collision with an unrelated "
            f"constraint/index. Shorten it."
        )


_RESERVED_SYSTEM_TABLE_NAMES = frozenset({"_trash", "_field_registry", "_patch_history"})


def slugify_table_name(filename_stem: str, *, system: bool = False) -> str:
    """ "Legal Tasks" -> "legal_tasks". Must produce a valid, boring Postgres
    identifier — collisions and invalid names are rejected loudly at plan/
    migrate time, never silently mangled further than this one deterministic
    rule.

    A leading underscore is preserved ONLY when `system=True` — reserved for
    a schema explicitly declaring `"system": true`, never a normal or child
    table (a normal/child filename that happens to start with `_` still has
    it silently stripped, exactly as before). Patches always pass
    system=True: a patch never CREATES a table, only resolves a filename to
    whatever physical table an existing schema already produced, so it must
    be able to reach an underscore-prefixed name too — this grants no new
    table-creation capability, since a patch aimed at a name nothing created
    is just skipped with a warning (see pgdb.migrate).

    `_trash`/`_field_registry`/`_patch_history`/`_audit_*` are pgdb's own
    internal tables, created via raw SQL directly in pgdb.ddl — they never
    go through this function at all, so this is a defensive collision guard
    against a THIRD-PARTY schema claiming one of those exact reserved names,
    not something that governs pgdb's own bootstrap tables."""
    stray = sorted({c for c in filename_stem if ord(c) > 127})
    if stray:
        raise SchemaError(
            f"schema filename '{filename_stem}' contains non-English character(s) {stray} — a file "
            f"name becomes the table name, so it may only use English letters (a-z), digits, "
            f"spaces, '-' and '_'. (Replacing them silently would let two different names end up "
            f"as the same table.)"
        )
    raw = _SLUG_RE.sub("_", filename_stem.strip().lower())
    keep_prefix = system and raw.startswith("_")
    core = raw.strip("_")
    if not core or not core[0].isalpha():
        raise SchemaError(
            f"schema filename '{filename_stem}' does not produce a valid "
            f"table name ('{core}') — must start with a letter (after any "
            f"reserved leading underscore) after lowercasing and replacing "
            f"non [a-z0-9_] characters with '_'."
        )
    limit = POSTGRES_IDENTIFIER_LIMIT - (1 if keep_prefix else 0)
    if len(core) > limit:
        raise SchemaError(
            f"schema filename '{filename_stem}' produces a table name "
            f"longer than Postgres's {POSTGRES_IDENTIFIER_LIMIT}-character "
            f"identifier limit — Postgres would silently truncate it, "
            f"risking a collision with an unrelated table. Shorten the "
            f"filename."
        )
    slug = f"_{core}" if keep_prefix else core
    if slug in _RESERVED_SYSTEM_TABLE_NAMES or slug.startswith("_audit_"):
        raise SchemaError(
            f"schema filename '{filename_stem}' produces table name "
            f"'{slug}', which is reserved for pgdb's own internal "
            f"bookkeeping tables — choose a different name."
        )
    return slug


NORMAL_SYSTEM_FIELDS = [
    Field(id="_id", name="id", type="REFERENCE_PK"),  # rendered specially, see ddl.py
    Field(id="_created_at", name="created_at", type="DATETIME"),
    Field(id="_updated_at", name="updated_at", type="DATETIME"),
    # created_by/updated_by hold the acting user's EMAIL (a plain TEXT
    # column, rendered specially in ddl.py) — readable without a join, and
    # pgdb never has to know a "users" table exists (§3.3). TEXT is a real
    # canonical type here (not a REFERENCE_* sentinel) so the Query Engine
    # can filter/order on these columns like any other.
    Field(id="_created_by", name="created_by", type="TEXT"),
    Field(id="_updated_by", name="updated_by", type="TEXT"),
    Field(id="_state", name="_state", type="INT"),
]

CHILD_SYSTEM_FIELDS = [
    Field(id="_id", name="id", type="REFERENCE_PK"),
    Field(
        id="_parent", name="parent", type="REFERENCE_UUID"
    ),  # FK target filled in once the owning parent is known
    Field(id="_idx", name="idx", type="INT"),
    Field(id="_created_at", name="created_at", type="DATETIME"),
    Field(id="_updated_at", name="updated_at", type="DATETIME"),
    # created_by/updated_by track who created/last-touched THIS child row
    # specifically — independent of the parent row's own created_by/updated_by,
    # exactly the same per-row semantics NORMAL_SYSTEM_FIELDS already has above
    # (the acting user's email, TEXT). No inheritance from the parent happens
    # anywhere; a child row's audit fields have only ever meant "this row."
    Field(id="_created_by", name="created_by", type="TEXT"),
    Field(id="_updated_by", name="updated_by", type="TEXT"),
    Field(id="_state", name="_state", type="INT"),
]


@dataclass(frozen=True)
class TableSchema:
    table: str  # slugified physical table name
    plugin: str  # owning plugin name (attributed by the caller, not this file)
    source_path: Path
    system: bool  # self-declares every field (no auto-injection); also permits a `_`-prefixed table name
    audit: bool
    child: bool
    fields: list[Field]
    indexes: list[dict]
    system_fields: list[Field]  # already resolved for this table (empty if system=True or is_patch)
    is_patch: bool = False  # from plugins/<plugin>/patches/, not plugins/<plugin>/schemas/ —
    # see pgdb.migrate: never creates its table (skip+warn if missing),
    # diffed against ONLY the fields this same plugin already owns on that
    # table (never another plugin's, and never TABLE-typed/child fields)
    warnings: tuple[str, ...] = ()  # load-time notices (a skipped field, ...) that
    # pgdb.migrate adds to the plan's warnings
    skipped_fields: tuple[str, ...] = ()  # names of fields left out because the file gave them
    # no id; their columns, if any exist, are kept by the migration
    unique_together: list[dict] = dc_field(default_factory=list)  # [{"key": ..., "fields": [...]}, ...] —
    # a composite (multi-column) natural key, for the shape a single
    # field's own "unique": true can't express (e.g. one attendance row
    # per employee PER DAY — neither column alone is unique, only the
    # pair). Schema-only, like system/audit/child — a patch never creates
    # a table, so it can't declare the table's own key either
    # (schema_spec.PatchFileSpec has no such field at all, rejected
    # structurally). Rendered as a real Postgres UNIQUE constraint and
    # diffed like one — see pgdb.ddl/pgdb.migrate.
    layout: tuple[dict, ...] = ()  # UI-only, never read by migrate/relay: how the admin Row Details
    # popup lays this table out — the file's `fields` list in order, each entry either
    # {"field": <name>} or a break {"break": "tab" | "section" | "column", "label"?, "collapsed"?}.
    # Empty when the file has no breaks (see _split_layout).

    def all_fields(self) -> list[Field]:
        return [*self.system_fields, *self.fields]

    def column_fields(self) -> list[Field]:
        return [f for f in self.all_fields() if f.is_column()]

    @cached_property
    def columns_by_name(self) -> dict[str, Field]:
        """name -> Field for every real column on this table. Memoized:
        this exact dict was being rebuilt from scratch on every single
        query the Query Engine built (relay.query calls this shape in half
        a dozen places — parse_filters, render_order_by, build_select,
        build_aggregate — once per call, every time) despite `fields`
        never changing after boot. Safe to cache on the instance itself
        because a TableSchema is immutable post-boot (frozen dataclass;
        pgdb.schema()'s patch-merge path produces a distinct new
        instance via dataclasses.replace() rather than mutating this one,
        so a merged schema's cache is never shared with — or stale
        relative to — its base's)."""
        return {f.name: f for f in self.column_fields()}

    def child_fields(self) -> list[Field]:
        """This table's own TABLE-typed fields — each names a child schema
        this table owns (see resolve_child_owners in migrate.py)."""
        return [f for f in self.fields if f.type == "TABLE"]


#: Column names pgdb adds to every normal table itself. A patch cannot declare
#: one either (it would be a second column of the same name).
RESERVED_COLUMN_NAMES = frozenset(f.name for f in NORMAL_SYSTEM_FIELDS)


#: Layout breaks: entries of a schema file's `fields` list that are not fields. UI-only (the
#: admin Row Details popup); they have no id and no name, never become columns, and are taken
#: out of `fields` before anything else reads it.
BREAK_KINDS = ("tab", "section", "column")
MAX_COLUMN_BREAKS_PER_SECTION = 3
MAX_BREAK_LABEL = 60


def is_break(entry: Any) -> bool:
    return isinstance(entry, dict) and "break" in entry


def _split_layout(raw: dict, path: Path, *, is_patch: bool) -> tuple[dict, tuple[dict, ...]]:
    """(the file without its breaks, its layout). The layout is () when there are no breaks."""
    raw_fields = raw.get("fields", [])
    if not isinstance(raw_fields, list) or not any(is_break(e) for e in raw_fields):
        return raw, ()
    if is_patch:
        raise SchemaError(
            f"{path}: a patch cannot hold layout breaks — the table's own schema file lays the table out."
        )
    layout: list[dict] = []
    tab_labels: set[str] = set()
    column_breaks = 0  # in the current section
    for i, entry in enumerate(raw_fields):
        where = f"{path}: fields[{i}]"
        if not is_break(entry):
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                layout.append({"field": entry["name"]})
            continue
        kind = entry.get("break")
        if kind not in BREAK_KINDS:
            raise SchemaError(f"{where}: 'break' must be one of {list(BREAK_KINDS)}, not {kind!r}.")
        allowed = {"break"} | ({"label"} if kind != "column" else set()) | ({"collapsed"} if kind == "section" else set())
        extra = sorted(set(entry) - allowed)
        if extra:
            raise SchemaError(f"{where}: a {kind} break takes only {sorted(allowed)}, not {extra} (a break is not a field).")
        item: dict = {"break": kind}
        if kind != "column":
            label = entry.get("label", "")
            if not isinstance(label, str) or len(label.strip()) > MAX_BREAK_LABEL:
                raise SchemaError(f"{where}: a {kind} break's label must be text of at most {MAX_BREAK_LABEL} characters.")
            label = label.strip()
            if kind == "tab":
                if not label:
                    raise SchemaError(f"{where}: a tab break needs a label.")
                if label.lower() in tab_labels:
                    raise SchemaError(f"{where}: two tabs are called '{label}'.")
                tab_labels.add(label.lower())
            item["label"] = label
        if kind == "section":
            collapsed = entry.get("collapsed", False)
            if not isinstance(collapsed, bool):
                raise SchemaError(f"{where}: 'collapsed' must be true or false.")
            if collapsed:
                item["collapsed"] = True
        if kind == "column":
            column_breaks += 1
            if column_breaks > MAX_COLUMN_BREAKS_PER_SECTION:
                raise SchemaError(
                    f"{where}: at most {MAX_COLUMN_BREAKS_PER_SECTION} column breaks in one section."
                )
        else:
            column_breaks = 0
        layout.append(item)
    return {**raw, "fields": [e for e in raw_fields if not is_break(e)]}, tuple(layout)


def _parse_fields_and_indexes(
    raw: dict,
    path: Path,
    *,
    table: str,
    known_system_columns: set[str],
    reserved_names: frozenset[str] | set[str] = frozenset(),
    is_patch: bool = False,
    skipped: list[str] | None = None,
) -> tuple[list[Field], list[dict]]:
    raw_fields = raw.get("fields", [])
    if not isinstance(raw_fields, list):
        raise SchemaError(f"{path}: 'fields' must be a list.")

    seen_ids: dict[str, int] = {}
    seen_names: dict[str, int] = {}
    fields: list[Field] = []
    for i, rf in enumerate(raw_fields):
        if isinstance(rf, dict) and not rf.get("id"):
            # No id: the field is skipped (not created) and the plan warns. Its id
            # is its identity, so there is nothing to create or compare it by.
            if skipped is not None:
                skipped.append(str(rf.get("name") or f"#{i + 1}"))
            continue
        try:
            f = parse_field(rf, table=table, index=i)
        except FieldError as exc:
            raise SchemaError(f"{path}: {exc}") from exc
        if f.name in reserved_names:
            raise SchemaError(
                f"{path}: field '{f.name}' ({f.id}) uses a name that is reserved — pgdb adds a "
                f"column called '{f.name}' to the table itself. Choose another name."
            )
        if f.id in seen_ids:
            raise SchemaError(
                f"{path}: field id '{f.id}' used twice (field #{seen_ids[f.id] + 1} "
                f"and #{i + 1}) — ids must be unique within a schema file."
            )
        if f.name in seen_names:
            raise SchemaError(
                f"{path}: field name '{f.name}' used twice (field #{seen_names[f.name] + 1} "
                f"and #{i + 1})."
            )
        seen_ids[f.id] = i
        seen_names[f.name] = i
        fields.append(f)

    raw_indexes = raw.get("index", [])
    if not isinstance(raw_indexes, list):
        raise SchemaError(f"{path}: 'index' must be a list.")
    indexes = []
    known_columns = {f.name for f in fields} | known_system_columns
    for idx in raw_indexes:
        key = idx.get("key")
        idx_fields = idx.get("fields")
        if not key or not isinstance(idx_fields, list) or not idx_fields:
            raise SchemaError(
                f"{path}: each 'index' entry needs a 'key' and a non-empty 'fields' list."
            )
        _check_key(key, "index", path)
        # A patch may index columns of the table it extends (the owner's own
        # fields and system columns), which this file cannot see: pgdb.migrate
        # checks those against the whole table once everything is loaded.
        unknown = [f for f in idx_fields if f not in known_columns and f not in (skipped or ())]
        if unknown and not is_patch:
            raise SchemaError(f"{path}: index '{key}' references unknown field(s) {unknown}.")
        # A child-table (TABLE) field has no column to index: it is left out of
        # the index (and the whole index when nothing is left) instead of
        # failing in the middle of a migration.
        table_fields = {f.name for f in fields if f.type == "TABLE"} | set(skipped or ())
        left_out = [f for f in idx_fields if f in table_fields]
        if left_out:
            _logger.warning(
                "%s: index '%s' lists field(s) %s that have no column here (child-table or "
                "skipped fields) — left out of the index.",
                path,
                key,
                left_out,
            )
            idx_fields = [f for f in idx_fields if f not in table_fields]
            if not idx_fields:
                continue
        indexes.append({"key": key, "fields": idx_fields})

    return fields, indexes


def _skipped_warnings(path: Path, skipped: list[str]) -> tuple[str, ...]:
    return tuple(
        f"{path.name}: field '{name}' has no id, so it "
        f"is skipped — it is not created, and a column that already exists is left as it is. "
        f"Give it an id (for example \"AA07\") to use it."
        for name in skipped
    )


def _parse_unique_together(
    raw: dict, path: Path, *, known_columns: set[str]
) -> list[dict]:
    """Schema-only (never called for a patch — schema_spec.PatchFileSpec
    has no such key at all, rejected structurally before this ever runs).
    Same shape/validation posture as the 'index' entries above, plus a
    minimum-of-2-fields check: a single-column group is just `"unique":
    true` on that one field, already covered, and accepting it here too
    would be two spellings of the same thing with two different
    diff/rendering paths."""
    raw_groups = raw.get("unique_together", [])
    if not isinstance(raw_groups, list):
        raise SchemaError(f"{path}: 'unique_together' must be a list.")
    seen_keys: dict[str, int] = {}
    groups: list[dict] = []
    for i, ut in enumerate(raw_groups):
        key = ut.get("key")
        ut_fields = ut.get("fields")
        if not key or not isinstance(ut_fields, list) or len(ut_fields) < 2:
            raise SchemaError(
                f"{path}: each 'unique_together' entry needs a 'key' and a "
                f"'fields' list of at least 2 field names — a single field's "
                f'own "unique": true already covers the one-column case.'
            )
        _check_key(key, "unique_together", path)
        unknown = [f for f in ut_fields if f not in known_columns]
        if unknown:
            raise SchemaError(
                f"{path}: unique_together '{key}' references unknown field(s) {unknown}."
            )
        if len(set(ut_fields)) != len(ut_fields):
            raise SchemaError(
                f"{path}: unique_together '{key}' lists the same field more than once."
            )
        if key in seen_keys:
            raise SchemaError(
                f"{path}: unique_together key '{key}' used twice (entry #{seen_keys[key] + 1} "
                f"and #{i + 1})."
            )
        seen_keys[key] = i
        groups.append({"key": key, "fields": list(ut_fields)})
    return groups


def load_schema_file(path: Path, *, plugin: str) -> TableSchema:
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise SchemaError(f"{path}: not valid JSON ({exc}).") from exc
    if not isinstance(raw, dict):
        raise SchemaError(f"{path}: schema file must be a JSON object.")
    raw, layout = _split_layout(raw, path, is_patch=False)

    # Fast structural pre-check (pgdb.schema_spec) — a typo'd key, a wrong
    # JSON type, or an unknown field `type` name fails HERE with one clear
    # message, before any of the field-by-field parsing below even starts.
    # Business rules (unique field required, primary_key is UUID-only, ...)
    # are unaffected — those still run below, exactly as before.
    try:
        schema_spec.validate_schema_dict(raw)
    except CodecError as exc:
        raise SchemaError(f"{path}: {exc}") from exc

    system = bool(raw.get("system", False))
    audit = bool(raw.get("audit", False))
    child = bool(raw.get("child", False))
    table = slugify_table_name(path.stem, system=system)

    if system and child:
        raise SchemaError(f"{path}: 'system' and 'child' cannot both be true.")

    system_fields = (
        [] if system else (list(CHILD_SYSTEM_FIELDS) if child else list(NORMAL_SYSTEM_FIELDS))
    )
    known_system_columns = {sf.name for sf in system_fields}
    skipped: list[str] = []
    fields, indexes = _parse_fields_and_indexes(
        raw,
        path,
        table=table,
        known_system_columns=known_system_columns,
        reserved_names=known_system_columns,
        skipped=skipped,
    )
    unique_together = _parse_unique_together(
        raw, path, known_columns={f.name for f in fields} | known_system_columns
    )

    # Every normal (non-system, non-child) table must declare at least one
    # business unique field of its own — a single column, OR a declared
    # unique_together group (the natural key for the shape a single column
    # can't express, e.g. one attendance row per employee per day). The
    # auto-injected `id` doesn't count — it's a surrogate key for framework
    # use (FKs, soft-delete/_trash bookkeeping), never meant to double as a
    # table's real-world identity. System tables self-declare their own
    # structure entirely (including whatever they use as a key) and child
    # tables are identified by (parent, idx), not a key of their own — both
    # exempt.
    if not system and not child and not any(f.unique for f in fields) and not unique_together:
        raise SchemaError(
            f"{path}: table '{table}' declares no field with \"unique\": true "
            f"and no 'unique_together' group. Every normal table needs at "
            f"least one business-declared unique identity of its own — the "
            f"framework's auto-generated 'id' doesn't count. Mark whichever "
            f"field is this table's natural key (e.g. an employee_code, an "
            f'order number, a slug) as "unique": true, or declare a '
            f"'unique_together' group if the identity spans more than one field."
        )

    # A "system": true table gets no auto-injected id (system_fields is empty
    # above) — it must self-declare exactly one primary_key field, which pgdb.ddl
    # then renders with the same arc_uuid_generate_v7() default a normal table's
    # auto-injected id gets. Any other table already has its id auto-injected, so
    # a second, hand-declared one would just be a dead/conflicting column.
    pk_fields = [f for f in fields if f.primary_key]
    if system and len(pk_fields) != 1:
        raise SchemaError(
            f"{path}: system table '{table}' must declare exactly one field with "
            f'"primary_key": true (found {len(pk_fields)}) — a system table '
            f"self-declares its own key since no id is auto-injected for it."
        )
    if not system and pk_fields:
        raise SchemaError(
            f"{path}: table '{table}' declares \"primary_key\": true on field "
            f"'{pk_fields[0].name}', but only a \"system\": true table may do that "
            f"— this table already gets its 'id' auto-injected."
        )

    return TableSchema(
        table=table,
        plugin=plugin,
        source_path=path,
        system=system,
        audit=audit,
        child=child,
        fields=fields,
        indexes=indexes,
        system_fields=system_fields,
        unique_together=unique_together,
        warnings=_skipped_warnings(path, skipped),
        skipped_fields=tuple(skipped),
        layout=layout,
    )


def load_schemas_dir(schemas_dir: Path, *, plugin: str) -> list[TableSchema]:
    if not schemas_dir.exists():
        return []
    schemas = []
    for path in sorted(schemas_dir.glob("*.json")):
        schemas.append(load_schema_file(path, plugin=plugin))
    tables_seen: dict[str, Path] = {}
    for s in schemas:
        if s.table in tables_seen:
            raise SchemaError(
                f"plugin '{plugin}': schema files '{tables_seen[s.table]}' and "
                f"'{s.source_path}' both produce table name '{s.table}'."
            )
        tables_seen[s.table] = s.source_path
    return schemas


# ------------------------------------------------------------------------ #
# Patches — plugins/<plugin>/patches/<Table Name>.json. Same file shape as
# a schema minus "system"/"audit"/"child" (none apply — a patch never
# declares a new table, only adds fields to / modifies fields it already
# owns on one that exists). See pgdb.migrate for how these are diffed:
# ownership-scoped to this same plugin, skip-with-warning if the target
# table doesn't exist yet, and — unlike schemas — TABLE-typed (child-table)
# fields are rejected outright, since a patch can't create a table at all.
# ------------------------------------------------------------------------ #
def load_patch_file(path: Path, *, plugin: str) -> TableSchema:
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise SchemaError(f"{path}: not valid JSON ({exc}).") from exc
    if not isinstance(raw, dict):
        raise SchemaError(f"{path}: patch file must be a JSON object.")
    _split_layout(raw, path, is_patch=True)  # refuses breaks: a patch does not lay a table out

    try:
        schema_spec.validate_patch_dict(raw)
    except CodecError as exc:
        raise SchemaError(f"{path}: {exc}") from exc

    table = slugify_table_name(path.stem, system=True)  # permissive: a patch never creates a
    # table, only resolves to whatever a schema already created — see slugify_table_name's docstring
    skipped: list[str] = []
    fields, indexes = _parse_fields_and_indexes(
        raw,
        path,
        table=table,
        known_system_columns=set(),
        reserved_names=RESERVED_COLUMN_NAMES,
        is_patch=True,
        skipped=skipped,
    )
    # A TABLE field in a patch gives the patched table a child table. The child's
    # own schema ("child": true) belongs to THIS plugin; pgdb.migrate skips the
    # field, with a warning, while that schema or the patched table is missing.

    return TableSchema(
        table=table,
        plugin=plugin,
        source_path=path,
        system=False,
        audit=False,
        child=False,
        fields=fields,
        indexes=indexes,
        system_fields=[],
        is_patch=True,
        warnings=_skipped_warnings(path, skipped),
        skipped_fields=tuple(skipped),
    )


def load_patches_dir(patches_dir: Path, *, plugin: str) -> list[TableSchema]:
    if not patches_dir.exists():
        return []
    patches = []
    for path in sorted(patches_dir.glob("*.json")):
        patches.append(load_patch_file(path, plugin=plugin))
    tables_seen: dict[str, Path] = {}
    for p in patches:
        if p.table in tables_seen:
            raise SchemaError(
                f"plugin '{plugin}': patch files '{tables_seen[p.table]}' and "
                f"'{p.source_path}' both target table '{p.table}'."
            )
        tables_seen[p.table] = p.source_path
    return patches
