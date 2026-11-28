"""Expose a control operator glued to a following assignment, as bash splits it.

``shlex`` splits on whitespace only, so ``true;T=token`` arrives as the one token
``true;t=token``. It does not BEGIN with an assignment, so ``_split_glued_operators``
(assignment-first) leaves it whole and ``T=`` is never bound, while the spaced
``true; T=token`` exposes ``T=token`` as its own assignment-first token, which the
credential-mint resolver reads (``kirocrew $T`` -> ``kirocrew token``).
:func:`_pad_glued_assignment_separators` pads the glued separator so the glued line
tokenizes into the same assignment-first token the spaced line already produces, and
``_self_tokens`` calls it at the site that rewrites an unquoted newline the same way.
``_split_glued_operators`` and its quoted-target comment are left as they are.
"""

from __future__ import annotations

import contextvars
import re

from .shell_normalizer_walk import (
    _LOCAL_ASSIGN_RE,
    _SHELL_ASSIGN_RE,
    _fold_line_continuations,
    _is_computed_value,
    _iter_shell_chars,
    _matching_close_backtick,
    _matching_close_paren,
    _opens_comment,
)


def _token_value_mints_verb(tokens: "list[str]", idx: int) -> bool:
    """Reader (a) of the union: the mint read of the dequoted assignment at *idx*, bounded
    to its OWN value. The value of a computed assignment can span several dequoted tokens --
    ``shlex`` splits ``T=$(printf token)`` into ``T=$(printf`` and ``token)`` -- so the value
    is the assignment token plus the following tokens UP TO the one where the parens its
    substitution opened balance; then ``_value_mints_verb`` reads that value alone. This
    stays O(value) per assignment, so a glued chain of N computed assignments is O(N), unlike
    reading the whole ``tokens[idx:]`` suffix (O(N) per assignment, quadratic over the chain).

    The parens are counted on the DEQUOTED tokens, where a quote that hid a paren is already
    gone, so an unbalanced or overshooting count is AMBIGUOUS and fails CLOSED -- it REFUSES
    (binds the name to the verb) rather than guessing a boundary or reading the whole suffix.
    """
    from .shell_normalizer import _value_mints_verb  # local: that module imports this one

    match = _LOCAL_ASSIGN_RE.match(tokens[idx])
    value = match.group(2) if match else ""
    depth = value.count("(") - value.count(")")
    if depth < 0:
        return True  # more ``)`` than ``(`` already: the boundary is ambiguous -> fail closed
    acc = [value]
    j = idx + 1
    while depth > 0 and j < len(tokens):
        acc.append(tokens[j])
        depth += tokens[j].count("(") - tokens[j].count(")")
        if depth < 0:
            return True  # a ``)`` with no matching ``(``: ambiguous -> fail closed
        j += 1
    if depth > 0:
        return True  # the substitution's parens never balance: fail closed
    return _value_mints_verb(" ".join(acc))


_RAW_ASSIGN_HEAD_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=")


def _minting_names(command: str) -> "set[str]":
    """Names whose assignment VALUE, read on the RAW *command* text, computes the
    credential-minting verb (``T=$(printf <verb>); <name> $T`` computes the VERB, the
    spelling the program-name twin ``_protected_name_in_substitution`` does not cover).

    Walks the RAW command once with :func:`_iter_shell_chars` -- the module's quote- and
    escape-aware state machine. A value begins at a base-level ``NAME=`` found at a word
    start and runs to the next ACTIVE (unquoted, unescaped) whitespace or control operator;
    each ``$(...)`` / ``<(...)`` / ``>(...)`` / backtick in it is skipped whole with the
    shared backtick-aware matchers, so its interior whitespace does not end the value and its
    inner ``)`` does not either. Because the walk reads the RAW text, a quoted, escaped or
    single-quoted space before the substitution (``T=" $(printf <verb>)"``, ``T=\\ $(...)``,
    ``T=' $(...)'``) is NON-active and does not end the value early -- the defect of bounding
    the value on dequoted or joined text. Nothing here splits dequoted or joined text on
    whitespace.

    Every substitution in the raw value span is scanned by ``_mint_verb_in_text``; a
    substitution the reader cannot bound fails CLOSED (``skip_until`` runs to the end and the
    value, scanned to the end, is more text, never less). ONE walk per command, so a chain of
    N computed assignments is O(N), and a repeated value is one memoized read.
    """
    from .shell_normalizer import _mint_verb_in_text  # local: that module imports this one

    names: "set[str]" = set()
    n = len(command)
    skip_until = 0
    word_start = True
    pending: "tuple[str, int] | None" = None  # (name, value start) while inside a value

    def finish(end: int) -> None:
        nonlocal pending
        if pending is not None:
            name, value_start = pending
            value = command[value_start:end]
            if _is_computed_value(value) and _mint_verb_in_text(value):
                names.add(name)
            pending = None

    for step in _iter_shell_chars(command):
        off = step.offset
        if off < skip_until:
            continue
        if step.active and command.startswith(("$(", "<(", ">("), off):
            # ``$`` and ``(`` are not quote characters, so the state entering the ``(``
            # (``step.state``) is also the state just past it, which is what the matcher wants.
            close, proven = _matching_close_paren(command, off + 2, (step.state, step.ansi))
            skip_until, word_start = (close if proven else n), False
            continue
        if step.active and step.char == "`":
            close, proven = _matching_close_backtick(command, off + 1)
            skip_until, word_start = (close if proven else n), False
            continue
        if step.active and (step.char.isspace() or step.char in ";&|"):
            finish(off)
            word_start = True
            continue
        if word_start and step.active:
            match = _RAW_ASSIGN_HEAD_RE.match(command, off)
            if match:
                finish(off)  # a value cannot open while another is still open
                pending = (match.group(1), match.end())
        word_start = False
    finish(n)
    return names


# Seeded ALONGSIDE the as-written reading by ``_shell_payload_walk`` the same additive way
# ``_HEREDOC_RESET`` is. When set, ``_self_tokens`` pads a same-shell operator right-glued before
# an assignment, so a glued ``true;T=token; kirocrew $T`` tokenizes like its spaced twin. OFF by
# default, so the ordinary reading is byte-identical to origin/main: the padded frame only ADDS a
# denial, it never removes one a floor makes on the as-written frame.
_GLUE_PAD = contextvars.ContextVar("self_floor_glue_pad", default=False)

# Set by the git/tar self floor around its reads: that floor pairs its own lowered
# (assignment-resolved) and cased (as-written) walks frame for frame, and the padded
# frame resolves to a different frame sequence across the two, so it drops the padded
# frame. Every other floor keeps the union -- the as-written frame catches what the
# padded one would there (a real git/tar self-dial with a glued suffix still refuses).
_WALK_NO_GLUE = contextvars.ContextVar("walk_no_glue", default=False)

# Cheap, quote-blind prefilter: a run of ``;``/``&``/``|`` IMMEDIATELY followed by a
# ``NAME=`` or ``NAME+=`` prefix. When it does not match there is no glued-assignment
# shape and the parse below is skipped, so an ordinary command pays only one regex
# search. It may match a QUOTED, commented or nested separator (it cannot see those);
# the parse then runs and the scope checks leave such a separator alone, so a false
# positive costs a parse, never a wrong pad.
#
# The ``(?<![;&|])`` anchor binds the run to its FIRST separator: without it the greedy
# ``[;&|]+`` restarts at every offset of a long separator run and backtracks through the
# rest at each, which is quadratic (a 20 KB ``;`` run cost ~1.5 s inside the synchronous
# deny gate, and the per-frame pass multiplied it per nesting level). The anchor matches
# the SAME strings -- a run is still a run, only read once from its start -- asserted
# byte-for-byte against the pre-anchor pattern in ``test_security_shell_grammar.py``.
_GLUED_ASSIGN_PREFILTER = re.compile(r"(?<![;&|])[;&|]+[A-Za-z_][A-Za-z0-9_]*\+?=")

# The separators bash runs in the SAME shell, so a later ``$VAR`` sees the assignment:
# a ``;``-run, ``&&``, ``||`` and a bare ``&`` (background, but the next command runs in
# this shell). A pipe (``|`` / ``|&``) puts the assignment in a SUBSHELL whose binding the
# parent never sees, so it is excluded. (With ``shopt -s lastpipe`` set and job control
# off bash runs the last pipe stage in this shell -- a measured residual, left as on main.)
_SAME_SHELL_SEPARATORS = frozenset({"&&", "||", "&"})


def _is_same_shell_separator(sep: str) -> bool:
    return set(sep) == {";"} or sep in _SAME_SHELL_SEPARATORS


def _has_glued_assignment(command: str) -> bool:
    """True if *command* carries a glued separator-then-assignment shape worth a padded read.

    The quote-blind prefilter the walk uses to decide whether to seed the padded second
    reading at all, so a command with no such shape costs only the as-written reading.
    """
    return bool(_GLUED_ASSIGN_PREFILTER.search(command))


def _wants_glue_frame(text: str) -> bool:
    """True if a padded reading of *text* should be seeded ALONGSIDE the as-written one.

    Reads the FOLDED view the pad itself uses (:func:`_fold_line_continuations`), so a glued
    separator a shell exposes only after it removes a ``\\`` + newline (``true;`` + continuation
    + ``T=token``) is seen here too, not only a literally glued one. The walk also calls this on
    each DECODED child payload, so a glued mint that appears only after an ANSI-C ``$'\\x3b'`` or
    ``printf`` decode (``bash -c $'true\\x3bT=token; kirocrew $T'``) seeds its own padded frame.
    OFF under ``_WALK_NO_GLUE`` so the git/tar floor -- which pairs its own lowered/cased walks --
    keeps dropping every glue frame.
    """
    return not _WALK_NO_GLUE.get() and _has_glued_assignment(_fold_line_continuations(text))


def _queue_padded_child(pending, seen) -> None:
    """Seed a padded reading of the DECODED child payload the walk just appended (``pending[-1]``).

    The walk decodes a nested payload before descending but carries the PARENT's glue flag, so a
    glued mint that only appears AFTER the decode (``bash -c $'true\\x3bT=token; kirocrew $T'`` ->
    ``true;T=token; kirocrew $T``) is read whole by the as-written child. This adds the padded
    second reading for that child the same additive way the top-level seed does: only when the
    child is not already a glue frame and its folded text carries a glued assignment, and never
    under ``_WALK_NO_GLUE``. Keyed in *seen* on glue=True so it is walked once; the as-written
    child reading is untouched, so a floor loses no denial it makes on the as-written frame.
    """
    payload, plen, allow_join, reset, cased, cuts, rebuilds, glue = pending[-1]
    if glue or not _wants_glue_frame(payload):
        return
    most = (allow_join, cuts, rebuilds)
    key = (payload, reset, True)
    if seen.get(key) == most:
        return
    seen[key] = most
    pending.append((payload, plen, allow_join, reset, cased, cuts, rebuilds, True))


def _queue_top_glue_frame(pending, text_lower) -> None:
    """Seed the top-level padded reading ALONGSIDE the as-written one, when the folded text
    carries a glued assignment (literal or continuation-exposed). The nested decoded case is
    seeded per child by :func:`_queue_padded_child`; both are OFF under ``_WALK_NO_GLUE``."""
    if _wants_glue_frame(text_lower):
        pending.append(
            (text_lower, len(text_lower) + 1, True, False, None, True, float("inf"), True)
        )


def _substitution_depths(command: str, data: "list[bool]") -> "list[int]":
    """Nesting at each offset that a parent does NOT share a variable binding with.

    Counted: a command substitution (``$( )`` and a backtick), a process substitution
    (``<( )`` / ``>( )``) and an arithmetic expansion (``$(( ))`` -- its ``$(`` opens the
    count), each of which runs in a child whose assignment the enclosing command never
    sees. NOT counted: a plain ``( )`` subshell, because its own body both makes and uses
    the binding, exactly as a ``{ }`` brace group does -- so both stay at depth 0 and bind.
    A ``(`` is a substitution opener only when it follows ``$``, ``<`` or ``>``; a bare
    ``(`` is a subshell. A ``(`` inside a ``${...}`` parameter expansion is a LITERAL, and
    a paren that is quoted (not live), inside a ``#`` comment, or inside a here-document
    body (*data*) is never counted, so none of them shift a later separator's depth.
    """
    depths = [0] * (len(command) + 1)
    stack: list[str] = []  # one entry per open paren: "sub" (child) or "plain" (subshell)
    backtick = brace = 0
    in_comment = False
    prev = ""  # the previous LIVE character, to tell ``$(`` / ``<(`` / ``>(`` from a bare ``(``
    for step in _iter_shell_chars(command):
        off = step.offset
        live = step.active and not (off < len(data) and data[off])
        if in_comment:
            if live and step.char == "\n":
                in_comment = False
        elif live and step.char == "#" and _opens_comment(command, off):
            in_comment = True
        elif live and step.char == "{" and prev == "$":
            brace += 1
        elif live and step.char == "}" and brace:
            brace -= 1
        elif live and brace == 0:
            if step.char == "(":
                stack.append("sub" if prev in ("$", "<", ">") else "plain")
            elif step.char == ")":
                if stack:
                    stack.pop()
            elif step.char == "`":
                backtick ^= 1
        depth = sum(kind == "sub" for kind in stack) + backtick
        for k in range(len(step.text)):
            if off + k <= len(command):
                depths[off + k] = depth
        prev = step.char if live else ""
    return depths


def _pad_glued_assignment_separators(command: str) -> str:
    """Space-pad a same-shell operator, at a BINDING scope, right-glued before an assignment.

    ``read_commands`` parses *command* into the commands a shell would run, excluding a
    ``#`` comment tail and a here-document body (both DATA): a ``;`` inside ``# ...`` or a
    ``cat <<E`` body is never a separator here, so a benign command that merely contains
    or prints the text is left exactly as on main. A separator is padded only when:

    * its NEXT command BEGINS with an assignment (``NAME=`` or ``NAME+=``, via
      ``_SHELL_ASSIGN_RE``);
    * the separator is RIGHT-glued to that command (no whitespace between them) -- only
      right-gluing hides the assignment from shlex; what precedes the separator (a space,
      tab, a closing ``)`` or a word) is irrelevant, so ``true ;T=token`` and
      ``(true);T=token`` are padded, while the spaced ``true ; T=token`` is already split;
    * it is a same-shell operator (a ``;``-run, ``&&``, ``||`` or a bare ``&``); and
    * the assignment sits at a scope that BINDS where it is used (:func:`_substitution_depths`
      depth 0). The current shell, a ``{ }`` brace group and a plain ``( )`` subshell all
      bind -- a subshell's own body makes and uses the binding -- so a glued mint there is
      padded. A command substitution ``$( )`` / backtick, a process substitution
      ``<( )`` / ``>( )`` and an arithmetic ``$(( ))`` run in a child whose assignment the
      enclosing command never reads, so a separator there is left alone.

    The operator TEXT is kept (``&&`` stays ``&&``), matching the spaced command bash runs.
    """
    if not _GLUED_ASSIGN_PREFILTER.search(command):
        return command
    from .shell_commands import read_commands  # local: shell_commands imports this package

    commands = read_commands(command, nested=False, heredocs=True)
    data = [False] * len(command)
    for cmd in commands:
        for doc in cmd.heredocs:
            for off in range(doc.start, min(doc.end, len(command))):
                data[off] = True
    depths = _substitution_depths(command, data)
    edits: list[tuple[int, int, str]] = []
    for idx in range(1, len(commands)):
        prev, cur = commands[idx - 1], commands[idx]
        sep = prev.separator
        if not _is_same_shell_separator(sep) or not cur.steps:
            continue
        if not _SHELL_ASSIGN_RE.match("".join(step.text for step in cur.steps)):
            continue
        start = cur.steps[0].start
        if command[start - len(sep) : start] != sep:  # whitespace after the operator
            continue
        if depths[start] != 0:  # the assignment runs in a child the parent never reads
            continue
        edits.append((start - len(sep), start, " " + sep + " "))
    if not edits:
        return command
    out: list[str] = []
    last = 0
    for start, end, replacement in edits:
        out.append(command[last:start])
        out.append(replacement)
        last = end
    out.append(command[last:])
    return "".join(out)
