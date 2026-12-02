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
import shlex

from .call_views import once_per_call
from .shell_normalizer_programs import _DATA_CONSUMER_PROGRAMS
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


def _suffix_mint_verb(tokens: "list[str]", idx: int) -> bool:
    """Main's original whole-suffix mint read, for a value the raw walk could not prove.

    An escaped value can hide the verb outside the bounded span, so the suffix is read
    the way main reads it: every ``$(...)`` / backtick body in the rest of the command.
    """
    from .shell_normalizer import _is_mint_verb  # local: that module imports this one
    from .shell_normalizer_walk import _substitution_bodies

    joined = " ".join(tokens[idx:])
    return any(
        any(_is_mint_verb(word) for word in body.split()) for body in _substitution_bodies(joined)
    )


def _token_value_mints_verb(
    tokens: "list[str]", idx: int, raw_clear: "frozenset[str] | set[str]" = frozenset()
) -> bool:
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

    When *raw_clear* holds the name, its RAW value span already parsed cleanly and did not
    mint (:func:`_raw_value_reads`), so the dequoted reading's ambiguity (a quote removed from
    around an apostrophe or a ``)``) is not evidence and does not refuse: the words this
    bounded reading finds are still scanned, but an ambiguous boundary or an unparseable
    dequoted value defers to the raw reading.
    """
    from .shell_normalizer import _value_mints_verb  # local: that module imports this one

    match = _LOCAL_ASSIGN_RE.match(tokens[idx])
    value = _double_quote_unescape(match.group(2) if match else "")
    lenient = match is not None and match.group(1) in raw_clear
    # Grow the joined text geometrically until the value's end is proven, so the read stays
    # O(value) per assignment (a glued chain of N assignments stays O(N)). The text is the
    # double-quote-unescaped view, because a payload frame hands the inner shell exactly
    # that text; an escaped ``\$(`` it runs is a live substitution here too.
    take = 4
    while True:
        stop = min(len(tokens), idx + 1 + take)
        joined = _double_quote_unescape(" ".join([value, *tokens[idx + 1 : stop]]))
        end = _dequoted_value_end(joined, len(value))
        if end is not None and (end < len(joined) or stop == len(tokens)):
            break
        if stop == len(tokens):
            return not lenient  # the value's end cannot be proven: fail closed
        take *= 2
    bounded = joined[:end]
    raw = _mint_verb_in_bounded_text(bounded)
    if raw is None and not lenient:
        return True  # a body's end is unproven: refuse, never under-read
    if raw:
        return True  # the body found on the token text mints (a quote hid its end)
    return _value_mints_verb(bounded, parse_check=not lenient)


def _double_quote_unescape(text: str) -> str:
    """*text* with the escapes a payload frame still carries after the outer double
    quote was removed: a backslash before a dollar, a backtick or a newline. A doubled
    backslash and a backslash-quote are left as they are, because the payload walk has
    already read those."""
    return re.sub(r"\\([$`\n])", r"\1", text)


def _dequoted_value_end(text: str, first: int) -> "int | None":
    """Where the value at the start of *text* ends: the first whitespace outside a
    substitution, each ``$(``/``<(``/``>(`` and backtick skipped whole with the shared
    grammar-aware matchers. None when a substitution's close is not proven in *text*.

    Whitespace in the first *first* characters (the assignment token's own value) was
    quoted -- ``shlex`` split the unquoted kind away -- so it is data, never the end."""
    pos, n = 0, len(text)
    while pos < n:
        if text.startswith(("$(", "<(", ">("), pos):
            close, proven = _matching_close_paren(text, pos + 2, (0, False))
        elif text[pos] == "`":
            close, proven = _matching_close_backtick(text, pos + 1)
        elif text[pos].isspace() and pos >= first:
            return pos
        else:
            pos += 1
            continue
        if not proven:
            return None
        pos = close
    return n


_RAW_ASSIGN_HEAD_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=")


def _quoted_heredoc_bodies_removed(value: str) -> str:
    """*value* with each quoted-delimiter here-document body blanked for a flat parse.

    A quoted tag (single-quoted, double-quoted or backslash-escaped, in the plain and
    ``<<-`` forms) makes the body data
    bash never expands, so an apostrophe or bracket in it must not fail the parse. An
    unquoted tag's body is left in place, because bash expands ``$(...)`` there. A body
    whose closing tag is not found is left in place, so the parse still fails closed.
    """
    if "<<" not in value:
        return value
    from .shell_commands import read_commands  # local: the reader imports this module

    spans: "list[tuple[int, int]]" = []
    for cmd in read_commands(value, heredocs=True):
        program = (
            cmd.argv[0].raw.rsplit("/", 1)[-1].removesuffix(".exe").lower() if cmd.argv else ""
        )
        # A data consumer (``cat``, ``tee``, ``grep``, ...) reads the body as DATA. A shell
        # or interpreter reads it as a SCRIPT (``bash <<'EOF'``, ``cat <<'EOF' | sh``), and
        # an unknown owner may too, so both keep the body and the caller fails closed.
        if program not in _DATA_CONSUMER_PROGRAMS or cmd.separator in ("|", "|&"):
            continue
        for doc in cmd.heredocs:
            if not doc.quoted or doc.arith_held:
                continue
            closing = value[doc.end : doc.tail].lstrip("\t ") if doc.tail >= 0 else ""
            if doc.tail < 0 or not closing:
                return value
            spans.append((doc.start, doc.end))
    if not spans:
        return value
    parts: "list[str]" = []
    pos = 0
    for start, end in sorted(spans):
        if start < pos:
            continue
        parts.append(value[pos:start])
        pos = end
    parts.append(value[pos:])
    return "".join(parts)


def _minting_names(command: str) -> "set[str]":
    """Names whose RAW assignment value computes the credential-minting verb: the first
    half of :func:`_raw_value_reads`."""
    return _raw_value_reads(command)[0]


def _raw_value_reads(command: str) -> "tuple[set[str], set[str], set[str]]":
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
    substitution the reader cannot bound fails CLOSED (the walk stops there and the
    value, scanned to the end, is more text, never less). ONE walk per command, so a chain of
    N computed assignments is O(N), and a repeated value is one memoized read.

    Returns ``(minting, clear)``. *clear* names every name whose every raw computed value
    span parsed (``shlex``) and did not mint, and that no value span left unbounded; reader
    (a) uses it to tell a dequoting artefact from a real ambiguity.
    """
    # A payload frame reaches the inner shell with its outer double-quote escapes already
    # removed (``\$`` -> ``$``, ``\"`` -> ``"`` ...), so the raw walk reads that same view;
    # an escaped opener it runs is a live one here too.
    command = _double_quote_unescape(command)
    names: "set[str]" = set()
    clear: "set[str]" = set()
    unclear: "set[str]" = set()
    # Each proven substitution body is walked the same way, so an assignment inside a
    # backtick or ``$( )`` body has a raw span too; nesting past the bound is not walked,
    # and a name seen only there is never cleared (the refuse direction).
    work: "list[tuple[str, int]]" = [(command, 0)]
    for text, depth in work:
        _walk_raw_values(text, depth, work, names, clear, unclear)
    return names, clear - unclear - names, unclear


def _walk_raw_values(
    command: str,
    depth: int,
    work: "list[tuple[str, int]]",
    names: "set[str]",
    clear: "set[str]",
    unclear: "set[str]",
) -> None:
    """One text's walk for :func:`_raw_value_reads`; queues each proven body on *work*."""
    from .shell_normalizer import _mint_verb_in_text  # local: that module imports this one
    from .shell_normalizer import _MINT_VALUE_MAX_DEPTH

    unbounded = False  # a substitution never closed: the last value runs to the end
    n = len(command)
    word_start = True
    pending: "tuple[str, int] | None" = None  # (name, value start) while inside a value

    def finish(end: int, at_separator: bool) -> None:
        """Read the open value. One ended by an ACTIVE separator, every substitution in it
        proven, has its quoting proved by the walk itself; any other value keeps the flat
        ``shlex`` parse check and fails closed on it."""
        nonlocal pending
        if pending is not None:
            name, value_start = pending
            value = command[value_start:end]
            # A ``\$(`` / ``\``` in the raw value is literal to this shell, but a payload
            # frame may read the backslash off; the dequoted reader then sees a live opener
            # this walk never proved, so the name is never cleared.
            if "\\$(" in value or "\\`" in value:
                unclear.add(name)
            proved = not unbounded and (at_separator or _raw_value_parses(value))
            if re.search(r"\\[$`]", value) or '\\"' in value or "\\\\" in value:
                # An escape this walk did not decode is LITERAL here, but a payload frame
                # may read it as live, and this walk may have ended the value at the
                # whitespace inside it. The dequoted reader decides; this one neither
                # convicts nor clears the name.
                unclear.add(name)
            elif _is_computed_value(value):
                minted = _mint_verb_in_bounded_text(value) if proved else None
                if minted is None:  # not proved, or a body in it has no proven end
                    proved = False
                    minted = _mint_verb_in_text(value)
                if minted:
                    names.add(name)
                elif proved:
                    clear.add(name)
                else:
                    unclear.add(name)
            pending = None

    # A here-document body is DATA to the shell grammar, so its newlines and quotes do
    # not end or open anything in this walk: the whole body (and its closing tag line)
    # is skipped as one span and stays inside the assignment value, where the mint scan
    # still reads its words. Spans are raw-text offsets, so they are found per text.
    spans: "list[tuple[int, int]]" = []
    if "<<" in command:
        from .shell_commands import read_commands  # local: the reader imports this module

        for cmd in read_commands(command, heredocs=True):
            for doc in cmd.heredocs:
                if doc.arith_held:
                    continue
                end = doc.tail if doc.tail >= 0 else doc.end
                if end > doc.start:
                    spans.append((doc.start, end))
        spans.sort()
    span_at = 0
    resume: "tuple[int, bool, int] | None" = (0, False, 0)
    while resume is not None:
        steps, resume = _iter_shell_chars(command, *resume), None
        for step in steps:
            off = step.offset
            while span_at < len(spans) and off >= spans[span_at][1]:
                span_at += 1
            if span_at < len(spans) and spans[span_at][0] <= off < spans[span_at][1]:
                continue
            closer: "tuple[int, bool] | None" = None
            # An opener is live unquoted and inside double quotes (bash expands ``"$( )"``).
            live = step.active or (step.state == 2 and step.text == step.char)
            escaped_opener = (
                len(step.text) == 2
                and step.text.startswith("\\")
                and command.startswith(("$(", "`"), off + 1)
            )
            if escaped_opener and depth < _MINT_VALUE_MAX_DEPTH:
                # A payload frame unescapes ``\$`` into a live opener it may run; the raw
                # spelling proves nothing about it, so it is never cleared, and the opener's
                # body is queued for the same read as a live one.
                unclear.update(name for name, _start in ([pending] if pending else ()))
                op = off + 1
                if command.startswith("$(", op):
                    closer, body_start = _matching_close_paren(command, op + 2, (0, False)), op + 2
                else:
                    closer, body_start = _matching_close_backtick(command, op + 1), op + 1
                if not closer[1]:
                    unbounded = True
                    break
                work.append((command[body_start : closer[0] - 1], depth + 1))
                # Resume past the closer as the live branch does: walking on into the body
                # here queued every nested opener from every enclosing level (2^n walks).
                # shortcut: each level re-reads the body it queues, so depth D costs O(D^2)
                # at most; the depth cap is 64, upgrade when a caller needs more.
                resume = (step.state, step.ansi, closer[0])
                break
            if live and command.startswith(("$(", "<(", ">("), off):
                # A substitution body starts its own quoting, even inside ``"..."``.
                closer, body_start = _matching_close_paren(command, off + 2, (0, False)), off + 2
            elif live and step.char == "`":
                closer, body_start = _matching_close_backtick(command, off + 1), off + 1
            if closer is not None:
                word_start = False
                if not closer[1]:
                    unbounded = True  # the value runs to the end: scanned whole, never less
                    break
                if depth < _MINT_VALUE_MAX_DEPTH:
                    work.append((command[body_start : closer[0] - 1], depth + 1))
                # Resume past the closer in the opener's own quote state, so a quote inside
                # the substitution body does not leak into the rest of the command.
                resume = (step.state, step.ansi, closer[0])
                break
            if step.active and (step.char.isspace() or step.char in ";&|"):
                finish(off, True)
                word_start = True
                continue
            if word_start and step.active:
                match = _RAW_ASSIGN_HEAD_RE.match(command, off)
                if match:
                    finish(off, False)  # a value cannot open while another is still open
                    pending = (match.group(1), match.end())
            word_start = False
    finish(n, False)


@once_per_call()
def _mint_verb_in_bounded_text(joined: str) -> "bool | None":
    """``_mint_verb_in_text`` for a raw value whose end and quoting the raw walk already
    proved. Its substitution bodies are found on the RAW value with the shared quote-aware
    closers, so a quote nested inside ``$( )`` cannot hide a body, and each body is read on
    its own; the words outside them are read without ``shlex``'s flat quote check, which is
    blind to quotes nested in ``$( )``. None when any body's end is not proven: the caller
    then reads the value flat, in the refuse direction."""
    from .shell_normalizer import _value_mints_verb  # local: that module imports this one

    bodies = _raw_value_bodies(joined)
    if bodies is None:
        return None
    if any(_value_mints_verb(body) for body in bodies):
        return True
    return _value_mints_verb(joined, parse_check=False)


def _raw_value_bodies(value: str) -> "list[str] | None":
    """The top-level ``$( )`` / ``<( )`` / ``>( )`` / backtick bodies of a RAW value, found
    the way :func:`_raw_value_reads` walks it (live unquoted or inside double quotes, each
    body starting its own quoting). None when a body's end is not proven."""
    bodies: "list[str]" = []
    resume: "tuple[int, bool, int] | None" = (0, False, 0)
    while resume is not None:
        steps, resume = _iter_shell_chars(value, *resume), None
        for step in steps:
            off = step.offset
            live = step.active or (step.state == 2 and step.text == step.char)
            if live and value.startswith(("$(", "<(", ">("), off):
                close, proven = _matching_close_paren(value, off + 2, (0, False))
                start, body_end = off + 2, close - 1
            elif live and step.char == "`":
                close, proven = _matching_close_backtick(value, off + 1)
                start, body_end = off + 1, close - 1
            else:
                continue
            if not proven:
                return None
            bodies.append(value[start:body_end])
            resume = (step.state, step.ansi, close)
            break
    return bodies


def _raw_value_parses(value: str) -> bool:
    """True if the RAW value span parses as the shell would read it (balanced quotes)."""
    from .shell_normalizer import _decode_shell_quoted_literals

    try:
        shlex.split(_decode_shell_quoted_literals(value), posix=True)
    except ValueError:
        return False
    return True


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
    backtick = brace = subs = 0  # subs: the "sub" entries on the stack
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
                subs += stack[-1] == "sub"
            elif step.char == ")":
                if stack:
                    subs -= stack.pop() == "sub"
            elif step.char == "`":
                backtick ^= 1
        depth = subs + backtick  # a running count: summing the stack is O(depth) per char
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
