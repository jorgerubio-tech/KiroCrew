"""Cost pin for the glued-assignment-chain reading, split from
``test_denied_commands_security_cost.py`` to keep that file under the per-file cap. The
other cost pins and their rationale live there; this one holds the glue frame linear.
"""

from __future__ import annotations

from denied_commands_security_helpers import _interpreter_work, _linear_work

from kiro_crew.security import is_denied


class TestGluedAssignmentChainStaysLinear:
    """The padded glue frame stays LINEAR in a glued assignment chain's length.

    A glued chain ``true;A=$(echo x);B=$(echo x);...`` is split by the pad into one
    assignment token per link. A mint-verb scan of the whole remaining suffix at each
    computed assignment would be O(N^2) on the synchronous deny gate under its 25s
    watchdog, on text the agent chooses: one whole-suffix scan per link is 401, 801 and
    1181 scans at 400, 800 and 1180 links. Each assignment's mint scan instead reads only
    its OWN substitution, bounded grammar-awarely, so a mint buried in a long chain still
    refuses while the per-assignment cost stays flat and the whole frame stays linear in the
    chain's length.

    Measured is_denied on the fix host: a glued chain at 200 / 400 / 800 links runs
    0.16 / 0.23 / 0.46s (linear in links), far inside the 25s watchdog. Asserted
    structurally, not on a clock, for the reason the other linear pins give: a clock reads
    the host and the coverage runner, not the property.
    """

    @staticmethod
    def _chain(n: int) -> str:
        return ";".join(f"T{i}=$(echo x)" for i in range(n)) + ";true;A=1; echo hi"

    def test_one_assignment_mint_scan_is_linear_in_its_value(self):
        """``_minting_names`` reads each value's span on the RAW command and scans every
        substitution in it, so one assignment's cost grows linearly with the value -- both
        with the length of a single substitution AND with the NUMBER of substitutions
        concatenated in the value. Each substitution is bounded once; a regression that
        re-reads the whole command per opener, or re-parses the value per substitution, goes
        quadratic and breaks the ratio.

        Asserted structurally on the scan itself (``_interpreter_work``), not on a clock, for
        the reason the other linear pins give. Two dimensions at 1x / 4x / 16x:
        16 / 64 / 256 substitutions in one value, and a single 64 / 256 / 1024-word body.
        """
        from kiro_crew.security import shell_normalizer as sn

        def many_subs(mult: int) -> str:
            value = "".join(["$(echo x)"] * (16 * mult))  # benign: no mint, every one scanned
            return f"T={value}; kirocrew $T"

        def long_body(mult: int) -> str:
            body = " ".join(["x"] * (64 * mult))  # one benign substitution, scanned in full
            return f"T=$(echo {body}); kirocrew $T"

        sn._minting_names(many_subs(1))  # warm the compiled patterns off the measured path

        def work_of(build, mult: int) -> int:
            command = build(mult)
            out: "list[set[str]]" = []
            return _interpreter_work(lambda: out.append(sn._minting_names(command)))

        for build in (many_subs, long_body):
            w1, w4, w16 = work_of(build, 1), work_of(build, 4), work_of(build, 16)
            # Linear in the value (with headroom), nowhere near the ~256x of a quadratic scan.
            assert w16 < 32 * w1, (build.__name__, w1, w4, w16)
            assert w4 < 10 * w1, (build.__name__, w1, w4, w16)

    def test_the_whole_call_is_linear_in_chain_length(self):
        is_denied(self._chain(150))  # first-call work spent here
        sizes = (250, 500, 750)

        def work_of(n: int) -> int:
            command = self._chain(n)
            verdicts: "list[str | None]" = []
            work = _interpreter_work(lambda: verdicts.append(is_denied(command)))
            assert verdicts == [None], (n, verdicts)  # benign glued chain: ALLOW
            return work

        work = [work_of(n) for n in sizes]
        assert _linear_work(work), f"{work} instructions at sizes {sizes}"

    def test_a_mint_buried_in_a_long_glued_chain_is_still_denied(self):
        # The mint verb for a buried mint lives in that assignment's OWN substitution, so the
        # per-substitution scan still catches it after a long benign chain, including one
        # whose value is carried by an assignment BEFORE the first glued separator.
        chain = ";".join(f"T{i}=$(echo x)" for i in range(800))
        assert is_denied(chain + ";true;M=$(echo token); kirocrew $M") is not None
        assert is_denied("A=$(echo token); " + chain + ";true;M=$A; kirocrew $M") is not None

    def test_a_long_benign_kirocrew_call_with_a_computed_arg_is_allowed(self):
        # A whole-suffix scan would bind a benign computed value to a mint verb appearing
        # later on the same line, refusing a long benign ``kirocrew <sub> "$VAR"`` as a mint.
        # The per-substitution scan judges each computed value by its own substitution, so a
        # value the command never mints with stays itself: these are allowed however long the
        # line is.
        pad = " ".join(f"w{i}" for i in range(1400))
        rows = [
            f'true;REV=$(date +%s); MSG=$(cat id.txt); kirocrew chat -m "$MSG"; echo {pad}',
            f'true;A=$(cat a.txt); B=$(cat b.txt); kirocrew cron show "$B"; ls {pad}',
        ]
        for cmd in rows:
            assert is_denied(cmd) is None, cmd


class TestSubstitutionDepthsStaysLinear:
    """``_substitution_depths`` keeps a running count of open substitutions; summing the
    open-paren stack at every character made 20 KB of nested ``(`` O(n * depth)."""

    def test_nested_parens_are_linear_at_five_lengths(self):
        from kiro_crew.security import shell_normalizer_glue as glue

        def work_of(n: int) -> int:
            command = "$(" * n + "x;T=1" + ")" * n
            data = [False] * len(command)
            return _interpreter_work(lambda: glue._substitution_depths(command, data))

        work = [work_of(400 * k) for k in range(1, 6)]
        for i in range(3):
            assert _linear_work(work[i : i + 3]), work


class TestEscapedOpenerWalkStaysLinear:
    """The escaped-opener branch queues a body and resumes past its closer, so each byte is
    read once per level. Continuing into the body queued every nested opener from every
    enclosing level and stalled the gate at about 50 s for 92 characters."""

    @staticmethod
    def _cost(n: int, size: int = 4) -> None:
        body = "x" * size
        is_denied("T=$(true); echo " + "\\$(" * n + body + ")" * n)

    def test_deep_nesting_stays_under_the_cap_bound(self):
        # Not linear in depth: each level re-reads the body it queues, so the cost is
        # quadratic, and the 64-level cap bounds it. Asserted on interpreter work, not a clock.
        def work_of(n: int) -> int:
            body = "x" * 4
            command = "T=$(true); echo " + "\\$(" * n + body + ")" * n
            return _interpreter_work(lambda: is_denied(command))

        work_of(1)  # warm the first-call imports off the measured path
        for depth, bound in ((16, 5_000_000), (32, 15_000_000), (64, 55_000_000)):
            work = work_of(depth)
            assert work < bound, (depth, work)

    def test_body_length_is_linear_at_fixed_depth(self):
        def work_of(size: int) -> int:
            command = "T=$(true); echo " + "\\$(" * 8 + "x" * size + ")" * 8
            return _interpreter_work(lambda: is_denied(command))

        work_of(100)  # warm the first-call imports off the measured path
        work = [work_of(size) for size in (1000, 1500, 2000)]
        assert _linear_work(work), work
