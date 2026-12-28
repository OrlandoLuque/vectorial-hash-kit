#!/usr/bin/env bash
# Refuse to let private terms, or private files, reach a commit.
#
# Context: one strand of applied work on this kit is under NDA-style
# confidentiality. The kit is public; that strand is described publicly only in
# generic terms, and its notes live in files excluded from git. Until now the
# guard was "remember to grep before every commit", which is the kind of
# safeguard that fails on the day somebody is in a hurry.
#
# WHAT IS AND IS NOT HERE: this script is generic and carries NO private terms.
# The term list lives in .git/info/private-patterns.txt, because git cannot
# commit anything under .git/ -- a scanner that carries its own secret and then
# gets committed publishes the thing it protects.
#
# DELIBERATELY NOT IN CI: CI runs after the push, and by then a leak is already
# public. This check is worth exactly what it catches BEFORE the push, so it
# runs as a pre-commit hook and by hand. Putting it in CI would be theatre.
#
#   scripts/check-private.sh             # scan the whole tracked tree
#   scripts/check-private.sh --staged    # scan what is staged (the hook)
#   scripts/check-private.sh --bless     # re-record the tier2 baseline
#   scripts/check-private.sh --self-test  # prove the matcher still fires
#
# Exit 0 clean, 1 on a finding, 2 if the checker itself cannot run. The last
# one matters: a check that cannot fail looks exactly like one that is passing
# (MEASURING.md S12, and check-web-fresh.sh's dead arm, which could not fire
# for weeks).
set -u

cd "$(git rev-parse --show-toplevel)" || exit 2
GITDIR="$(git rev-parse --git-dir)"
PATTERNS="$GITDIR/info/private-patterns.txt"
BASELINE="$GITDIR/info/private-baseline.txt"
MODE="tracked"; BLESS=0; SELFTEST=0; MSGFILE=""

for a in "$@"; do case "$a" in
  --staged)    MODE="staged" ;;
  --tracked)   MODE="tracked" ;;
  --bless)     BLESS=1 ;;
  --self-test) SELFTEST=1 ;;
  --msg)       MODE="msg" ;;
  -h|--help)   sed -n '2,24p' "$0"; exit 0 ;;
  -*) echo "check-private: unknown option '$a'" >&2; exit 2 ;;
  *)  MSGFILE="$a" ;;   # git hands the hook a RELATIVE path (.git/COMMIT_EDITMSG)
esac; done

die() { echo "check-private: CANNOT RUN -- $1" >&2; exit 2; }
[ -f "$PATTERNS" ] || die "no term list at $PATTERNS.
  This is a fail-closed stop, not a pass. A fresh clone has no term list, so
  the checker refuses to pretend the tree is clean. Recreate it (see the
  header of this script) or, if you have no private strand to protect in this
  clone, skip the hook deliberately with: git commit --no-verify"

# Read one [section] out of the term list.
section() {
  awk -v want="[$1]" '
    /^\[.*\]$/ { cur = $0; next }
    /^[[:space:]]*(#|$)/ { next }
    cur == want { print }
  ' "$PATTERNS"
}
join_re() { paste -sd'|' - ; }

TIER1="$(section tier1 | join_re)"
TIER2="$(section tier2 | join_re)"
CANARY="$(section canary | head -1)"

[ -n "$TIER1" ]  || die "the tier1 term list is empty -- nothing would ever fail"
[ -n "$CANARY" ] || die "the term list has no [canary] line, so the matcher is unverifiable"

# --- Check 0: the matcher can still fire. Run the canary through the SAME
# code path used for real content, so this proves the matcher, not a copy of
# it. Without this the script degrades silently into a no-op.
if ! printf '%s\n' "$CANARY" | grep -qiE "$TIER1"; then
  die "the [canary] line does not match tier1 -- THE CHECKER IS DEAD.
  Every scan below would report clean no matter what the tree contains."
fi
if [ "$SELFTEST" = 1 ]; then
  echo "check-private: self-test OK -- canary trips tier1 ($(section tier1 | wc -l) patterns, $(section tier2 | wc -l) tier2)"
  exit 0
fi

# --- Mode 'msg': scan a commit message. tier1 ONLY, deliberately -- a message
# is new prose every time, so a blessed-baseline ratchet is meaningless for it,
# while tier1 is zero-tolerance and unambiguous.
if [ "$MODE" = "msg" ]; then
  [ -n "$MSGFILE" ] && [ -f "$MSGFILE" ] || die "--msg needs a readable message file"
  MH="$(grep -nIiE "$TIER1" "$MSGFILE" 2>/dev/null || true)"
  if [ -n "$MH" ]; then
    echo "BLOCKED -- a tier1 private term appears in the COMMIT MESSAGE:" >&2
    printf '%s\n' "$MH" >&2
    exit 1
  fi
  echo "check-private: commit message clean"
  exit 0
fi

# --- What are we scanning?
if [ "$MODE" = "staged" ]; then
  mapfile -t FILES < <(git diff --cached --name-only --diff-filter=ACMR)
  content_of() { git show ":$1" 2>/dev/null; }
else
  mapfile -t FILES < <(git ls-files)
  content_of() { cat "$1" 2>/dev/null; }
fi

FAIL=0
scan() { # scan <regex> ; emits "path:line:text"
  local re="$1" f
  for f in "${FILES[@]}"; do
    [ -n "$f" ] || continue
    content_of "$f" | grep -nIiE "$re" 2>/dev/null | sed "s|^|$f:|"
  done
}

# --- Check 1: tier1 in file CONTENTS. Zero tolerance.
HITS="$(scan "$TIER1")"
if [ -n "$HITS" ]; then
  echo "BLOCKED -- a tier1 private term appears in $MODE content:" >&2
  printf '%s\n' "$HITS" >&2
  FAIL=1
fi

# --- Check 2: tier1 in PATHS. A file called <term>_notes.md leaks in its name
# alone, and no amount of content scanning sees it.
PHITS="$(printf '%s\n' "${FILES[@]}" | grep -iE "$TIER1" || true)"
if [ -n "$PHITS" ]; then
  echo "BLOCKED -- a tier1 private term appears in a $MODE PATH:" >&2
  printf '%s\n' "$PHITS" >&2
  FAIL=1
fi

# --- Check 3: tier2, as a ratchet. These terms name real algorithms and
# ordinary English that this repo's own docs already use, so the clean state is
# NOT empty and a blanket deny would get this whole script switched off. Bless
# what exists, fail on anything new. (This comment deliberately does not spell
# the words out: the script stays term-free, which is the whole design -- and
# an earlier draft of it tripped its own tier2 check for exactly that reason.)
if [ -n "$TIER2" ]; then
  T2="$(scan "$TIER2" | sed 's/^\([^:]*\):[0-9]*:[[:space:]]*/\1\t/' | sort -u)"
  if [ "$BLESS" = 1 ]; then
    printf '%s\n' "$T2" > "$BASELINE"
    echo "check-private: blessed $(printf '%s\n' "$T2" | grep -c . ) tier2 occurrence(s) into $BASELINE"
    exit 0
  fi
  [ -f "$BASELINE" ] || : > "$BASELINE"
  NEW="$(printf '%s\n' "$T2" | grep -c . >/dev/null; printf '%s\n' "$T2" | grep -Fxv -f "$BASELINE" || true)"
  if [ -n "$NEW" ]; then
    echo "BLOCKED -- NEW occurrence of a tier2 term (legitimate elsewhere in this repo," >&2
    echo "  so check it by eye). If it is innocent: scripts/check-private.sh --bless" >&2
    printf '%s\n' "$NEW" | sed 's/^/  /' >&2
    FAIL=1
  fi
fi

# --- Check 4: the excluded private files must still be UNTRACKED. .git/info/
# exclude does nothing for a file that was already tracked, so exclusion alone
# is not evidence of anything.
while IFS= read -r line; do
  case "$line" in ''|'#'*) continue ;; esac
  case "$line" in *'*'*) continue ;; esac   # globs, not single paths
  p="${line#/}"
  if git ls-files --error-unmatch "$p" >/dev/null 2>&1; then
    echo "BLOCKED -- '$p' is listed as local-only in $GITDIR/info/exclude but IS TRACKED" >&2
    FAIL=1
  fi
done < "$GITDIR/info/exclude"

if [ "$FAIL" = 0 ]; then
  echo "check-private: clean ($MODE: ${#FILES[@]} files, $(section tier1 | wc -l) tier1 + $(section tier2 | wc -l) tier2 patterns, canary verified)"
fi
exit "$FAIL"
