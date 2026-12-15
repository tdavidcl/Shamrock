#!/usr/bin/env bash
# See action.yml next to this file for what this checks.
# Inputs (env): GH_REPO, RUN_ID, LABEL_PREFIX, NAME_REGEX, GH_TOKEN.
# Writes `tolerable` and `unacquired` to $GITHUB_OUTPUT.
# JOBS_JSON (optional, for local testing): read jobs from this file instead of
# the GitHub API (a JSON array of job objects as the API returns them).
set -euo pipefail
export GH_PAGER=cat

if [ -n "${JOBS_JSON:-}" ]; then
  jobs="$(cat "$JOBS_JSON")"
else
  # filter=latest: only the most recent attempt of each job (re-runs).
  # Page by hand: stop on a short page.
  pages="$(mktemp)"
  page=1
  while :; do
    resp="$(gh api "repos/$GH_REPO/actions/runs/$RUN_ID/jobs?filter=latest&per_page=100&page=$page")"
    printf '%s\n' "$resp" >>"$pages"
    [ "$(jq '.jobs | length' <<<"$resp")" -lt 100 ] && break
    page=$((page + 1))
  done
  jobs="$(jq -c -s 'map(.jobs) | add // []' "$pages")"
  rm -f "$pages"
fi

classified="$(jq -c --arg prefix "${LABEL_PREFIX:-macos}" --arg re "${NAME_REGEX:-}" '
  map(select(.status == "completed"))
  | map(select($re == "" or (.name | test($re))))
  | map(select(.conclusion != "success" and .conclusion != "skipped" and .conclusion != "neutral"))
  | map(. + {unacquired: (
        ((.steps // []) | length) == 0
        and ((.runner_id // 0) == 0)
        and ((.runner_name // "") == "")
        and any((.labels // [])[]; startswith($prefix))
      )})
  | {
      unacquired: map(select(.unacquired) | {name, conclusion, labels, url: .html_url}),
      real:       map(select(.unacquired | not) | {name, conclusion, url: .html_url})
    }
' <<<"$jobs")"

n_unacquired="$(jq '.unacquired | length' <<<"$classified")"
n_real="$(jq '.real | length' <<<"$classified")"

echo "Considered jobs: $(jq 'length' <<<"$jobs") listed, $n_real real failure(s), $n_unacquired unacquired job(s)."

if [ "$n_real" -gt 0 ]; then
  echo "Jobs that did not succeed (not explained by a missing runner):"
  jq -r '.real[] | "  - \(.name) [\(.conclusion)] \(.url)"' <<<"$classified"
fi

if [ "$n_unacquired" -gt 0 ]; then
  jq -r '.unacquired[] | "::warning title=Job never picked up by a runner::\(.name) (runs-on: \(.labels | join(","))) was not acquired by any runner and did not run; its tests were not executed."' <<<"$classified"
  {
    echo "### Jobs never picked up by a runner"
    echo
    echo "These jobs ran no code (no runner, no steps), so they are not counted as failures:"
    echo
    jq -r '.unacquired[] | "- [\(.name)](\(.url)) (runs-on: `\(.labels | join(","))`)"' <<<"$classified"
  } >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
fi

if [ "$n_real" -eq 0 ] && [ "$n_unacquired" -gt 0 ]; then
  tolerable=true
else
  tolerable=false
fi
echo "tolerable=$tolerable"

{
  echo "tolerable=$tolerable"
  echo "unacquired<<EOF"
  jq -r '.unacquired[].name' <<<"$classified"
  echo "EOF"
} >> "${GITHUB_OUTPUT:-/dev/null}"
