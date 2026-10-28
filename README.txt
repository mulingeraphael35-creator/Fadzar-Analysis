MatchIQ Jackpot Dashboard Update
================================

This update adds a dedicated Jackpot Analysis view. Enter 15 or 17 fixtures in one textarea, one fixture per line, as:
  Home Team, Away Team
or
  Home Team vs Away Team

The dashboard sends the fixtures together to the existing POST /api/analyse endpoint using its existing `fixtures` array support. The backend is not changed.

Included:
- app.js: batch request, per-fixture predictions, draw probability/risk, whole-slate summary, uncertainty and outcome-mix signals.
- index.html: Jackpot Analysis navigation/view and responsive styling.
- app.js.before-jackpot and index.html.before-jackpot: original inspected snapshots for rollback.
- app.py.reference-unchanged: reference copy only; do not replace your local backend with this unless you specifically need to compare it.

Important:
- This is based on available project snapshots; compare with your current local frontend files before replacing.
- The current backend endpoint supports a `fixtures` list (up to 30) and returns one result per fixture.
- The slate-level summaries are descriptive. They do not prove outcomes are statistically connected. Genuine correlation analysis requires historical jackpot slates with final outcomes and out-of-sample validation.
- Draw signal thresholds are display-only: below 20% lower, 20–<30% moderate, 30%+ elevated; these thresholds are not independently calibrated.
- The average draw probability excludes fixtures where no valid draw probability is returned.
- Syntax checks should be run before local replacement; browser/API integration still needs testing against the user's local backend and dataset.
