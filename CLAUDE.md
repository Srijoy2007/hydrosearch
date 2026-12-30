# HydroSearch

Read `docs/context.md` and `docs/plan.md` before working. They hold the goal, limits and next step.

## How we work
- One file at a time: write it, run everything, explain it, get approval, then start the next.
- The user is learning and must be able to explain every line. Prefer simple code, and explain why.
- Record each choice in `docs/decisions.md` and each measured score in `docs/results.md`.

## Commands
- Tests: `.venv/bin/pytest`. Lint: `.venv/bin/ruff check .`
- App: inside `app`, `npm run dev` to open it and `npm run check` before each commit.
- Folders: `lab` may use `live`, `live` may use `vision`, never the reverse. `data` stands alone.
- Work on a branch per plan step. Add notes under "Unreleased" in `CHANGELOG.md`.

## Rules
- Never tune on `data/ready/test`. It is for final scores only.
- Never publish or commit the drowning photos, or release a model trained on them. No licence.
- Cleaning may only adjust what the camera recorded. No generated detail.
- Cleaning must never remove a detection made on the raw photo.
- Never show "nothing seen" as "nobody is there".
- Compare methods at the same false-alarm rate, not the same score threshold.
- `data` is a link shared with `../agradut-vision`. `prepare` replaces `data/ready` for both.

## Style
- Lines up to 100 characters. Photos are uint8, blue-green-red.
- Boxes: `index.jsonl` uses [left, top, right, bottom] from 0 to 1. Code uses [x, y, w, h, score]
  in pixels.
