# Contributing

Thank you for helping. Bug reports, test footage ideas and sonar data with a clear licence are all
welcome.

## Set up
```sh
uv sync --extra dev --extra charts
.venv/bin/pytest
.venv/bin/ruff check .
```
The sonar network tests are skipped without PyTorch. Add `--extra train` to run them (about 6 GB).

## Send a change
1. For anything big, open an issue first.
2. Make a branch from `main`, with one change on it.
3. Add a test, and a line under "Unreleased" in `CHANGELOG.md`.
4. Open a pull request. The tests and lint must pass.

## Rules
- **Never add photos, sonar pictures, recordings or trained models.** Some have no licence, and they
  show real people.
- Never tune anything on `data/ready/test`.
- Compare methods at the same false-alarm rate. Write down bad results too, in `docs/results.md`.
- Never show "nothing seen" as "nobody is there".
- Folders: `lab` may use `live`, `live` may use `vision`, never the reverse. `data` stands alone.
- Keep the code simple, with lines up to 100 characters.

## Suggest a dataset
Open an issue with its link, its licence, the sonar or camera, and whether the people in it agreed.

## Make a release
1. Move the "Unreleased" notes in `CHANGELOG.md` under the new version and date.
2. Change the version in `src/hydrosearch/__init__.py`, `CITATION.cff` and `README.md`.
   `tests/test_version.py` checks that they agree.
3. Merge into `main`, then tag it:
   ```sh
   git switch main && git pull
   git tag -a v0.2.0 -m "HydroSearch 0.2.0"
   git push origin v0.2.0
   ```
GitHub then runs the tests, builds the package and publishes the release.
