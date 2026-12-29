#!/bin/sh
# Starts HydroSearch. The first time, it also installs uv, which sets everything up.
cd "$(dirname "$0")" || exit 1
PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "First start: installing uv, the tool that sets everything up..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
echo "Starting. The first time can take several minutes..."
if ! uv run --frozen python -m hydrosearch.live.browser; then
  echo
  echo "It could not start. Check the internet connection and try again."
  echo "If it still fails, send a photo of this window."
  printf "Press Enter to close. "
  read -r _
fi
