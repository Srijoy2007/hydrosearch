# HydroSearch app

The driver's screen as a desktop app. It starts the Python person finder by itself, shows what it
sees, and lets a dive finish saving its files before it closes.

## Start it

From the project folder, once:

```
uv sync --locked --extra dev
cd app
npm ci
```

Then, inside `app`:

| Command                      | What it does                                                   |
| ---------------------------- | -------------------------------------------------------------- |
| `npm run dev`                | Opens the app. Screen changes appear as you save a file        |
| `npm run build && npm start` | Opens the finished version, as on the day                      |
| `npm run check`              | Formatting, lint, types, tests and build. GitHub runs the same |
| `npm run format`             | Fixes the formatting                                           |

**"The SUID sandbox helper binary was found, but is not configured correctly"** on Ubuntu: it wants
one file to belong to the system. Run this inside `app`, again after each `npm ci`:

```
sudo chown root:root node_modules/electron/dist/chrome-sandbox
sudo chmod 4755 node_modules/electron/dist/chrome-sandbox
```

## How it fits together

| Folder          | Job                                                              |
| --------------- | ---------------------------------------------------------------- |
| `src/main`      | The background process. Owns the window, starts and stops Python |
| `src/preload`   | The only door between the window and the background process      |
| `src/renderer`  | What you see: React and Tailwind                                 |
| `src/shared.ts` | The messages both sides agree on                                 |

The Python side is `src/hydrosearch/live/browser.py`, unchanged. Only this computer can reach it.
