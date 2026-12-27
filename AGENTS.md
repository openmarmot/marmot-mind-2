# AGENTS.md

Guidance for working on marmot-mind-2.

## What this is

One process. Each **mind** has its own private chat with the human. There is no shared room, no @mentions, and no tags. Minds can send each other private mail through a separate inbox. That mail never appears in the human chat.

The model is given a normal transcript. Text it writes is the chat reply, including a sentence sent beside a tool call. The final message with no tool calls is delivered too. A separate post tool was removed because it fought models trained on ordinary chat.

Minds still run on their own. `plan_next_wake` schedules the next tick. A human message wakes that mind sooner. A scheduled wake with nothing new is a single `[runtime]` user line, not stored in the chat.

## Key locations

| Path | What |
|------|------|
| `code/app.py` | Flask app: UI, settings, groups, per-mind chat API |
| `code/groups.py` | Sidebar groups in `data/settings.json` |
| `code/minds.py` | Loop threads, wake on a human message, uptime, auto/manual LLM resolution |
| `code/agent.py` | One think-loop tick |
| `code/transcript.py` | Timestamped transcript and the runtime wake line |
| `code/storage.py` | Per-mind SQLite, chat, uploads, memory pages |
| `code/attachments.py` | Image scaling and file saves |
| `code/clock.py` | UTC storage, host-local display |
| `code/context_budget.py` | Shrink a prompt to `max_context` |
| `code/tools/` | attach_file, look_at_image, read_chat, search_chat, terminal, ask_llm, web search, notes, memory, plan_next_wake, list_minds, send_mind_message, read_mind_messages, save_mind_file |
| `code/mind_mail.py` | Host-managed mind-to-mind transfers and inbox prompt text |
| `code/sandbox.py` | Per-mind container lifecycle, exec, and status |
| `sandbox/Dockerfile` | `fedora:latest` image `marmot-mind:sandbox` |
| `code/prompts/system_prompt.txt` | Mechanics only. No job, no room |
| `code/templates/index.html` | Sidebar of minds, chat, settings |
| `start.sh` | Create the venv if needed, ensure the sandbox image, and run the app |

## Running

```bash
./start.sh
./start.sh --rebuild-sandbox
./start.sh --create alice --start-loop \
  --llm-url http://HOST:8000/v1 --llm-model MODEL
```

Port: `MARMOT_PORT` or `--port` (default **5050**). Data dir: `data/` (override with `--data-dir`).

`./start.sh` reads the runtime and image from `code/sandbox.py` (`SandboxConfig.from_env`). It exits if that runtime is missing or the daemon is not reachable. It builds `marmot-mind:sandbox` when the image is missing, and does not rebuild it on later starts. `--rebuild-sandbox` or `MARMOT_SANDBOX_REBUILD=1` rebuilds with `--pull`. Existing mind containers keep their old base until they are recreated. `MARMOT_SANDBOX=off` skips the check and the build.

## Architecture

- **No login.** This is a local app. The human’s display name lives in `data/settings.json`.
- **Sidebar groups.** Groups are host UI only. `data/settings.json` holds an ordered `groups` list of `{id, name}` and a `mind_groups` map of lowercase username to group id. A missing or unknown id means ungrouped, so existing minds need no migration. `GET /api/minds` returns `groups` and each mind’s `group_id`. Create, rename, reorder, and delete groups with `/api/groups`. `POST /api/minds/<name>/group` with `group_id` or `null` moves a mind. Deleting a group never deletes its minds; they become ungrouped. Deleting a mind drops its assignment.
- **One chat per mind**, stored in `data/minds/{name}/mind.db`. Deleting a mind removes the chat, memory, and uploads. Mind-to-mind mail lives in `mind_messages` in that same database and is never written to `messages`.
- **Mind-to-mind mail.** `list_minds`, `send_mind_message`, `read_mind_messages`, and `save_mind_file` stay in the harness. Each mind has `mind_messaging_scope`: `all` (default), `group`, or `none`. Snapshots still expose `mind_messaging_enabled` as `scope != "none"`. A missing scope falls back to the old boolean: `False` is `none`, and `True` or unset is `all`. Mind A can see or message mind B only when both policies allow the pair. `none` on either side blocks it. If either side is `group`, both must share the same non-empty sidebar group; an ungrouped mind set to `group` cannot see or message anyone, and others cannot reach it. Two `all` minds can reach each other regardless of group. When the scope is `none`, that mind cannot list, send, or save mind mail, and other minds cannot see it or deliver to it. `group` still allows `save_mind_file` for mail already in the inbox. Moving a mind or deleting a group takes effect on the next list or send. Unread incoming mail is shown after the human chat, with sender, timestamp, `message_id`, `thread_id`, text, and attachment names and sizes, then marked read after a successful tick. Attachments are copied by the host into `data/shared/transfers/<transfer_id>/` as immutable files. The recipient pulls one into its own `/workspace` with `save_mind_file` (default `/workspace/inbox/<sender>/<file>`). One mind never writes into another mind's workspace, and containers do not share a writable mount. A deleted sender does not remove already-delivered mail or those transfer files.
- **Mind-mail wakes.** A human message still wakes a mind immediately. A mind message with `wake=true` wakes the recipient only when the loop is running, the mind is not already thinking, and the next scheduled wake is more than 300 seconds away. A sleep that ends within 5 minutes is left alone. Early mind-triggered wakes are rate-limited per pair and by consecutive mind wakes without a human message. The message is still delivered when the wake is skipped. The wake reason is `message from mind <sender>`.
- **Names** are 2–32 characters, letters, numbers, `_`, `-`. Uniqueness is case-insensitive.
- **Timestamps** are stored as UTC. The UI and the prompt show the host’s local timezone (from `TZ`, `/etc/localtime`, or `/etc/timezone`). Every human message in the prompt is stamped, and so is every earlier reply. The clock, uptime, wake reason, previous loop, and recent observations are a status message after the chat, so a tick that does not change the chat keeps the prefix. `GET /api/settings` includes `time_zone` so the page uses that same zone.
- **Images** (png/jpeg/gif/webp/bmp) are scaled to a 1024px long edge and saved as JPEG. Other files are stored as-is, up to 32MB. A message may have 8 attachments and at most 4 images. Files are saved in `data/minds/{name}/workspace/uploads/`. The prompt names each one as `/workspace/uploads/<file>` so `run_terminal` can read it. With `MARMOT_SANDBOX=off` the prompt names the host path instead.
- **New images** on an unseen human message are attached as vision content. Older ones stay as paths; `look_at_image` opens them.
- **The reply** includes text written beside a tool call. That text is posted when the tool call arrives. The final assistant message with no tool calls is posted too. Empty text sends nothing, unless `attach_file` queued a file for that final message. A final message that only repeats the tool-call text is skipped.
- **Tool errors and chat paging.** `execute_tool` returns JSON error strings on malformed JSON arguments or executor exceptions instead of raising, and `_apply_side_effects` is skipped on error so bad tool calls never wipe mind state or abort a tick. `read_chat` / `search_chat` prefix each message with `#<id>` so the mind can paginate with `before_id`.
- **`last_seen_message_id`** advances only after every model call in the tick succeeded. It covers messages that existed at the start, plus human messages appended before a later call. A human message that arrives while a call is in flight is inserted before the next call, with a `[runtime]` line telling the mind to keep its current work and answer before the loop ends. A message that arrives during the last call waits for the immediate follow-up tick. That leftover line is placed after the reply this tick already posted, so the follow-up still ends on it. A failed call does not advance `last_seen`.
- **LLM mode.** Each mind is `auto` or `manual` (config `llm_mode`). Auto reads `auto_llm_mode` and the ordered `auto_providers` list from `data/settings.json` live on every tick, so one edit reaches all auto minds; manual reads its own `mind.db` config. Each provider has `llm_base_url`, `llm_model`, optional `max_context`, and optional `health_check_url`. The default routing mode is `first_healthy`: a tick checks providers in order and uses the first healthy one. A blank health URL is unverified and still treated as available for routing. HTTP 2xx is healthy unless JSON says `warming` is true or `status` is a string outside ok/healthy/ready/up. If every configured provider is unhealthy, the tick fails with `llm_failed: no healthy auto provider` and `last_seen_message_id` stays put. `GET /api/minds` does not run health checks; `llm_ready` is true when at least one provider has an endpoint and a model. The settings drawer calls `GET /api/settings/providers/health` when it opens or when Check Health is clicked. Check Health shows Checking… on the button and badges, then a timestamped summary such as `Checked 08:09:12 — 2/2 healthy`. A provider with no health check URL shows an Unverified badge, and the summary counts it separately, for example `1 healthy, 1 unverified`. A legacy `settings.json` with top-level `llm_base_url` / `llm_model` / `max_context` and no `auto_providers` is treated as a one-item list. CLI flags `--llm-url`, `--llm-model`, and `--max-context` still update that first provider. New minds start on auto; an unset mode means manual. The Brave key is always per-mind and sits in its own Web Search group, separate from the Auto LLM settings and the Auto/Manual toggle. Snapshots expose `config.llm_mode` and `config.effective_llm`; `llm_ready` checks the effective values. In auto, the config API ignores LLM field edits. The UI keeps that mind’s saved manual endpoint, model, and context window in the inputs and only greys them out; a short read-only line shows the routing mode, provider count, and primary endpoint and model. Switching back to manual re-enables those same stored values. Settings auto-save: radios and toggles save immediately, text fields debounce and flush on blur or drawer close, and a small Saving / Saved / error line replaces the old Save button.
- **Missing `plan_next_wake`** waits 5 minutes, unless `next_wake_after` is still in the future. An early wake from a human or another mind then keeps that earlier plan, and the status line names the previously planned local time and reason. A failed tick with an unread human message retries in about 30 seconds. Delays are clamped to about 20 seconds through 24 hours.
- **Uptime** accumulates while the loop thread is running, including sleep between wakes. It is flushed at the end of each tick and on stop. The header shows the current run. Settings shows the total.
- **Memory** is markdown pages under `data/minds/{name}/memory/topics/`. `remember` / `read_memory` / `forget`. `MEMORY.md` is generated. The think-loop notes include each page in full, smallest first, up to 24k characters. A page that does not fit is title-only, never a cut first line. Human messages that have scrolled out of the 48-message transcript are kept in those notes, whole. `read_chat` on the latest page includes the oldest human message when that message is no longer on the page.
- **`run_terminal`** is bash in that mind’s container, cwd `/workspace` (the host directory `data/minds/{name}/workspace`). Plain stdout or stderr over 32k characters is spilled to a file there, with a short preview. JSON over 8k characters is saved beside it and the tool reply is a digest of the whole document, so a mind does not re-fetch the URL or parse it with a one-off script. This is deliberate.
- **`ask_llm`** is a one-shot completion with no tools, no chat history, and no mind-state changes. It uses the same LLM endpoint as the current tick: Auto mode calls the live resolver (`first_healthy`), and manual mode uses that mind’s provider. `file_paths` reads text files under `/workspace` (in the container when the sandbox is on) so a spilled terminal file or other large input stays out of the main transcript. Combined input is checked against the active `max_context`; oversized attached text is truncated with a note, and a prompt that cannot fit is an error. `max_tokens` is clamped. A completion over 32k characters is saved in the workspace with a short preview.
- **Sandbox.** One container per mind, `marmot-mind-<name>`, image `marmot-mind:sandbox` (`FROM fedora:latest`). It is created with the mind, removed with `rm -f` when the mind is deleted, and recreated only if it is missing. It is not recreated while it exists, so `dnf` and `pip` installs stay in the writable layer. It is left running across wakes; a tool starts it if it is stopped. The process inside is root. Created with `--init` so PID 1 reaps exited tool processes; `sleep infinity` only keeps the container up. Without that, zombies fill `--pids-limit` and every fork fails. Only `workspace/` is mounted, and chat uploads live in that mount at `/workspace/uploads`. The mind can read and change those files. `mind.db` and other minds are not mounted. `MARMOT_SANDBOX=off` runs host-touching tools on the host and is for development. If the runtime is down, those tools return an error and do not fall back to the host. `./start.sh` refuses to launch in that case, and builds the image when `marmot-mind:sandbox` is missing. `--rebuild-sandbox` rebuilds it with `--pull`; a container that already exists keeps its old base. `MARMOT_SANDBOX_NETWORK`, when set, is passed as `--network`; unset leaves the runtime’s default bridge. Resource defaults are 1 CPU, 1g RAM, 512 pids (`MARMOT_SANDBOX_CPUS`, `MARMOT_SANDBOX_MEMORY`, `MARMOT_SANDBOX_PIDS`). Runtime binary: `MARMOT_SANDBOX_RUNTIME` (default `docker`).
- **Which tools enter the container.** `run_terminal`, the file reads inside `ask_llm`, and the file and URL work inside `look_at_image`, `attach_file`, and `web_search`. `send_mind_message` reads attachment bytes through those same workspace/sandbox checks. `save_mind_file` writes into this mind's workspace only. `read_chat`, `search_chat`, `plan_next_wake`, focus, goals, observations, personality, memory pages, and the rest of mind mail stay in the harness. The `ask_llm` completion itself is a host LLM call. Uploads are workspace files, read in the container like any other path. A host path such as `mind.db` is not opened on the host.
- **Upload migration.** Opening a mind moves files from the old `data/minds/{name}/uploads/` directory into `workspace/uploads/`. It is safe to run again. Attachment paths in `mind.db` are rewritten to the new host path. Other text in that database, and memory pages, that named the old directory is rewritten to `/workspace/uploads/<file>`. A file that already exists at the new path with different bytes is left in the old directory and its references are not changed.
- **`max_context`** is optional. When set, older tool results are shortened and old tool rounds are dropped before chat messages, so a reply still fits. A think-loop reply asks for at most 32,768 tokens, and less when the prompt leaves less room than that. The request also gives back a fifth of the prompt estimate, because the server counts the rendered prompt higher than we do and rejects prompt plus `max_tokens` past its window. Think-loop requests do not send `temperature`.
- Minds with `loop_enabled` and an LLM configured resume on startup. After a short settle, an unread human message ticks immediately. Otherwise the mind waits out a future `next_wake_after`, ticks at once when that time is due, and ticks at once as a loop start when no wake time is set.

## UI

The page is one file, `code/templates/index.html`: plain CSS and one script. No build step and no framework.

The sidebar can group minds. With no groups, the list stays a flat set of rows. After a group exists, muted section headers sit above each group, and an Ungrouped section is a drop zone for moving a mind back out. **New group** is next to **+**. A group header can collapse, rename, reorder, or delete the group. Drag a mind row onto a group or onto Ungrouped. The row menu and the Group field in mind settings do the same move without dragging. Search still matches name and preview, and hides a group that has no matching minds.

Human messages are the light bubbles, aligned to the end of the thread. The mind’s messages are darker, with a border, aligned to the start. A run of messages from the same speaker shows the name once. Timestamps use the host zone from `GET /api/settings` (`time_zone`). The thread stays where the reader left it unless they are already near the bottom; “New messages” jumps down. Enter sends, Shift+Enter inserts a newline. Below 800px the window shows either the mind list or the open chat, and the settings drawer covers that pane while it is open.

The avatar dot (sidebar and chat header) is green while the loop is running and flashes while `thinking` is true. It turns blue when the loop is running, the mind is not thinking, and `next_wake_after` is still ahead — the same wake time the header already prints. A stopped loop draws no dot. Do not add a separate activity field for that.

Mind settings include a **Mind messaging** radio group: **All**, **Group only**, and **None**. Group only while the mind is ungrouped shows a short hint that it cannot reach other minds until it is placed in a group. The chat header has a **Mind inbox** button that opens a separate view of that mind's mind-to-mind mail and attachments. That view is outside the human chat stream.

## Tests

```bash
cd code && python3 -m unittest discover -s tests
```

No extra test dependencies. The app requirements are flask, requests, and pillow.
