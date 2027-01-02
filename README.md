# marmot-mind-2

Fresh rebuild of the original marmot-mind concept that drops the chat room and focuses on find tuning the minds.

## Quick start

```bash
./start.sh
```

The first run asks for a password (8 characters or more) and stores a scrypt hash in `~/.config/marmot-mind-2/auth.json` with mode `0600`. The server will not listen until that hash exists. There is no anonymous mode.

The first run also needs a container runtime (Docker by default). `./start.sh` builds the tool-sandbox image when it is missing. `MARMOT_SANDBOX=off ./start.sh` skips that and runs tools on the host. Details are in [Sandbox](#sandbox).

Open **http://127.0.0.1:5050/** and enter the password.

Change the password later:

```bash
./start.sh --set-password
```

The settings drawer can also change it after you enter the current password. Mind loops keep running when you log out.

| Flag / variable | Meaning | Default |
| --- | --- | --- |
| `--port` / `MARMOT_PORT` | Port | `5050` |
| `--host` / `MARMOT_HOST` | Bind address | `0.0.0.0` |
| `--config-dir` / `MARMOT_CONFIG_DIR` | Password hash directory | `~/.config/marmot-mind-2` |
| `--cert` / `MARMOT_TLS_CERT` | TLS certificate | off |
| `--key` / `MARMOT_TLS_KEY` | TLS private key | off |

`--cert` and `--key` must be passed together. The config directory, certificate, and key must sit **outside this repository**. The server refuses a path inside the repo.

- The left pane is your minds. Create one with **+**. Use the folder button to add a sidebar group, then drag a mind into it or pick a group from the mind’s settings. Deleting a group leaves its minds in place.
- The main pane is that mind’s chat. The composer takes text, images, and other files (attach, paste, or drop).
- **Mind inbox** (the envelope in the chat header) shows messages between minds. Those messages stay out of the human chat.
- **Settings** (the gear in the chat header) is that mind’s LLM mode, endpoint, context window, search key, automatic wake, mind-to-mind messaging, uptime, and what it has been doing.
- The gear at the bottom sets your name and the system-wide Auto LLM settings (routing mode and an ordered provider list) that Auto minds use live. Disable a provider to take it out of rotation without deleting its endpoint, model, or health URL. A new mind starts on Auto.

A mind does not think until it has an endpoint and a model and the loop is started. **Start** is in the header when the loop is off, and in settings.

Optional:

```bash
MARMOT_PORT=8080 ./start.sh
./start.sh --create alice \
  --llm-url http://127.0.0.1:8000/v1 \
  --llm-model your-model \
  --start-loop
```

Requires an OpenAI-compatible LLM (`/v1/chat/completions`) before a mind can think.

## How a mind thinks

One loop per mind:

1. The prompt is a normal transcript. Your messages are user turns, timestamped in this computer’s local timezone. The mind’s earlier replies are assistant turns.
2. Text the mind writes is delivered into the chat, including text written beside a tool call (posted immediately when the tool call arrives). The final assistant message with no tool call is delivered too, unless it only repeats that tool-call text. An empty final message sends nothing, unless `attach_file` queued a file for it.
3. `attach_file` adds an image or file to that final reply. `look_at_image` shows the mind a picture. `read_chat` and `search_chat` prefix each message with `#<id>` so the mind can page earlier messages with `before_id`. `ask_llm` is a one-shot completion for summarizing or rewriting text, including files in `/workspace`, without putting that raw input in the main chat. `list_minds`, `send_mind_message`, `read_mind_messages`, and `save_mind_file` are the separate mind-to-mind inbox. Each mind can set that messaging to all reachable minds, the same sidebar group only, or none.
4. `plan_next_wake` sets the next think (`delay_seconds`, or `at` in local time, from about 20 seconds up to a day). If it does not call that, the loop waits 5 minutes unless a previously planned wake is still ahead. Mind settings can turn that automatic wake off; the mind then waits for a message unless it scheduled a wake itself. A wake that has fired is cleared so the loop does not tick again immediately. A new message from you wakes it sooner. A message from another mind wakes it only when the next scheduled wake is more than 5 minutes away. If every Auto provider is unhealthy, the mind waits 30 seconds and doubles that wait on each consecutive miss, up to 10 minutes. With automatic wake off, a failed model call uses that same backoff.
5. On a scheduled wake with nothing new from you, the runtime adds one `[runtime]` line. That line is the clock, not a person. The mind can use tools and stay quiet.
6. Private notes (focus, goals, next steps, observations, memory pages) come back on the next loop. `run_terminal` is bash in that mind’s container, working directory `/workspace`. Large stdout or stderr is saved under `/workspace/terminal-output/`, and files there older than 7 days are removed. Cleanup does not follow a symlink in place of that folder.

Auto vs manual. A mind on **Auto** reads the system-wide provider list from the bottom gear settings on every loop, so one edit reaches all auto minds at once. The default routing mode tries providers in order and uses the first healthy one. **Manual** keeps the mind’s own copy; switching back restores it. The Brave search key is always per-mind.

State for each mind lives in `data/minds/{name}/` (the chat is in that mind’s `mind.db`). Defaults live in `data/settings.json`. Both are created on first run. Nothing is imported from marmot-mind.

Uptime is the time the loop has actually been running, including the wait between wakes. Settings shows this run and the total across starts.

## Security model

- The process will not listen until a password hash exists. There is no anonymous mode.
- The hash is scrypt (`N=16384`, `r=8`, `p=1`, `keylen=32`) in `auth.json`. The file is mode `0600`. The config directory is mode `0700`.
- Password checks use `hmac.compare_digest` on the derived keys. Python’s `hashlib.scrypt` is the only hash function.
- Five failed logins from one address start a backoff of 2s, 4s, 8s, … capped at 15 minutes. A locked-out attempt is rejected before the password is checked, including a correct password.
- A successful login sets `mm_session`: random, `HttpOnly`, `SameSite=Strict`, `Path=/`, 12-hour absolute expiry, and `Secure` when TLS is on. Sessions live in server memory only. Logout clears the session.
- State-changing requests must send an `Origin` whose host matches `Host` and whose scheme matches the server (http or https). `Referrer-Policy` is `same-origin` so the login form still sends that `Origin`.
- Logged-out requests get the login page. The app and every `/api/*` route, including chat polling, are refused.
- Responses send `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and CSP `frame-ancestors 'none'`. A stricter Content-Security-Policy is not set, because the UI is one HTML file with inline CSS and script.
- Mind loops, sandboxes, and chat data stay in the server process. Logging out does not stop a mind.
- If the server binds to a non-loopback address without TLS, startup prints a warning: the password and the session cookie cross the network in cleartext. For anything but a trusted LAN, pass `--cert` and `--key`.
- The password hash and any TLS certificate or key belong in `~/.config/marmot-mind-2/` (or a path you pass). They are not written into this repo or into `data/`. `.gitignore` also ignores `auth.json`, `session.json`, and common key and certificate names so a file dropped in the working tree is not committed by mistake.

Without TLS the cookie is not marked `Secure`. A self-signed certificate, kept in the config directory:

```bash
mkdir -p ~/.config/marmot-mind-2
openssl req -x509 -newkey rsa:2048 \
  -keyout ~/.config/marmot-mind-2/key.pem \
  -out ~/.config/marmot-mind-2/cert.pem \
  -days 825 -nodes \
  -subj "/CN=marmot-mind-2"
chmod 600 ~/.config/marmot-mind-2/key.pem ~/.config/marmot-mind-2/cert.pem
./start.sh \
  --cert ~/.config/marmot-mind-2/cert.pem \
  --key ~/.config/marmot-mind-2/key.pem
```

## Sandbox

Host-touching tools (`run_terminal`, the file reads inside `ask_llm`, and the file and URL reads inside `look_at_image`, `attach_file`, and `web_search`) run in a container, one per mind. The think loop, the LLM calls, Flask, and each mind’s `mind.db` stay on the host.

`./start.sh` checks that the container runtime is installed and the daemon is reachable, then builds `marmot-mind:sandbox` from `sandbox/Dockerfile` (`FROM fedora:latest`) when that image is not already local. A later start does not rebuild it.

To pick up a newer Fedora base:

```bash
./start.sh --rebuild-sandbox
```

`MARMOT_SANDBOX_REBUILD=1` does the same thing. The build runs with `--pull`. Existing mind containers keep the base they were created with until that container is recreated. Delete the mind (the app runs `rm -f` on its container) and create it again to use the new image. The app does not recreate a container that already exists.

The container runs as root so a mind can `dnf install -y` and `pip install` (PEP 668 is turned off). Packages land in the container’s writable layer and survive later tool calls and app restarts.

Create passes `--init`. The runtime init is PID 1 and reaps each exited tool process. `sleep infinity` only keeps the container running. A container created without `--init` leaves those processes as zombies under `sleep` until `--pids-limit` is full and every fork fails. `--init` is applied when the container is created.

Only `data/minds/<name>/workspace` is mounted, at `/workspace`. Chat uploads are stored in that folder at `workspace/uploads/` (`/workspace/uploads` in the container). The mind can read and change them with `run_terminal`, and the chat page reads the same files. `mind.db`, memory pages, and other minds are not visible inside. The container is created when the mind is created, started on the first tool that needs it if it is stopped, and left running between wakes. Deleting the mind runs `rm -f` on its container. If the container was removed outside the app, the next tool creates it again.

An existing mind that still has `data/minds/<name>/uploads/` is moved into `workspace/uploads/` the next time that mind is opened. Attachment rows in `mind.db` are updated to the new host path. Other text in that database that named the old directory is updated to `/workspace/uploads/<file>`. Doing this again changes nothing.

Docker is the default runtime. Podman works if it accepts the same commands: `MARMOT_SANDBOX_RUNTIME=podman`.

If the runtime is missing or the daemon is down, `./start.sh` prints how to start it (for Docker, `sudo systemctl enable --now docker`) and exits. It does not launch an app whose tools would all fail. Starting the process some other way still makes those tools return an error; they do not run on the host. For local development without a container:

```bash
MARMOT_SANDBOX=off ./start.sh
```

| Variable | Default | Effect |
|---|---|---|
| `MARMOT_SANDBOX` | `on` | `off` runs tools on the host and skips the image setup in `./start.sh` |
| `MARMOT_SANDBOX_REBUILD` | empty | `1` rebuilds the image with `--pull` before launch. Same as `--rebuild-sandbox` |
| `MARMOT_SANDBOX_RUNTIME` | `docker` | runtime binary (`podman` is the same commands) |
| `MARMOT_SANDBOX_IMAGE` | `marmot-mind:sandbox` | image tag |
| `MARMOT_SANDBOX_CPUS` | `1` | `--cpus` |
| `MARMOT_SANDBOX_MEMORY` | `1g` | `--memory` |
| `MARMOT_SANDBOX_PIDS` | `512` | `--pids-limit` |
| `MARMOT_SANDBOX_NETWORK` | empty | passed as `--network` when set; empty keeps the runtime’s default bridge |

`./start.sh` reads the runtime and the image from the same place as the app (`SandboxConfig.from_env` in `code/sandbox.py`), including `MARMOT_SANDBOX_RUNTIME` and `MARMOT_SANDBOX_IMAGE`.

`MARMOT_SANDBOX_NETWORK` is the hook for a network limit. Nothing sets it unless you do. Limits apply when the container is created. Remove the container (delete the mind) to pick up a new limit or a new image; a container that already exists is left as it is.

Chat tools that only touch this mind’s database and notes (`read_chat`, `search_chat`, `plan_next_wake`, focus, goals, memory pages, mind-to-mind mail, and the rest of that family) stay in the harness. They do not enter the container. Shared mind-mail files live under `data/shared/transfers/` on the host and are not mounted into any container.

## Tests

```bash
cd code && python3 -m unittest discover -s tests
```
