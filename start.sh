#!/bin/bash
set -e

# Marmot Mind — one process, one chat per mind.
#   ./start.sh
#   ./start.sh --port 5050
#   ./start.sh --rebuild-sandbox
#   ./start.sh --create alice --llm-url http://127.0.0.1:8000/v1 --llm-model my-model --start-loop
#   ./start.sh --set-password
#
# Runtime and image come from code/sandbox.py (SandboxConfig.from_env).
# MARMOT_SANDBOX=off skips the runtime check and the image build.
# --rebuild-sandbox and MARMOT_SANDBOX_REBUILD=1 rebuild the image with --pull.
# The password hash lives in ~/.config/marmot-mind-2 (or --config-dir / MARMOT_CONFIG_DIR).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

REBUILD_SANDBOX=0
SET_PASSWORD=0
CONFIG_DIR="${MARMOT_CONFIG_DIR:-$HOME/.config/marmot-mind-2}"
APP_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --rebuild-sandbox)
            REBUILD_SANDBOX=1
            shift
            ;;
        --set-password)
            SET_PASSWORD=1
            shift
            ;;
        --config-dir)
            if [ $# -lt 2 ]; then
                log "--config-dir needs a path."
                exit 2
            fi
            CONFIG_DIR="$2"
            shift 2
            ;;
        --config-dir=*)
            CONFIG_DIR="${1#*=}"
            shift
            ;;
        *)
            APP_ARGS+=("$1")
            shift
            ;;
    esac
done

case "$CONFIG_DIR" in
    "~") CONFIG_DIR="$HOME" ;;
    "~/"*) CONFIG_DIR="$HOME/${CONFIG_DIR#~/}" ;;
esac
case "$CONFIG_DIR" in
    /*) ;;
    *) CONFIG_DIR="$SCRIPT_DIR/$CONFIG_DIR" ;;
esac

rebuild_flag=$(printf '%s' "${MARMOT_SANDBOX_REBUILD:-}" | tr '[:upper:]' '[:lower:]')
case "$rebuild_flag" in
    1|true|yes|on)
        REBUILD_SANDBOX=1
        ;;
esac

# Three lines: enabled (1 or 0), runtime binary, image name.
# SandboxConfig.from_env in code/sandbox.py is the only copy of those values.
read_sandbox_settings() {
    python3 -c '
import sys
sys.path.insert(0, "code")
from sandbox import SandboxConfig
cfg = SandboxConfig.from_env()
sys.stdout.write(("1" if cfg.enabled else "0") + "\n")
sys.stdout.write(cfg.runtime.replace("\n", "") + "\n")
sys.stdout.write(cfg.image.replace("\n", "") + "\n")
'
}

host_tools_hint() {
    cat <<'EOF'
To run tools on the host instead (local development):
  MARMOT_SANDBOX=off ./start.sh
EOF
}

runtime_info_ok() {
    local runtime="$1"
    local errfile="$2"
    if command -v timeout >/dev/null 2>&1; then
        timeout 20 "$runtime" info >/dev/null 2>"$errfile"
    else
        "$runtime" info >/dev/null 2>"$errfile"
    fi
}

build_sandbox_image() {
    local runtime="$1"
    local image="$2"
    local pull="$3"
    local -a args
    # Do not pass --progress. The legacy builder (no buildx) rejects that
    # flag, and both builders already print each step. BUILDKIT_PROGRESS
    # keeps BuildKit on plain text when stdout is a terminal.
    args=(build -t "$image" -f sandbox/Dockerfile sandbox)
    if [ "$pull" = "1" ]; then
        args=(build --pull -t "$image" -f sandbox/Dockerfile sandbox)
    fi
    BUILDKIT_PROGRESS=plain "$runtime" "${args[@]}"
}

ensure_sandbox() {
    local settings enabled runtime image runtime_err

    settings="$(read_sandbox_settings)" || {
        log "Could not read sandbox settings from code/sandbox.py."
        exit 1
    }
    {
        IFS= read -r enabled
        IFS= read -r runtime
        IFS= read -r image
    } <<< "$settings"

    if [ -z "${enabled:-}" ] || [ -z "${runtime:-}" ] || [ -z "${image:-}" ]; then
        log "Could not read sandbox settings from code/sandbox.py."
        exit 1
    fi

    if [ "$enabled" != "1" ]; then
        log "Sandbox is off (MARMOT_SANDBOX). Not checking the runtime or the image."
        if [ "$REBUILD_SANDBOX" = "1" ]; then
            log "Not rebuilding the image while the sandbox is off."
        fi
        return 0
    fi

    if ! command -v "$runtime" >/dev/null 2>&1; then
        log "Container runtime '$runtime' is not installed. Mind tools run in a container, so this start stops here."
        if [ "$runtime" = "docker" ]; then
            cat <<'EOF'
Install Docker, then start the daemon:
  sudo systemctl enable --now docker
Podman accepts the same commands:
  MARMOT_SANDBOX_RUNTIME=podman ./start.sh
EOF
        else
            cat <<EOF
Install '$runtime' and make sure '$runtime info' works, then run ./start.sh again.
Docker is the default when MARMOT_SANDBOX_RUNTIME is unset.
EOF
        fi
        host_tools_hint
        exit 1
    fi

    runtime_err=$(mktemp)
    if ! runtime_info_ok "$runtime" "$runtime_err"; then
        log "Container runtime '$runtime' is installed, but the daemon is not reachable."
        if [ -s "$runtime_err" ]; then
            cat "$runtime_err"
        fi
        rm -f "$runtime_err"
        if [ "$runtime" = "docker" ]; then
            cat <<'EOF'
Start Docker and enable it on boot:
  sudo systemctl enable --now docker
If Docker is already running, this user may not be allowed to use the socket.
Add the user to the docker group, then open a new login:
  sudo usermod -aG docker "$USER"
EOF
        else
            cat <<EOF
'$runtime info' failed, so containers cannot be started.
Fix the error above, then run ./start.sh again.
EOF
        fi
        host_tools_hint
        exit 1
    fi
    rm -f "$runtime_err"

    if [ ! -f sandbox/Dockerfile ]; then
        log "Sandbox Dockerfile is missing (sandbox/Dockerfile)."
        exit 1
    fi

    if [ "$REBUILD_SANDBOX" = "1" ]; then
        log "Rebuilding $image from sandbox/Dockerfile (--pull)..."
        build_sandbox_image "$runtime" "$image" 1
        log "Rebuilt $image."
        log "Existing mind containers keep their old base until they are recreated."
        log "Delete the mind, or remove its container, to pick up this image."
        return 0
    fi

    if "$runtime" image inspect "$image" >/dev/null 2>&1; then
        log "Sandbox image $image is already present."
        return 0
    fi

    log "Sandbox image $image is missing. Building it from sandbox/Dockerfile..."
    build_sandbox_image "$runtime" "$image" 0
    log "Built $image."
}

setup_password() {
    if [ ! -t 0 ]; then
        log "Password setup needs an interactive terminal. Run ./start.sh from a shell."
        exit 1
    fi
    log "The password hash is stored in ${CONFIG_DIR} (mode 0600), not in the repo."
    local pass pass2
    while true; do
        read -r -s -p "Password (min 8 characters): " pass
        echo
        read -r -s -p "Confirm password: " pass2
        echo
        if [ "$pass" != "$pass2" ]; then
            log "Passwords do not match."
            continue
        fi
        if [ "${#pass}" -lt 8 ]; then
            log "Use at least 8 characters."
            continue
        fi
        break
    done
    printf '%s' "$pass" | python3 app.py --set-password-stdin --config-dir "$CONFIG_DIR"
    unset pass pass2
}

if [ "$SET_PASSWORD" = "1" ]; then
    if [ ! -d "venv" ]; then
        log "Creating Python venv..."
        python3 -m venv venv
    fi
    # shellcheck disable=SC1091
    source venv/bin/activate
    pip install --upgrade pip -q
    pip install -r code/requirements.txt -q
    cd code
    setup_password
    log "Password updated."
    exit 0
fi

log "🐹 Starting Marmot Mind..."
ensure_sandbox

if [ ! -d "venv" ]; then
    log "Creating Python venv..."
    python3 -m venv venv
fi

# shellcheck disable=SC1091
source venv/bin/activate
pip install --upgrade pip -q
pip install -r code/requirements.txt -q

log "✅ Dependencies installed."
cd code
if [ ! -f "${CONFIG_DIR}/auth.json" ]; then
    setup_password
fi
log "🚀 Launching..."
exec python3 app.py --config-dir "$CONFIG_DIR" "${APP_ARGS[@]}"
