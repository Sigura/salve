#!/usr/bin/env bash
# Install salve-server as a systemd user unit (runs in the foreground with `make run` otherwise).
set -euo pipefail
cd "$(dirname "$0")"
for t in python systemctl; do command -v "$t" >/dev/null || { echo "missing: $t" >&2; exit 1; }; done
echo "== python package"
python -m pip install -q -e '.[dev]'
python -c 'import salve.server' || { echo "salve does not import" >&2; exit 1; }
echo "== unit"
mkdir -p ~/.config/systemd/user ~/.config/salve
[[ -f ~/.config/salve/env ]] || cat > ~/.config/salve/env <<'EOF'
# salve-server settings (KEY=value). See src/salve/server.py for the full list.
SALVE_MODEL_URL=http://127.0.0.1:8087/v1
SALVE_MODEL_KEY_FILE=~/llm_coder/llm/secrets/doctor.key
SALVE_HOST=127.0.0.1
SALVE_PORT=8766
# the chat page's saved projects and chats; search needs scripts/serve_embed.sh running
SALVE_DATA_DIR=~/.local/share/salve
#SALVE_EMBED_URL=http://127.0.0.1:8089/v1
EOF
sed -e "s|@REPO@|$PWD|g" -e "s|@PYTHON@|$(command -v python)|g" systemd/salve.service.in > ~/.config/systemd/user/salve.service
systemctl --user daemon-reload
systemctl --user enable --now salve.service
echo "== status"
systemctl --user --no-pager status salve.service | head -5
echo "settings: ~/.config/salve/env; logs: journalctl --user -u salve -f"
