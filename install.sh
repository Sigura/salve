#!/usr/bin/env bash
# Install medic-server as a systemd user unit (runs in the foreground with `make run` otherwise).
set -euo pipefail
cd "$(dirname "$0")"
for t in python systemctl; do command -v "$t" >/dev/null || { echo "missing: $t" >&2; exit 1; }; done
echo "== python package"
python -m pip install -q -e '.[dev]'
python -c 'import medic.server' || { echo "medic does not import" >&2; exit 1; }
echo "== unit"
mkdir -p ~/.config/systemd/user ~/.config/medic
[[ -f ~/.config/medic/env ]] || cat > ~/.config/medic/env <<'EOF'
# medic-server settings (KEY=value). See src/medic/server.py for the full list.
MEDIC_MODEL_URL=http://127.0.0.1:8087/v1
MEDIC_MODEL_KEY_FILE=~/llm_coder/llm/secrets/doctor.key
MEDIC_HOST=127.0.0.1
MEDIC_PORT=8766
EOF
sed -e "s|@REPO@|$PWD|g" -e "s|@PYTHON@|$(command -v python)|g" systemd/medic.service.in > ~/.config/systemd/user/medic.service
systemctl --user daemon-reload
systemctl --user enable --now medic.service
echo "== status"
systemctl --user --no-pager status medic.service | head -5
echo "settings: ~/.config/medic/env; logs: journalctl --user -u medic -f"
