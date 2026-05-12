#!/bin/bash
# Casa Dentalis – Sara Voice Agent starten
# Läuft komplett lokal. Keine API-Keys. Keine Kosten.

set -e

DIR="$(cd "$(dirname "$0")" && pwd)"

echo ""
echo "🦷  Casa Dentalis – Sara Voice Agent"
echo "══════════════════════════════════════"
echo ""

# Ollama prüfen
if ! pgrep -x ollama &>/dev/null; then
  echo "⚡ Starte Ollama im Hintergrund …"
  ollama serve &>/tmp/ollama.log &
  sleep 2
fi

# Modell prüfen
if ! ollama list 2>/dev/null | grep -q "gemma3:4b"; then
  echo "⬇️  Lade gemma3:4b (einmalig, ~3GB) …"
  ollama pull gemma3:4b
fi

echo "✅ Ollama läuft"

# Server starten
echo "🚀 Starte Sara-Server auf Port 8765 …"
echo ""
echo "   ► Demo öffnen: http://localhost:8766"
echo "   ► Stoppen:     Ctrl+C"
echo ""

# Python HTTP server für index.html auf Port 8766
python3 -m http.server 8766 --directory "$DIR" &>/tmp/sara-http.log &
HTTP_PID=$!

# Voice-Agent Server auf Port 8765
cd "$DIR"
python3 server.py &
SERVER_PID=$!

# Browser öffnen (kurz warten bis Server hochgefahren)
sleep 3
open "http://localhost:8766"

# Warten und beim Beenden aufräumen
trap "kill $SERVER_PID $HTTP_PID 2>/dev/null; echo ''; echo 'Sara gestoppt.'" INT TERM
wait $SERVER_PID
