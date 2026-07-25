#!/usr/bin/env bash
# Round-trip time from this machine to each provider edge.
#
# Context for the numbers in EVALUATION_RESULTS.md: development happened from
# Islamabad, while the reviewer and the intended deployment region are in
# Europe. Provider RTT is therefore a floor on measured latency here that a
# eu-central deployment would not pay. This script is the evidence for that
# claim rather than an assertion.
#
#   ./scripts/net_probe.sh

set -uo pipefail

HOSTS=(
  "api.deepgram.com|Deepgram (STT + TTS)"
  "generativelanguage.googleapis.com|Google Gemini"
  "livekit.cloud|LiveKit Cloud"
)

printf '%-42s %-28s %s\n' "HOST" "SERVICE" "RTT (min/avg/max ms)"
printf '%.0s-' {1..96}; printf '\n'

for entry in "${HOSTS[@]}"; do
  host="${entry%%|*}"
  label="${entry##*|}"
  line=$(ping -c 5 -W 3 "$host" 2>/dev/null | tail -1)
  if [[ "$line" == *"="* ]]; then
    rtt=$(echo "$line" | awk -F'= ' '{print $2}' | sed 's| ms||')
  else
    rtt="unreachable (ICMP may be filtered)"
  fi
  printf '%-42s %-28s %s\n' "$host" "$label" "$rtt"
done

echo
echo "TLS + first-byte (HTTPS handshake included):"
for entry in "${HOSTS[@]}"; do
  host="${entry%%|*}"
  t=$(curl -sS -o /dev/null -w '%{time_connect} %{time_appconnect} %{time_starttransfer}' \
        --max-time 15 "https://$host" 2>/dev/null) || t="n/a"
  printf '  %-42s connect/tls/ttfb = %s\n' "$host" "$t"
done
