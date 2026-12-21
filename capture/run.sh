#!/bin/sh
# Re-create the README media from the running stack: cover, screenshots, the GIF and the sample report.
# Needs an audit report in ./reports (make audit) and recent traffic (make demo). Chromium runs in a container
# on the host network and reaches only the published localhost ports.
set -eu
cd "$(dirname "$0")/.."
run=$(ls -d reports/audit-*/ | sort | tail -1)
mkdir -p docs/media && chmod a+rwx docs/media
docker build -q -t lcp-capture capture >/dev/null
pages=$(mktemp -d) && chmod a+rwx "$pages"
capture() {
  docker run --rm --network host --user 10001 -v "$PWD/capture:/srv:ro" -v lcp_idp:/idp:ro \
    -v "$PWD/src/lcp/report/fonts:/fonts:ro" -v "$PWD/$run:/reports/$(basename "$run"):ro" -v "$pages:/pages" \
    -v "$PWD/docs/media:/out" -w /srv lcp-capture "$@"
}
capture pdftoppm -r 110 -f 1 -l 2 -png "/reports/$(basename "$run")/report.pdf" /pages/page
capture python capture.py cover
capture python capture.py shots
capture python capture.py gif
cp "$run/report.pdf" docs/sample-report.pdf && cp "$run/report.json" docs/sample-report.json
rm -rf "$pages"
echo "media written to docs/media from $run"
