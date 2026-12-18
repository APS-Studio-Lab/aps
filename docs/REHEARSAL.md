# Synthetic delivery rehearsal

Run `python tests/rehearsal.py` in the checkout with Python 3.12, the repository requirements, Chromium or Chrome, FFmpeg, ffprobe and rclone on Linux. Set `CHROME_PATH` if needed. Each run writes to a new sibling directory whose path is printed at startup. Keep that directory to inspect the outputs. No Drive configuration or AI key is needed.

The test draws a presenter on green, generates movement and a 440 Hz tone, then runs the real inbox script with an isolated home directory and a local rclone backend. It does not use external speech, captions, a production inbox or a publishing account.

1. A one-second test renders both formats. A test-only rclone wrapper changes four bytes after transfer. Expect a failed delivery message, a failure marker in the inbox, no processing marker, no archive and no verification receipt.
2. A separate copy of the damaged folder receives the original output again. The repaired master must match byte for byte.
3. The same job gets an 11-second source and an explicit retry. The inbox scanner normally skips marked failures. Expect loudness QC, full decoding of both formats, archival and a local verification receipt.

The 4K master is upscaled. Treat results as technical checks only. Test real voice sync, lighting, captions, editorial quality and Drive permissions separately.

## Optional GitHub run

The draft extends the existing manual Post-production workflow. Only use the exact ref `season-2/verified-delivery` with job `synthetic-rehearsal`. Confirm the ref before dispatch. The live main workflow is unchanged and has no rehearsal guard. Never dispatch this test against main. The rehearsal job has read-only repository access and receives no Drive credentials. The production render job must be skipped.

A monitor that reads all branches of this workflow will count synthetic runs. Filter the GitHub runs query to `branch=main` before relying on production counts. The synthetic receipt stays inside the test folder and cannot approve publication.
