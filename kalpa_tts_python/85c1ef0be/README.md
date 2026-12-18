# Kalpa TTS guarder results

The full run used `kalpa_tts_python` at `85c1ef0be7f62405972ec141c6c0438234d7c5cc` in `ghcr.io/ten-framework/ten_agent_build:0.7.14` with a real Kalpa key and the extension's default test configurations. The container had pytest-asyncio, websockets and the repository's Breeze extension available to the shared tests.

From `ai_agents/`, the command was

```sh
task tts-guarder-test EXTENSION=kalpa_tts_python -- -rA
```

**95 passed, 0 failed, 19 skipped** out of 114 tests. The skips cover 10 endpoint cases for other extensions, 7 cases that require Google, Cosy or Typecast packages, and 2 subtitle alignment tests. Kalpa does not provide word timestamps. No tests were deselected.

![Terminal showing the filtered test output](guarder-result.png)

[Raw PCM from test_connection_status](kalpa_dump_test_connection_status_request_id_1.pcm) contains 150716 bytes of signed 16-bit little-endian mono audio at 16,000 Hz (4.71 seconds).

```sh
ffplay -autoexit -nodisp -f s16le -ar 16000 -ac 1 kalpa_dump_test_connection_status_request_id_1.pcm
```

The [text summary](summary.txt) includes the commit, the command and the final result. It omits captured request logs.
