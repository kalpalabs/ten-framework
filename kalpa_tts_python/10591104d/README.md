# Kalpa TTS guarder results

The full suite ran against the live Kalpa API on `10591104d672c3e2e409d14d88df1abb016e2c90` with the default test configurations in `ghcr.io/ten-framework/ten_agent_build:0.7.14`. The shared tests had access to pytest-asyncio, websockets and the Breeze extension.

Run from `ai_agents/`

```sh
task tts-guarder-test EXTENSION=kalpa_tts_python -- -rA
```

**95 passed, 19 skipped, 0 failed** out of 114 tests. No tests were deselected. The skips cover ten endpoint cases for other extensions, seven hook cases that require Google, Cosy or Typecast packages and two subtitle alignment cases. Kalpa does not provide word timestamps.

![Terminal showing the guarder summary](guarder-result.png)

[Raw PCM from test_connection_status](kalpa_dump_test_connection_status_request_id_1.pcm) contains 168,960 bytes of signed 16-bit little-endian mono audio at 16,000 Hz (5.28 seconds).

```sh
ffplay -autoexit -nodisp -f s16le -ar 16000 -ac 1 kalpa_dump_test_connection_status_request_id_1.pcm
```

The [text summary](summary.txt) includes the commit, command and final result. It omits captured request logs.
