# Changelog

## [1.0.0](https://github.com/wiktor-jurek/transcription-harness/compare/transcription-harness-v0.1.0...transcription-harness-v1.0.0) (2026-12-01)


### Features

* **audio:** add ffmpeg 44.1kHz WAV extraction with conditional Demucs stems ([542cb8d](https://github.com/wiktor-jurek/transcription-harness/commit/542cb8df4337d16c808fe7fa97f56670ba7383bd))
* **backends:** add polyphonic Basic Pitch, monophonic pYIN, and percussion backends ([f204cca](https://github.com/wiktor-jurek/transcription-harness/commit/f204cca76dda1700527ce164ec9f2d2da0de65e3))
* **backends:** add register_backend and signature-aware BACKENDS dispatch ([a993bfd](https://github.com/wiktor-jurek/transcription-harness/commit/a993bfd9511b27d2efc1e18a3ac98440141cfbd1))
* **doctor:** add environment, QML plugin, and live WebSocket health check ([46ad02a](https://github.com/wiktor-jurek/transcription-harness/commit/46ad02a9ab06335bcb41a121fb6ab8840d419dfe))
* **engrave:** add 8-layout MusicXML 4.0 score builder with capo and cross-beat ties ([cac1c9a](https://github.com/wiktor-jurek/transcription-harness/commit/cac1c9a67bd96c4c046990c0e99d805a7a4b8211))
* **engrave:** emit MusicXML articulations, arranger credits, and fix non-8vb ukulele clef ([2033e26](https://github.com/wiktor-jurek/transcription-harness/commit/2033e2633ddaf19b7c9b7061e16963c271097b84))
* **extract:** add tuning calibration, dual-band bass, local DP grid, and Viterbi frets ([b376fc9](https://github.com/wiktor-jurek/transcription-harness/commit/b376fc9413314184b76bb68e470b5a52091221d8))
* **inspect:** add multimodal bar inspector with A/B WAV slices and beat video strips ([4b551fc](https://github.com/wiktor-jurek/transcription-harness/commit/4b551fc0fe6658806da08eb849074c797be031f1))
* **intake:** add arranger credit support to intake CLI and manifest schema ([5c54c8c](https://github.com/wiktor-jurek/transcription-harness/commit/5c54c8c565b1c94691295bf6c28b8eec579bd746))
* **intake:** add media prober and bundle initializer from ingest inbox ([3a40bcf](https://github.com/wiktor-jurek/transcription-harness/commit/3a40bcfb9fe761fa1ccced8bc00bf0f8fc23fefc))
* **ir:** add compact Score View, section motif diff, and patches.json engine ([8bcfecb](https://github.com/wiktor-jurek/transcription-harness/commit/8bcfecb71c0a5fbe1c26d92f9e0b156b08a38fca))
* **manifest:** add canonical manifest.json schema, stage hashing, and MuseScore discovery ([7c93baf](https://github.com/wiktor-jurek/transcription-harness/commit/7c93baf230a396202a24403e488b91c2cd696a3c))
* **mcp:** add direct WebSocket CLI bridge to MuseScore 4 API server ([9a6bd8a](https://github.com/wiktor-jurek/transcription-harness/commit/9a6bd8a814c1889b6ac869417c69327d7cba3bbe))
* **mcp:** add portable MuseScore MCP client configuration template ([b309734](https://github.com/wiktor-jurek/transcription-harness/commit/b309734d02e03d9d1e5d358d266cb985123c4196))
* **patch:** add CLI for Score IR inspection and monotonic try-patch trials ([5d77907](https://github.com/wiktor-jurek/transcription-harness/commit/5d77907822acc88d47956369c8e2c1ed9c0d7519))
* **patch:** add shift/insert/delete measure and articulation ops with instant rollback snapshots ([4647a24](https://github.com/wiktor-jurek/transcription-harness/commit/4647a2486f03d079d4b56f1aa580c6d615572b48))
* **render:** add cross-platform MuseScore 4 CLI renderer for mscz, PNG, PDF, MIDI, and WAV ([b4cc9c4](https://github.com/wiktor-jurek/transcription-harness/commit/b4cc9c443f872891792852f481a2caf2648d3cd3))
* **review:** add 5-dimension weirdness detector, scoring rubric, and anti-spiral stop gate ([cababa8](https://github.com/wiktor-jurek/transcription-harness/commit/cababa870d17335a38d915f89ed6f640c553abd8))
* **theory:** add instrument profiles, tunings, KS key estimator, and XML duration splitter ([862c7b8](https://github.com/wiktor-jurek/transcription-harness/commit/862c7b8fcd53f1b049723bde9e72cbef5bae06c9))
* **verify:** add MusicXML, MIDI, DTW pitch-exact CQT, and 3-band percussion verifier ([6720b02](https://github.com/wiktor-jurek/transcription-harness/commit/6720b02d0d0ecc65911de2619fe6bf730e37b280))
* **video:** add timestamped video frame sampler and Pillow contact sheets ([5e7c745](https://github.com/wiktor-jurek/transcription-harness/commit/5e7c7459c74bda12d31fa4e6e1e4d222019f83c2))


### Bug Fixes

* **inspect:** load separated stem from analysis.audio_source for A/B audio clips ([9a3f77e](https://github.com/wiktor-jurek/transcription-harness/commit/9a3f77e7091a21f0ba579391ad31612565e32f68))


### Documentation

* add domain glossary, architecture overview, and ADRs 001-010 ([569c645](https://github.com/wiktor-jurek/transcription-harness/commit/569c6457cd0e4df992501e41394d906d3e2655ad))
* add ingest and transcriptions workspace guides ([2bc682a](https://github.com/wiktor-jurek/transcription-harness/commit/2bc682a2977f070144a5792ec135e6a2444a9416))
* **agents:** add universal AGENTS.md entrypoint and CLAUDE.md pointer ([d1b81be](https://github.com/wiktor-jurek/transcription-harness/commit/d1b81be55317f381c496271277d86a52f1b3d909))
* **assets:** add public-domain MuseScore sample render and closed-loop demo GIF ([9f23842](https://github.com/wiktor-jurek/transcription-harness/commit/9f23842088cf4e36e5a0d57781515266ec8cc14a))
* **readme:** add initial project README with pipeline and setup instructions ([cd5c501](https://github.com/wiktor-jurek/transcription-harness/commit/cd5c501349623e2004c6d1385b92260ebb347c29))
* **readme:** reorder Quick Start, add expectations, demo output, and top-down diagram ([105a21b](https://github.com/wiktor-jurek/transcription-harness/commit/105a21b92c5abb09a72a08ae19d390873c156220))
* **review:** add ADR-011 and wire bounded rubric pass into agent skills ([264e4cd](https://github.com/wiktor-jurek/transcription-harness/commit/264e4cd3f65fc0742a20bec165aba66340dbbb45))
* **skills:** add audio-video-extraction and musescore-engraving skills ([11fa1a4](https://github.com/wiktor-jurek/transcription-harness/commit/11fa1a41ab45fcc69b5a99ec56d738c9e58b0e07))
* **skills:** add extend-harness and master transcribe orchestrator skills ([499937f](https://github.com/wiktor-jurek/transcription-harness/commit/499937f74c5f4578b0eaf1c4339505c7b53d4ac7))
* **skills:** add setup-harness and musical-intake stage skills ([76d86ec](https://github.com/wiktor-jurek/transcription-harness/commit/76d86ec03b7c1619822893152ede3d7bb26ec50e))


### Tests

* **accuracy:** add tests for tuning calibration, elastic grid, CQT residuals, and section diffs ([16cb43b](https://github.com/wiktor-jurek/transcription-harness/commit/16cb43bf386c652535884658e0f9fcb4b96217b3))
* add coverage for articulations, ukulele clef, custom backends, stems, and patch snapshots ([8c754e6](https://github.com/wiktor-jurek/transcription-harness/commit/8c754e67d433db9ab56497c6912ef22e92e1ef31))
* **engrave:** add MusicXML layout, tie decomposition, and non-destructive patch tests ([9571d3a](https://github.com/wiktor-jurek/transcription-harness/commit/9571d3abcb5fbf0b705c1ca004bb66073c84f2a4))
* **extract:** add unit tests for Viterbi guitar fretting, tempo override, and pickup detection ([2ebb865](https://github.com/wiktor-jurek/transcription-harness/commit/2ebb8652274082e92bbd771dd5d4a13a3bbd1970))
* **golden:** add optional golden-bundle regression evaluation suite ([be71fbb](https://github.com/wiktor-jurek/transcription-harness/commit/be71fbb41bb3bb4ba6da0a82e0b5a6ec3b042f5e))
* **instruments:** add end-to-end tests for tin whistle, drum kit, and bass TAB ([ea3bc45](https://github.com/wiktor-jurek/transcription-harness/commit/ea3bc4567266203a6fe1a1e7b6181901575e1a9f))
* **review:** add rubric scoring, weirdness detector, and stop-gate unit tests ([723ecf4](https://github.com/wiktor-jurek/transcription-harness/commit/723ecf41a7e241372fad4bab0467fc29c06f6e66))
* **theory:** add unit tests for tunings, keys, KS estimation, and duration splitting ([ae8ea92](https://github.com/wiktor-jurek/transcription-harness/commit/ae8ea92463dc691f7e47478ce61439dbceac786c))


### Build & Tooling

* add bootstrap setup script for MuseScore MCP and tools venv ([72d5d40](https://github.com/wiktor-jurek/transcription-harness/commit/72d5d40664f3d48bfc73297dec55d229b7a4e747))
* configure uv Python 3.11 environment and audio/MIR dependencies ([6ee8d6d](https://github.com/wiktor-jurek/transcription-harness/commit/6ee8d6d41440d4a9d5219a82e23b0d5e1919bd6c))


### CI/CD

* add GitHub Actions pytest workflow ([ee894ce](https://github.com/wiktor-jurek/transcription-harness/commit/ee894ced91386372a34bf04cf2301968bbdfd211))


### Miscellaneous

* **release:** configure Release Please for v1.0.0 ([ef95808](https://github.com/wiktor-jurek/transcription-harness/commit/ef95808d25216ada87068866cbf608f47db1ba75))
