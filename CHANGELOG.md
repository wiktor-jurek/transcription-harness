# Changelog

## [1.1.0](https://github.com/wiktor-jurek/transcription-harness/compare/v1.0.0...v1.1.0) (2026-12-01)


### Features

* **mandolin:** add GDAE mandolin profile and clean simple-meter half-note engraving ([64765a8](https://github.com/wiktor-jurek/transcription-harness/commit/64765a842575c60251640e8b46a7c85f0df1a867))


### Documentation

* **readme:** use real La Basura mandolin transcription as example ([43010c3](https://github.com/wiktor-jurek/transcription-harness/commit/43010c37a2af87a3407dd91e5e9a0fc577a6c955))

## [1.0.0](https://github.com/wiktor-jurek/transcription-harness/compare/v0.1.0...v1.0.0) (2026-12-01)


### Features

* **audio:** add ffmpeg 44.1kHz WAV extraction with conditional Demucs stems ([0e9f21c](https://github.com/wiktor-jurek/transcription-harness/commit/0e9f21cdfda897da3a5cb70c5aa0cf2fadc798fc))
* **backends:** add polyphonic Basic Pitch, monophonic pYIN, and percussion backends ([2e68ca0](https://github.com/wiktor-jurek/transcription-harness/commit/2e68ca06162aafc42937bac2513ee9bec8ddd17f))
* **backends:** add register_backend and signature-aware BACKENDS dispatch ([b82ef61](https://github.com/wiktor-jurek/transcription-harness/commit/b82ef61388032d7b00ce4bd1233e1bfa32ce4878))
* **doctor:** add environment, QML plugin, and live WebSocket health check ([ae890e9](https://github.com/wiktor-jurek/transcription-harness/commit/ae890e9e14b04193411b0fb5f543aa86f066570f))
* **engrave:** add 8-layout MusicXML 4.0 score builder with capo and cross-beat ties ([fc7a2fb](https://github.com/wiktor-jurek/transcription-harness/commit/fc7a2fb38b4f67fe69bbdb392c380fe88ff38d66))
* **engrave:** emit MusicXML articulations, arranger credits, and fix non-8vb ukulele clef ([35d2c0f](https://github.com/wiktor-jurek/transcription-harness/commit/35d2c0fa1e950aa0eded5555b5a5be2df5344682))
* **extract:** add tuning calibration, dual-band bass, local DP grid, and Viterbi frets ([b36e3ae](https://github.com/wiktor-jurek/transcription-harness/commit/b36e3ae759aa945a768f1d7ff3d77d0bd4513584))
* **inspect:** add multimodal bar inspector with A/B WAV slices and beat video strips ([4cef801](https://github.com/wiktor-jurek/transcription-harness/commit/4cef801ad14e7a0f484a742032196381e40fd135))
* **intake:** add arranger credit support to intake CLI and manifest schema ([7d0395e](https://github.com/wiktor-jurek/transcription-harness/commit/7d0395ef341383421673887e40a984865efca994))
* **intake:** add media prober and bundle initializer from ingest inbox ([bf97209](https://github.com/wiktor-jurek/transcription-harness/commit/bf972099eb3425ed97fde9eb2672c246f4648e37))
* **ir:** add compact Score View, section motif diff, and patches.json engine ([d06c575](https://github.com/wiktor-jurek/transcription-harness/commit/d06c575d9574ba1cfda0e2d261c7c22d738cbc19))
* **manifest:** add canonical manifest.json schema, stage hashing, and MuseScore discovery ([1b2d55c](https://github.com/wiktor-jurek/transcription-harness/commit/1b2d55cc7deed1d6e5145985e9d2ce27d7b76076))
* **mcp:** add direct WebSocket CLI bridge to MuseScore 4 API server ([301ef48](https://github.com/wiktor-jurek/transcription-harness/commit/301ef48a904d9766a91596a62991954f8a0e499c))
* **mcp:** add portable MuseScore MCP client configuration template ([f77bfc7](https://github.com/wiktor-jurek/transcription-harness/commit/f77bfc738c06627d40177585a70b027a1f41d2d5))
* **patch:** add CLI for Score IR inspection and monotonic try-patch trials ([4f8cbcc](https://github.com/wiktor-jurek/transcription-harness/commit/4f8cbcc466810cee3718a75e4caf4be17f5f800a))
* **patch:** add shift/insert/delete measure and articulation ops with instant rollback snapshots ([7782fc7](https://github.com/wiktor-jurek/transcription-harness/commit/7782fc7a08a04f6629984cf273b258e3a585375b))
* **render:** add cross-platform MuseScore 4 CLI renderer for mscz, PNG, PDF, MIDI, and WAV ([3e753da](https://github.com/wiktor-jurek/transcription-harness/commit/3e753da892722a55c00d80212de01bad3e06f022))
* **review:** add 5-dimension weirdness detector, scoring rubric, and anti-spiral stop gate ([b42bd58](https://github.com/wiktor-jurek/transcription-harness/commit/b42bd587c5a4aa529033c0ad9cafec31f8b01b99))
* **theory:** add instrument profiles, tunings, KS key estimator, and XML duration splitter ([d22445c](https://github.com/wiktor-jurek/transcription-harness/commit/d22445c55da46fc52d81a15b7be9c2028de0c56e))
* **verify:** add MusicXML, MIDI, DTW pitch-exact CQT, and 3-band percussion verifier ([c88db33](https://github.com/wiktor-jurek/transcription-harness/commit/c88db3345021aae8b0433b604aef37662127ccae))
* **video:** add timestamped video frame sampler and Pillow contact sheets ([2adc176](https://github.com/wiktor-jurek/transcription-harness/commit/2adc176abe0378c25b363007743f36845f2697cc))


### Bug Fixes

* **inspect:** load separated stem from analysis.audio_source for A/B audio clips ([8b56f13](https://github.com/wiktor-jurek/transcription-harness/commit/8b56f1347207617fe188839affc639c624958f32))


### Documentation

* add domain glossary, architecture overview, and ADRs 001-010 ([32024bf](https://github.com/wiktor-jurek/transcription-harness/commit/32024bfd18d56556c801242ad599bc98108c84e1))
* add ingest and transcriptions workspace guides ([1161bee](https://github.com/wiktor-jurek/transcription-harness/commit/1161bee4fbec340ef7e71624595f5b4c41b11116))
* **agents:** add universal AGENTS.md entrypoint and CLAUDE.md pointer ([e320efd](https://github.com/wiktor-jurek/transcription-harness/commit/e320efd21e313221078454c9c0a6aae98947d5a1))
* **assets:** add public-domain MuseScore sample render and closed-loop demo GIF ([431e841](https://github.com/wiktor-jurek/transcription-harness/commit/431e84165a8a702d6078e326afccbb9a48fd27f1))
* **readme:** add initial project README with pipeline and setup instructions ([91b3951](https://github.com/wiktor-jurek/transcription-harness/commit/91b395193b94c2136a39d9595f81b1fa09590088))
* **readme:** reorder Quick Start, add expectations, demo output, and top-down diagram ([3a185ba](https://github.com/wiktor-jurek/transcription-harness/commit/3a185badd19e94775cc85f7e1b15e29d3a1f4bf5))
* **review:** add ADR-011 and wire bounded rubric pass into agent skills ([90f037b](https://github.com/wiktor-jurek/transcription-harness/commit/90f037b5487521cef92319528c3de9ee7276b3ba))
* **skills:** add audio-video-extraction and musescore-engraving skills ([b51b416](https://github.com/wiktor-jurek/transcription-harness/commit/b51b41645cb1a7ff7a1ad840cd40b3bb83d8c15f))
* **skills:** add extend-harness and master transcribe orchestrator skills ([d09d539](https://github.com/wiktor-jurek/transcription-harness/commit/d09d5396c269659b37a995f63e8554c0e103732e))
* **skills:** add setup-harness and musical-intake stage skills ([ae30cf9](https://github.com/wiktor-jurek/transcription-harness/commit/ae30cf910466c9276afb3bf837f055a5f839290e))
* tighten README prose against tropes.fyi and remove horizontal rules ([f474973](https://github.com/wiktor-jurek/transcription-harness/commit/f47497349d66486f0666aa8ad90f0bc326b6a1b2))


### Tests

* **accuracy:** add tests for tuning calibration, elastic grid, CQT residuals, and section diffs ([b5ec5ce](https://github.com/wiktor-jurek/transcription-harness/commit/b5ec5ce5e6c1a69494cf96ffdfb756b086163750))
* add coverage for articulations, ukulele clef, custom backends, stems, and patch snapshots ([f3497dc](https://github.com/wiktor-jurek/transcription-harness/commit/f3497dcf73ea4bf723f385aeb5c369f1be0ab3e9))
* **engrave:** add MusicXML layout, tie decomposition, and non-destructive patch tests ([840c772](https://github.com/wiktor-jurek/transcription-harness/commit/840c772da66cf709afec9357972011a5558273cf))
* **extract:** add unit tests for Viterbi guitar fretting, tempo override, and pickup detection ([c079511](https://github.com/wiktor-jurek/transcription-harness/commit/c079511b0b1345f22bd5e63d0b0f34760045636b))
* **golden:** add optional golden-bundle regression evaluation suite ([02e0266](https://github.com/wiktor-jurek/transcription-harness/commit/02e026632d02ae16c2f80dff85811adcbace19ba))
* **instruments:** add end-to-end tests for tin whistle, drum kit, and bass TAB ([486602b](https://github.com/wiktor-jurek/transcription-harness/commit/486602b535c25029daad33a9f9edef541926f3e2))
* **review:** add rubric scoring, weirdness detector, and stop-gate unit tests ([97b40f8](https://github.com/wiktor-jurek/transcription-harness/commit/97b40f84cf66887bfec75ac1a11c2054afbd5ad5))
* **theory:** add unit tests for tunings, keys, KS estimation, and duration splitting ([fb2a2f0](https://github.com/wiktor-jurek/transcription-harness/commit/fb2a2f0b60ba85f35b705312b86170ec208b9f91))


### Build & Tooling

* add bootstrap setup script for MuseScore MCP and tools venv ([13ee960](https://github.com/wiktor-jurek/transcription-harness/commit/13ee960b02595f01dce656ddf29ce3c3de237c4f))
* configure uv Python 3.11 environment and audio/MIR dependencies ([83fb383](https://github.com/wiktor-jurek/transcription-harness/commit/83fb383940c320b5e9f10fe0c6f4ca83121bc6b2))


### CI/CD

* add GitHub Actions pytest workflow ([7ace61d](https://github.com/wiktor-jurek/transcription-harness/commit/7ace61db4f59df864ea373a95b4b3ff2fdfa1b4b))


### Miscellaneous

* **release:** configure Release Please for v1.0.0 ([1123f92](https://github.com/wiktor-jurek/transcription-harness/commit/1123f92c09e526b108cb1e53fbbf45a9503647db))
