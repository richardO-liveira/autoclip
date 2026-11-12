# Project: AutoClip Remediation (Sprints 1, 2 e 3)

## Architecture
AutoClip é um pipeline autônomo para detecção, corte cirúrgico e renderização de momentos virais em 9:16 com legendas estilizadas Alex Hormozi para YouTube Shorts.
Executando em Debian 12 (Linux headless), 2 vCPUs Intel Xeon, 7.8GB RAM, 19GB SSD, 100% CPU.

### Code Layout & Exclusive Write Boundaries
Para assegurar paralelismo sem concorrência de escrita, os arquivos de código-fonte estão estritamente divididos entre os Workers:

- **Worker Sprint 1 (`.agents/teamwork/worker_sprint1`)**:
  - `src/pipeline.py`
  - `src/ingestors/ytdlp_ingestor.py`
  - `src/llm_engine/gemini_client.py`
  - `.env` (permissões de arquivo)

- **Worker Sprint 2 (`.agents/teamwork/worker_sprint2`)**:
  - `src/analyzers/audio_analyzer.py`
  - `src/ingestors/heatmap_extractor.py`
  - `src/core/presets.py`
  - `src/core/fsm.py`
  - `src/video_engine/renderer.py`
  - `src/subtitles/ass_generator.py`
  - `src/core/models.py`

- **Worker Sprint 3 (`.agents/teamwork/worker_sprint3`)**:
  - `src/analyzers/signal_fusion.py`
  - `src/analyzers/vad_detector.py`
  - `src/transcription/whisper_engine.py`
  - `src/llm_engine/chunker.py`
  - `src/core/storage.py`
  - `src/core/database.py`
  - `src/cli.py`

- **Worker Tests (`.agents/teamwork/worker_tests`)**:
  - `tests/` (todos os arquivos de testes, fixtures e runner de validação)

## Feature Inventory & Remediation Mapping (38 Falhas)
| # | Issue ID | Descrição | Responsável | Fonte |
|---|----------|-----------|-------------|-------|
| 1 | CRÍTICO-01 | Normalização de timestamps relativos para ASS em pipeline.py | Worker Sprint 1 | audit |
| 2 | CRÍTICO-02 | Prefixação de Clip.id e arquivo render {job_id}_{clip_id} | Worker Sprint 1 | audit |
| 3 | CRÍTICO-03 | Proteção de load_dotenv() contra PermissionError | Worker Sprint 1 | audit |
| 4 | CRÍTICO-04 | Resolução dinâmica do binário yt-dlp via get_ytdlp_command() | Worker Sprint 1 | audit |
| 5 | CRÍTICO-05 | Sanitização de URL com -- contra injeção de opções no yt-dlp | Worker Sprint 1 | audit |
| 6 | CRÍTICO-06 | Eliminação de deadlock de pipe FFmpeg (DEVNULL) em audio_analyzer | Worker Sprint 2 | audit |
| 7 | CRÍTICO-07 | Proteção contra NaN em signal_fusion e heatmap_extractor | Worker Sprint 2/3 | audit |
| 8 | CRÍTICO-08 | Tratamento de NoneType em alinhamento de palavras Whisper | Worker Sprint 3 | audit |
| 9 | CRÍTICO-09 | Retomada conforme de FSM com is_resume=True em pipeline.py | Worker Sprint 1 | audit |
| 10 | CRÍTICO-10 | Proteção de artefatos storage can_delete=False durante job | Worker Sprint 1/3 | audit |
| 11 | CRÍTICO-11 | Sanitização contra Path Traversal em presets.py | Worker Sprint 2 | audit |
| 12 | CRÍTICO-12 | Correção lógica em determine_resume_state no fsm.py | Worker Sprint 2 | audit |
| 13 | CRÍTICO-13 | Resolução dinâmica 720p/1080p com ffprobe em renderer.py | Worker Sprint 2 | audit |
| 14 | CRÍTICO-14 | Correção de overflow de centésimos (0:00:60.00) no ass_generator | Worker Sprint 2 | audit |
| 15 | CRÍTICO-15 | Sanitização de tags ASS {} e \ contra injeção de estilo | Worker Sprint 2 | audit |
| 16 | CRÍTICO-16 | Backoff de 60s e captura de cota Gemini em gemini_client.py | Worker Sprint 1 | audit |
| 17 | ALTO-01 | Vetorização NumPy no signal_fusion (17.7s -> 12ms) | Worker Sprint 3 | audit |
| 18 | ALTO-02 | Vetorização RMS com NumPy no vad_detector | Worker Sprint 3 | audit |
| 19 | ALTO-03 | Correção de drift temporal cumulativo em vad_detector | Worker Sprint 3 | audit |
| 20 | ALTO-04 | Timeouts de 300s em subprocessos (renderer.py, ytdlp_ingestor) | Worker Sprint 1/2 | audit |
| 21 | ALTO-05 | Invocação periódica de prune_fifo respeitando SSD de 19GB | Worker Sprint 1/3 | audit |
| 22 | ALTO-06 | Eliminação de falsa cobertura e refatoração de testes em tests/ | Worker Tests | audit |
| 23 | ALTO-07 | Prevenção de alucinações em silêncio no Faster-Whisper | Worker Sprint 3 | audit |
| 24 | ALTO-08 | Monotonicidade estrita de timestamps no Faster-Whisper | Worker Sprint 3 | audit |
| 25 | ALTO-09 | Teto estrito de 60.0s na fusão de clipes por IoU em chunker.py | Worker Sprint 3 | audit |
| 26 | ALTO-10 | Configurações de concorrência e timeout 30s no SQLite (database.py) | Worker Sprint 3 | audit |
| 27 | ALTO-11 | Idempotência no método fail() da FSM | Worker Sprint 2 | audit |
| 28 | ALTO-12 | Sanitização de argumentos no CLI (--job-id, --url) | Worker Sprint 3 | audit |
| 29 | MÉDIO-01 | Piso mínimo audível (-45dB) em screaming spikes (audio_analyzer) | Worker Sprint 2 | audit |
| 30 | MÉDIO-02 | Truncamento de buffer ímpar em np.frombuffer (audio_analyzer) | Worker Sprint 2 | audit |
| 31 | MÉDIO-03 | Suporte a payload {"markers": [...]} no heatmap_extractor | Worker Sprint 2 | audit |
| 32 | MÉDIO-04 | Encerramento de transação SQLite prolongada no CLI | Worker Sprint 3 | audit |
| 33 | MÉDIO-05 | Proteção contra vazamento de tokens em logs/exceções | Worker Sprint 1/3 | audit |
| 34 | MÉDIO-06 | Smoothing com hangover buffer no vad_detector | Worker Sprint 3 | audit |
| 35 | MÉDIO-07 | Alinhamento de nomes em determine_resume_state | Worker Sprint 2 | audit |
| 36 | MÉDIO-08 | Parsing robusto de JSON/Markdown em gemini_client.py | Worker Sprint 1 | audit |
| 37 | MÉDIO-09 | Método unload() para liberar Faster-Whisper da RAM | Worker Sprint 3 | audit |
| 38 | MÉDIO-10 | Validação de CropBox par e dentro dos limites de resolução | Worker Sprint 2 | audit |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Sprint 1 Remediation | Bloqueantes de Pipeline & Legendas | none | DONE |
| M2 | Sprint 2 Remediation | Estabilidade, Concorrência e Confinamento | none | DONE |
| M3 | Sprint 3 Remediation | Performance 2 vCPUs e Motores Numéricos | none | DONE |
| M4 | Test Suite 100% Pass | Refatoração de tests/ e validação ponta a ponta | M1, M2, M3 | DONE |

## Interface Contracts
### `pipeline.py` ↔ `renderer.py` / `ass_generator.py`
- `candidate`: `ClipCandidate` com `clip_id = f"{job_id}_{raw_clip_id}"`, `start_time` e `end_time` normalizados no corte local.
- `words`: `List[TranscriptionWord]` com timestamps deslocados subtraindo `margin_start`, garantindo `0.0 <= word.start <= word.end <= duration`.

### `ytdlp_ingestor.py`
- `get_ytdlp_command() -> List[str]`: Retorna executável válido no venv ou fallback para `[sys.executable, "-m", "yt_dlp"]`.

### `storage.py` ↔ `pipeline.py`
- Itens temporários criados com `can_delete=False`.
- `prune_fifo(session, threshold_bytes)` executado antes de processar novo job.
- `mark_job_artifacts_deletable(session, job_id)` executado apenas após finalização com sucesso.
