# 🎬 AutoClip

**Pipeline Autônomo para Transformação de Lives e Vídeos Longos em Shorts/Reels Virais** com Inteligência Artificial, Detecção de Hype Acústico, Transcrição Whisper e Legendas Dinâmicas no estilo TikTok/Hormozi.

---

## ⚡ Funcionalidades Principais

- **Ingestão Inteligente (`yt-dlp`):** Suporte nativo a YouTube, Twitch e Kick. Download cirúrgico apenas das faixas necessárias e extração da curva de retenção (*Most Replayed* / Heatmap).
- **Fusão de Sinais & Detecção de Hype:** Análise acústica vetorial em streaming (RMS, decibéis, picos de frequência) combinada com VAD (*Voice Activity Detection*) e retenção do público.
- **Transcrição Precisa com Whisper (`faster-whisper`):** Geração de timestamps por palavra (*word-level timestamps*) otimizado em CPU (INT8) ou GPU (CUDA).
- **Curadoria Cognitiva via LLM (Gemini API):** Análise contextual dos momentos de maior hype para seleção dos melhores ganchos (*hooks*), storytelling e cold opens.
- **Legendas Dinâmicas Automatizadas (ASS / Hormozi Style):** Legendas rápidas com destaque palavra por palavra na cor amarela, borda preta e animação de pop.
- **Renderização Split-Screen 9:16 (FFmpeg):** Layout otimizado para celulares com facecam recortada no topo e gameplay/conteúdo centralizado embaixo, normalização de áudio para -14 LUFS (*loudnorm*).
- **Resiliente e Concorrente:** FSM (*Finite State Machine*) transacional em SQLite WAL com suporte a pausa, retomada de falhas (*resume*) e garbage collection de disco.

---

## 📋 Pré-requisitos no seu Computador

1. **Python 3.10 ou superior:** [python.org](https://www.python.org/downloads/) *(marcar a opção "Add Python to PATH" durante a instalação no Windows)*.
2. **FFmpeg instalado e no PATH do sistema:**
   - **Windows (via winget):**
     ```powershell
     winget install Gyan.FFmpeg
     ```
   - **macOS (via Homebrew):**
     ```bash
     brew install ffmpeg
     ```
   - **Linux (Ubuntu/Debian):**
     ```bash
     sudo apt update && sudo apt install -y ffmpeg
     ```
3. **Chave de API do Google Gemini:** Obtenha gratuitamente em [Google AI Studio](https://aistudio.google.com/).

---

## 🚀 Como Instalar e Rodar Localmente

### 1. Clonar o Repositório
Abra o terminal (PowerShell no Windows, Terminal no Mac/Linux) e rode:
```bash
git clone https://github.com/richardO-liveira/autoclip.git
cd autoclip
```

### 2. Criar e Ativar o Ambiente Virtual
- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\activate
  ```
- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### 3. Instalar as Dependências
```bash
pip install --upgrade pip
pip install -e .
```

### 4. Configurar as Variáveis de Ambiente
Copie o arquivo de exemplo e insira sua chave da API Gemini:
- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **macOS / Linux:**
  ```bash
  cp .env.example .env
  ```

Abra o arquivo `.env` com qualquer editor de texto (Notepad, VS Code, etc.) e preencha:
```ini
GEMINI_API_KEY=sua_chave_gemini_aqui
AUTOCLIP_STORAGE_DIR=./storage
AUTOCLIP_OUTPUT_DIR=./storage/outputs
```

---

## 🎮 Como Usar

### Processar uma Live / Vídeo do Início ao Fim
```bash
autoclip run --url "https://www.youtube.com/watch?v=EXEMPLO" --preset ishowspeed
```

### Usar o Preset Padrão (Default)
```bash
autoclip run --url "https://www.youtube.com/watch?v=EXEMPLO" --preset default
```

### Ver Todos os Trabalhos e Status
```bash
autoclip list
```

### Verificar o Progresso de um Trabalho Específico
```bash
autoclip status <JOB_ID>
```

### Listar os Clipes Gerados
```bash
autoclip clips <JOB_ID>
```

Os clipes finais MP4 em formato 9:16 com áudio masterizado e legendas animadas estarão salvos na pasta:
```
storage/outputs/<JOB_ID>/
```

### Retomar um Trabalho Interrompido
Se o computador foi desligado ou o processo interrompido, o pipeline retoma exatamente da etapa onde parou sem rebaixar ou reprocessar o áudio:
```bash
autoclip resume <JOB_ID>
```

---

## 🧪 Rodar os Testes Automatizados

Para validar toda a suíte de testes de estresse, segurança e concorrência:
```bash
pip install -e ".[dev]"
pytest -v
```

---

## 📂 Estrutura do Código

```
autoclip/
├── configs/presets/          # Configurações de sensibilidade de hype e layout (ishowspeed, default)
├── assets/fonts/             # Fontes TTF para legendas animadas
├── src/
│   ├── analyzers/            # Análise acústica, VAD e fusão de sinais
│   ├── core/                 # Banco SQLite WAL, FSM de estados e gerenciamento de armazenamento
│   ├── ingestors/            # Ingestão de áudio, vídeo e heatmaps via yt-dlp
│   ├── llm_engine/           # Integração com Gemini API para curadoria de clipes
│   ├── subtitles/            # Gerador de legendas dinâmicas ASS estilo Hormozi
│   ├── transcription/        # Transcrição word-level com faster-whisper
│   ├── video_engine/         # Renderizador FFmpeg 9:16 split-screen
│   ├── cli.py                # Interface de linha de comando (CLI)
│   └── pipeline.py           # Orquestrador mestre das 7 etapas
├── tests/                    # 137 testes unitários, de estresse e ponta a ponta
└── pyproject.toml
```

---

## 📄 Licença
Propriedade privada. Desenvolvido para uso pessoal e comercial sob demanda.
