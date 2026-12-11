# AutoClip

Aplicação desktop Windows (`.exe`) para gerar clipes verticais `9:16` com legenda dinâmica a partir de vídeos locais ou URLs (`yt-dlp`).

## O que o aplicativo faz

- **Entrada simples:** Selecione um arquivo de vídeo do computador ou cole uma URL compatível (`yt-dlp`).
- **Transcrição local:** Usa `faster-whisper` em CPU/GPU local para gerar timestamps por palavra.
- **Seleção automática de trechos:** Analisa energia de áudio + atividade de voz (VAD) e usa o **Google Gemini** (opcional, com fallback automático local por áudio e fala caso esteja offline ou sem chave).
- **Legendas e Enquadramento `9:16`:** Gera legendas sincronizadas palavra-a-palavra (`.ass`) e renderiza em **Vertical 9:16** ou **Tela Dividida (Topo + Base)** via FFmpeg, com normalização de áudio `-14 LUFS`.

## Pré-requisitos

1. **Windows 10/11** com **Microsoft Edge WebView2 Runtime** (já presente na maioria dos sistemas Windows).
2. **FFmpeg e FFprobe** instalados (ex.: `winget install Gyan.FFmpeg`) ou caminho configurado na tela de **Configurações**.

## Desenvolvimento e Build `.exe`

### Instalar dependências em `.venv`

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev,gui,build]"
```

### Rodar a interface desktop em desenvolvimento

```powershell
.\.venv\Scripts\autoclip-gui.exe
```

### Compilar o executável (`dist\AutoClip\AutoClip.exe`)

```powershell
.\packaging\build.ps1
```

### Executar a suíte de testes

```powershell
.\.venv\Scripts\pytest.exe
```
