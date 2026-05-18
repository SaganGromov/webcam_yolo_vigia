# webcam_yolo_vigia

Sistema em Python para vigilância por webcam com detecção de movimento e detecção de pessoas/animais usando YOLOv8. O projeto captura frames da câmera, salva imagens com timestamp quando há movimento ou detecções relevantes, e emite avisos por voz em português usando Google TTS.

## Funcionalidades

- Detecção de pessoas, gatos e cachorros com `yolov8n.pt`
- Detecção de movimento com OpenCV
- Salvamento automático de frames em diretórios separados
- Avisos sonoros em português via `gTTS`, `ffmpeg` e `ffplay`
- Modo com interface gráfica usando Tkinter
- Modo headless para execução sem janela
- Script auxiliar para auto-commit e push de imagens/logs gerados

## Arquivos principais

- `GUI_webcam.py`: versão com interface gráfica para visualizar a webcam.
- `headless.py`: versão para rodar em terminal/servidor sem GUI.
- `tts_player.py`: geração e reprodução de áudio com Google TTS.
- `auto_commit.sh`: monitora alterações, faz commit e envia para o GitHub.
- `yolov8n.pt`: modelo YOLOv8 Nano usado nas detecções.

## Requisitos

- Python 3
- Webcam disponível
- OpenCV
- Ultralytics YOLO
- Pillow
- gTTS
- `ffmpeg` e `ffplay` instalados no sistema

## Instalação

```bash
pip install opencv-python ultralytics pillow gtts
```

Também instale o FFmpeg no sistema operacional para permitir o ajuste de velocidade e reprodução do áudio.

## Uso

Para executar com interface gráfica:

```bash
python GUI_webcam.py
```

Para executar em modo headless:

```bash
python headless.py
```

Os frames e logs são criados automaticamente em:

```text
motion_frames_detected/
person_frames_detected/
logs/motion_logs/
logs/person_logs/
```

## Auto-commit

O script `auto_commit.sh` faz commit e push automáticos das alterações detectadas no repositório configurado em `REPO_PATH`.

```bash
chmod +x auto_commit.sh
./auto_commit.sh
