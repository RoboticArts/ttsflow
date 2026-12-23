![Python](https://img.shields.io/badge/python-3.12%2B-blue?logo=python&logoColor=white) [![Release](https://img.shields.io/github/v/release/roboticarts/ttsflow?include_prereleases)](https://github.com/RoboticArts/ttsflow/releases)

# TTSFlow

A Python library for text-to-speech execution, with queued speech, cancellation,
callbacks, optional audio effects and direct playback. Piper is the current
synthesis engine.

## Installation

Requires Python 3.12 or later. Install the required system dependencies on Ubuntu:

```bash
sudo apt update
sudo apt install -y git python3-venv libportaudio2 libsox3
```

Create a workspace and activate a shared Python virtual environment:

```bash
mkdir -p ~/workspace
cd ~/workspace
python3 -m venv .venv
source .venv/bin/activate
```

Clone and install TTSFlow:

```bash
git clone https://github.com/RoboticArts/ttsflow.git
python -m pip install ./ttsflow
```

Your workspace will look like this:

```text
workspace/
├── .venv/
└── ttsflow/
```

For development, use an editable installation instead:

```bash
python -m pip install -e ./ttsflow
```

## Quick Start

Run the interactive example:

```bash
cd ttsflow
python3 examples/speak.py
```

Enter any text to hear it spoken. The default voice model
(`en_US-ryan-medium`) will be downloaded automatically on the first run.
Subsequent runs work offline. Type `exit` or press Ctrl+C to quit.

## Examples

```bash
python3 examples/hello.py
python3 examples/introduction.py
```

## Python API

### Synchronous

```python
import ttsflow as tts

tts.initialize()
try:
    operation = tts.speak("Hello!")
    operation.wait_for_completion()
    print(operation.result())
finally:
    tts.close()
```

### Asynchronous and cancellation

```python
operation = tts.speak("Hello!")
operation.on_feedback(lambda feedback: print(feedback))
operation.on_result(lambda result: print(result))

operation.cancel()
operation.wait_for_completion()
```

Speech requests are processed in order. `speak()` returns an operation immediately.

| Method | Description |
|---|---|
| `wait_for_completion(timeout=None)` | Wait for completion. An expired timeout raises `TimeoutError`. |
| `result()` | Return `None` while incomplete, `True` on success or `False` on failure or cancellation. |
| `on_feedback(callback)` | Receive elapsed time in seconds every 0.5 seconds while the operation is incomplete. |
| `on_result(callback)` | Receive the final boolean result. |
| `cancel()` | Request cooperative cancellation. |

Call `close()` to release resources and cancel outstanding speech. Execution errors
are logged.

## Configuration

The packaged `ttsflow/config.yaml` contains the default settings:

```yaml
engine:
  type: piper
  model: en_US-ryan-medium
  show_download_messages: true

voice:
  noise_scale: 0.667
  noise_w: 1.0
  length_scale: 1.25

audio_effects:
  enabled: true
  pitch: 200
  tempo: 0.98
  treble: -2
  bass: 2
  tremolo:
    frequency: 35
    depth: 8

audio:
  device: null
  sample_rate: null
  volume: 1.0
```

Set `audio_effects.enabled` to `false` for unprocessed voice. Set `audio.device`
to an output device index or name, or leave it null for the system default.
Run `python -m sounddevice` to list audio devices.

Leave `audio.sample_rate` null to use the model's sample rate whenever the
output device supports it. Otherwise, TTSFlow uses the device's default sample
rate and resamples the audio automatically. Set `audio.sample_rate` to a positive
integer (for example, `48000`) to request a specific playback rate in Hz. An
unsupported requested rate raises an error during initialization. Resampling
also works when audio effects are disabled.

### Models

Named Piper voices are stored in `~/.cache/ttsflow/models/piper/` (or
`$XDG_CACHE_HOME/ttsflow/models/piper/` when set). The model and its companion
`.onnx.json` file are downloaded if either is missing or empty. The models are
shared across Python environments.
Set `engine.show_download_messages` to `false` to hide download messages.

To use a local model with the default settings:

```python
tts.initialize(model_path="/path/to/voice.onnx")
```

Keep the matching `voice.onnx.json` next to it. An explicit local model must
already exist.

To customize other settings, copy the packaged YAML and pass its location:

```python
tts.initialize("/path/to/config.yaml")
```

Relative model file paths in a custom YAML are resolved relative to that YAML.
An explicitly supplied `model_path` takes precedence. Call `tts.close()` before
changing configuration.

## Architecture

```mermaid
flowchart TD
    A(Application) --> B(["operation = tts.speak(text)"])
    B --> N(["tts.speak(text)"]) --> C
    B --> O([operation])

    subgraph ttsflow
        C("<b>manager.py</b><br/>FIFO queue and execution")
        Q(["config.yaml"]) --> D("<b>config.py</b><br/>Default settings")
        D -.-> C
        C --> F([Text])
        F --> G("<b>engine.py</b><br/>Speech synthesis")
        G --> H([PCM audio])
        H --> I("<b>effects.py</b><br/>Optional audio post-processing")
        I --> J([Processed PCM])
        J --> K("<b>player.py</b><br/>Audio playback")
        C --> P(["Create operator<br/>Final result"])
        P --> E("<b>operator.py</b><br/>Sync / async control")
    end

    O <--> E
    K --> M(Speaker)
    N ~~~ Q
    O ~~~ Q

    classDef file fill:#e3f2fd,stroke:#bcd3e6,color:#17466b
    classDef data fill:#f1f8fd,stroke:#d2e3f0,color:#17466b
    classDef external fill:#f2f2f2,stroke:#d0d0d0,color:#333
    class C,D,E,G,I,K file
    class B,F,H,J,N,O,P,Q data
    class A,M external
    style ttsflow fill:#f5f5f5,stroke:#ddd,color:#333
    linkStyle default stroke:#94a3b8,stroke-width:1.2px
    linkStyle 16,17 stroke:transparent,stroke-width:0px

```

The manager queues each speech request with its `Operator` and records its
result when execution ends. The application uses the operator to wait, cancel,
receive feedback and retrieve the final result. Piper handles synthesis,
`sox-effects` applies optional effects, and `sounddevice` handles playback.
When effects are disabled, PCM audio passes directly to the player. The player
uses SoX for sample rate conversion whenever the playback and model rates differ.

## Tests

From the repository directory, with the environment activated:

```bash
python -m unittest discover -s tests -v
```

The tests use fake models and audio devices, with a native SoX check when
libsox is available. Model tests do not require downloaded voices or internet
access.

## AI Transparency

TTSFlow was developed using an AI-assisted workflow with OpenAI Codex.

The author defined the requirements and software architecture,
directed the implementation, and validated the resulting software.

OpenAI Codex generated the initial source code and automated tests.

## License

This project is licensed under the [MIT License](LICENSE).
