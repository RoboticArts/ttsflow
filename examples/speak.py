#!/usr/bin/env python3
"""Interactive text-to-speech example."""

import sys

import ttsflow as tts


def main():
    try:
        print("TTSFlow")
        tts.initialize()
        while True:
            text = input("Enter text: ")
            if text.strip().lower() == "exit":
                break
            if not text.strip():
                continue
            operation = tts.speak(text)
            operation.wait_for_completion()
            if not operation.result():
                print("Speech failed or was cancelled", file=sys.stderr)
    except (KeyboardInterrupt, EOFError):
        pass
    except Exception as error:
        print(f"TTS error: {error}", file=sys.stderr)
        return 1
    finally:
        tts.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
