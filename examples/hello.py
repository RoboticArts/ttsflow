"""Speak a short greeting."""

import ttsflow as tts


def main():
    tts.initialize()
    try:
        operation = tts.speak("Hello! My name is Nano Atom.")
        operation.wait_for_completion()
        if not operation.result():
            raise RuntimeError("Speech failed or was cancelled")
    finally:
        tts.close()


if __name__ == "__main__":
    main()
