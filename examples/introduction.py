"""Speak an introduction with natural pauses between sentences."""

import time

import ttsflow as tts


# Each value is the pause in seconds after the sentence has finished playing.
SENTENCES = [
    ("Hello! My name is Nano Atom.", 0.55),
    ("I'm still learning about the world.", 0.5),
    ("There are so many things I don't understand yet.", 0.65),
    ("Sometimes, I make mistakes.", 0.5),
    ("But that's okay, isn't it?", 0.75),
    ("I think the world is a little nicer when we help each other.", 0.65),
    ("I may be a small robot, but there's so much I want to discover.", 0.75),
    ("And... maybe we can discover it together.", 0.9),
    ("What do you think?", 0.0),
]


def main():
    tts.initialize()
    try:
        for text, pause in SENTENCES:
            operation = tts.speak(text)
            operation.wait_for_completion()
            if not operation.result():
                raise RuntimeError("Speech failed or was cancelled")
            if pause:
                time.sleep(pause)
    finally:
        tts.close()


if __name__ == "__main__":
    main()
