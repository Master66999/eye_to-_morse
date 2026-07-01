"""Simple CLI to decode Morse sequences to text and speak them.

Usage examples:
  python morse_cli.py --decode "... --- ..."
  echo ".... . .-.. .-.. --- / .-- --- .-. .-.. -.." | python morse_cli.py --decode - --speak
  python morse_cli.py --encode "HELLO WORLD"
"""

import argparse
import sys

from morsecomm.utils import decode_morse_sequence, encode_text_to_morse
from morsecomm.tts import TTS


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--decode", help="Morse to text. Use '-' to read from stdin.")
    group.add_argument("--encode", help="Text to Morse.")
    parser.add_argument("--speak", action="store_true", help="Speak the output text.")
    args = parser.parse_args()

    tts = TTS()

    if args.decode is not None:
        if args.decode == "-":
            morse = sys.stdin.read()
        else:
            morse = args.decode
        text = decode_morse_sequence(morse)
        print(text)
        if args.speak:
            tts.say(text)
    else:
        morse = encode_text_to_morse(args.encode)
        print(morse)


if __name__ == "__main__":
    main()


