from typing import Dict


MORSE_CODE: Dict[str, str] = {
    "A": ".-",
    "B": "-...",
    "C": "-.-.",
    "D": "-..",
    "E": ".",
    "F": "..-.",
    "G": "--.",
    "H": "....",
    "I": "..",
    "J": ".---",
    "K": "-.-",
    "L": ".-..",
    "M": "--",
    "N": "-.",
    "O": "---",
    "P": ".--.",
    "Q": "--.-",
    "R": ".-.",
    "S": "...",
    "T": "-",
    "U": "..-",
    "V": "...-",
    "W": ".--",
    "X": "-..-",
    "Y": "-.--",
    "Z": "--..",
    "1": ".----",
    "2": "..---",
    "3": "...--",
    "4": "....-",
    "5": ".....",
    "6": "-....",
    "7": "--...",
    "8": "---..",
    "9": "----.",
    "0": "-----",
    ".": ".-.-.-",
    ",": "--..--",
    "?": "..--..",
    "!": "-.-.--",
    "/": "-..-.",
    "(": "-.--.",
    ")": "-.--.-",
    "&": ".-...",
    ":": "---...",
    ";": "-.-.-.",
    "=": "-...-",
    "+": ".-.-.",
    "-": "-....-",
    "_": "..--.-",
    '"': ".-..-.",
    "'": ".----.",
    "$": "...-..-",
    "@": ".--.-.",
}


INVERSE_MORSE_CODE: Dict[str, str] = {v: k for k, v in MORSE_CODE.items()}


def decode_morse_sequence(sequence: str) -> str:
    """Decode a morse sequence like "... --- ..." or ".../.--" to text.

    Accepts space- or slash-separated symbols; words separated by 3 spaces or " / ".
    """
    if not sequence:
        return ""
    # normalize separators
    normalized = sequence.strip().replace("/", " /")
    tokens = normalized.split()
    decoded_chars = []
    for token in tokens:
        if token == "/":
            decoded_chars.append(" ")
            continue
        decoded_chars.append(INVERSE_MORSE_CODE.get(token, "?"))
    # collapse multiple spaces
    text = "".join(decoded_chars)
    return " ".join(text.split())


def encode_text_to_morse(text: str) -> str:
    if not text:
        return ""
    encoded = []
    for ch in text.upper():
        if ch == " ":
            encoded.append("/")
        elif ch in MORSE_CODE:
            encoded.append(MORSE_CODE[ch])
        else:
            encoded.append("?")
    return " ".join(encoded)


