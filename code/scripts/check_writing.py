"""Check paper/main.tex against our writing rules.

Rules: no em dashes, no semicolons or colons in running text, sentences of at most 25 words (target mean 15-20),
plain words. Running text = abstract, section bodies and captions, with LaTeX commands, math, tabular content,
citations, references and URLs removed. Colons/semicolons inside math, tabulars, headings and labels are not counted.

Usage: python check_writing.py paper/main.tex
"""
import re
import sys

ADVANCED = ["leverage", "utilize", "utilise", "elucidate", "paramount", "facilitate", "approximately", "commence",
            "endeavor", "plethora", "myriad", "henceforth", "thereby", "wherein", "whereby", "notwithstanding",
            "aforementioned", "salient", "multifaceted", "paradigm", "landscape", "proliferation", "underscore",
            "delve", "pivotal", "intricate", "nuanced", "holistic", "robustly", "substantially", "fundamentally",
            "consequently", "furthermore", "moreover", "nevertheless", "heretofore", "ameliorate", "exacerbate"]


def running_text(src):
    body = src.split("\\begin{document}", 1)[1].split("\\bibliographystyle", 1)[0]
    body = re.sub(r"(?<!\\)%.*", "", body)
    body = re.sub(r"\\begin\{(tabular|tikzpicture|CCSXML)\}.*?\\end\{\1\}", " ", body, flags=re.S)
    # Environment boundaries, list items, captions and paragraph headings end a sentence.
    body = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?|\\item\b|\\caption\{|\\textbf\{|\n\s*\n", " ¶ ", body)
    body = re.sub(r"\\(section|subsection|subsubsection|paragraph|title|author|affiliation|ccsdesc|keywords|label|ref|cite|url|includegraphics|acmConference|institution|country)\*?(\[[^\]]*\])?\{[^{}]*\}", " ", body)
    body = re.sub(r"\$[^$]*\$", " X ", body)
    body = re.sub(r"\\\[.*?\\\]", " X ¶ ", body, flags=re.S)  # display math ends a sentence
    body = re.sub(r"\\(textbf|emph|textit|caption|footnote)\{", " ", body)
    body = re.sub(r"\\[a-zA-Z@]+\*?(\[[^\]]*\])?", " ", body)
    body = body.replace("~", " ").replace("{", " ").replace("}", " ").replace("\\&", "and")
    return re.sub(r"\s+", " ", body).strip()


def sentences(text):
    text = re.sub(r"\b(e\.g|i\.e|et al|vs|Fig|Eq|Sec|Tab|cf)\.", lambda m: m.group(0).replace(".", "§"), text)
    parts = []
    for chunk in text.split("¶"):
        parts += re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", chunk)
    return [s.replace("§", ".").strip() for s in parts if len(s.split()) >= 3]


if __name__ == "__main__":
    src = open(sys.argv[1]).read()
    text = running_text(src)
    sents = sentences(text)
    lens = [len(s.split()) for s in sents]
    long = [(n, s) for n, s in zip(lens, sents) if n > 25]
    em = len(re.findall(r"—|---", src.split("\\begin{document}", 1)[1]))
    semi = [s for s in sents if ";" in s]
    colon = [s for s in sents if re.search(r":(?!\d)", s)]
    adv = sorted({w for w in ADVANCED if re.search(rf"\b{w}\w*\b", text, re.I)})
    print(f"words {len(text.split())} | sentences {len(sents)} | mean length {sum(lens) / max(1, len(lens)):.1f} | max {max(lens)}")
    print(f"em dashes: {em} | sentences with semicolons: {len(semi)} | with colons: {len(colon)} | over 25 words: {len(long)}")
    print(f"advanced words: {adv if adv else 'none'}")
    for label, items in (("SEMICOLON", semi), ("COLON", colon)):
        for s in items:
            print(f"  [{label}] {s[:200]}")
    for n, s in long:
        print(f"  [LONG {n}] {s[:220]}")
