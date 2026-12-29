#!/usr/bin/env python3
"""Makes qwen4-dirs.f32 or nano-dirs.f32 for TIGWELD_SPLIT_HEAD from your own chats or texts.

The file holds the 16 directions with the most energy of the inputs of the output matrix. They come from a running llama-server that has
the model loaded with --embeddings --pooling none. Everything stays between this script and that server. The result has 16 rows of n_embd
float32 values and no text, but it is computed from your texts: think about that before you give it to somebody else.

  scripts/tigweld/make_dirs.py nano-dirs.f32 my-chats/ notes.md

Inputs are files or folders. .json and .jsonl files are searched for chats (lists named "messages" whose entries have "role" and "content"),
which get the chat template of the model. All other files are read as plain text. Needs Python with numpy.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import numpy as np

N_DIRS = 16


def post(url: str, path: str, body: dict[str, Any]) -> Any:
    request = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=3600) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: {e.read().decode(errors='replace')}")
    except urllib.error.URLError as e:
        sys.exit(f"no answer from {url}: {e.reason}")


def find_chats(data: Any) -> Iterator[list[dict[str, str]]]:
    if isinstance(data, list):
        for x in data:
            yield from find_chats(x)
    elif isinstance(data, dict):
        chat = []
        for m in data["messages"] if isinstance(data.get("messages"), list) else []:
            if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
                continue
            content = m.get("content")
            if isinstance(content, list):  # parts: only the text
                content = "\n".join(p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
            if isinstance(content, str) and content.strip():
                chat.append({"role": m["role"], "content": content})
        if chat:
            yield chat
        else:
            for x in data.values():
                yield from find_chats(x)


def read_texts(url: str, paths: list[Path]) -> Iterator[str]:
    for top in paths:
        for path in sorted(p for p in top.rglob("*") if p.is_file()) if top.is_dir() else [top]:
            text = path.read_text(errors="replace")
            if "\0" in text:
                print(f"{path}: not a text, left out")
            elif path.suffix in (".json", ".jsonl"):
                try:
                    data = [json.loads(x) for x in text.splitlines() if x.strip()] if path.suffix == ".jsonl" else json.loads(text)
                except json.JSONDecodeError as e:
                    print(f"{path}: {e}, left out")
                    continue
                chats = list(find_chats(data))
                print(f"{path}: {len(chats)} chats")
                for chat in chats:
                    yield post(url, "/apply-template", {"messages": chat})["prompt"]
            elif text.strip():
                yield text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="the file to write")
    parser.add_argument("inputs", type=Path, nargs="+", help="files or folders with chats or texts")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--blocks", type=int, default=48, help="number of blocks, spread evenly over all inputs")
    parser.add_argument("--block", type=int, default=512, help="tokens per block, at most the -ub of the server")
    args = parser.parse_args()

    tokens: list[int] = []
    for text in read_texts(args.url, args.inputs):
        tokens += post(args.url, "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
    n_all = len(tokens)//args.block
    if n_all == 0:
        sys.exit(f"only {len(tokens)} tokens, less than one block")
    picks = [i*n_all//min(args.blocks, n_all) for i in range(min(args.blocks, n_all))]
    print(f"{len(tokens)} tokens, {len(picks)} blocks of {args.block} are used")

    energy: Any = 0.0
    n_rows = 0
    for i, pick in enumerate(picks):
        block = tokens[pick*args.block:(pick + 1)*args.block]
        rows = np.array(post(args.url, "/embeddings", {"input": block})[0]["embedding"], np.float64)
        if rows.ndim != 2 or len(rows) != len(block):
            sys.exit(f"{rows.shape} values for {len(block)} tokens: start the server with --embeddings --pooling none")
        energy = energy + rows.T @ rows
        n_rows += len(rows)
        print(f"\rblock {i + 1} of {len(picks)}", end="", flush=True)
    print()
    n_embd = len(energy)
    if n_rows < 4*n_embd:
        print(f"warning: only {n_rows} tokens for {n_embd} values, more text gives better directions")

    values, vectors = np.linalg.eigh(energy)  # the smallest first
    vectors[:, ::-1][:, :N_DIRS].T.astype("<f4").tofile(args.out)
    print(f"{args.out}: {N_DIRS} directions of {n_embd} values, {values[::-1][:N_DIRS].sum()/values.sum():.1%} of the energy")


if __name__ == "__main__":
    main()
