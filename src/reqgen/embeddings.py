"""Embeddings para a avaliação — réplica de get_encodings() (célula 44 do notebook).

Fiel ao original, inclusive nas peculiaridades:
  - o texto é passado em minúsculas (coluna clean_text);
  - BERT (bert-base-uncased): vetor [CLS], com padding="max_length" (512);
  - RoBERTa (roberta-base): média de last_hidden_state em TODAS as 512 posições,
    incluindo padding (o original não usa a attention mask na média);
  - terceiro componente: OpenAI text-embedding-3-large (ou um embedding local via Ollama,
    para a análise de sensibilidade).
Vetores ficam em cache SQLite (cache/embeddings.sqlite), chaveados por (encoder, texto).
"""
import os
import sqlite3

import numpy as np
import requests

from . import ROOT

CACHE_PATH = ROOT / "cache" / "embeddings.sqlite"


class EmbeddingCache:
    def __init__(self, path=CACHE_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (encoder TEXT, text TEXT, vec BLOB, PRIMARY KEY (encoder, text))")

    def get_many(self, encoder: str, texts: list[str]) -> dict:
        out = {}
        for i in range(0, len(texts), 500):
            chunk = texts[i:i + 500]
            q = f"SELECT text, vec FROM emb WHERE encoder=? AND text IN ({','.join('?' * len(chunk))})"
            for t, v in self.db.execute(q, [encoder, *chunk]):
                out[t] = np.frombuffer(v, dtype=np.float32)
        return out

    def put_many(self, encoder: str, items: dict):
        self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?, ?)",
                            [(encoder, t, np.asarray(v, dtype=np.float32).tobytes()) for t, v in items.items()])
        self.db.commit()


class HFEncoder:
    """BERT-[CLS] ou RoBERTa-mean, exatamente como no notebook."""

    def __init__(self, kind: str, device: str = "cpu", batch_size: int = 16):
        import torch
        from transformers import AutoModel, AutoTokenizer, BertModel, BertTokenizer
        self.torch, self.kind, self.device, self.batch_size = torch, kind, device, batch_size
        if kind == "bert":
            self.name = "bert-base-uncased"
            self.model = BertModel.from_pretrained(self.name).to(device).eval()
            self.tok = BertTokenizer.from_pretrained(self.name, clean_up_tokenization_spaces=True)
        elif kind == "roberta":
            self.name = "roberta-base"
            self.model = AutoModel.from_pretrained(self.name).to(device).eval()
            self.tok = AutoTokenizer.from_pretrained(self.name)
        else:
            raise ValueError(kind)

    def encode(self, texts: list[str]) -> list[np.ndarray]:
        out = []
        for i in range(0, len(texts), self.batch_size):
            inputs = self.tok(texts[i:i + self.batch_size], return_tensors="pt", max_length=512,
                              truncation=True, padding="max_length").to(self.device)
            with self.torch.no_grad():
                h = self.model(**inputs).last_hidden_state
            vecs = h[:, 0, :] if self.kind == "bert" else h.mean(dim=1)
            out += [v.cpu().numpy() for v in vecs]
        return out


class OpenAIEncoder:
    name = "openai:text-embedding-3-large"

    def __init__(self):
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(ROOT / ".env", override=True)
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def encode(self, texts: list[str]) -> list[np.ndarray]:
        out = []
        for i in range(0, len(texts), 256):
            resp = self.client.embeddings.create(model="text-embedding-3-large", input=texts[i:i + 256])
            out += [np.array(d.embedding) for d in resp.data]
        return out


class OllamaEncoder:
    def __init__(self, model: str):
        self.model, self.name = model, f"ollama:{model}"

    def encode(self, texts: list[str]) -> list[np.ndarray]:
        out = []
        for i in range(0, len(texts), 64):
            r = requests.post("http://127.0.0.1:11434/api/embed", timeout=600,
                              json={"model": self.model, "input": texts[i:i + 64]})
            r.raise_for_status()
            out += [np.array(v) for v in r.json()["embeddings"]]
        return out


def make_encoder(spec: str, device: str = "cpu"):
    if spec in ("bert", "roberta"):
        return HFEncoder(spec, device=device)
    if spec == "openai":
        return OpenAIEncoder()
    if spec.startswith("ollama:"):
        return OllamaEncoder(spec.split(":", 1)[1])
    raise ValueError(f"encoder desconhecido: {spec}")


def encoder_key(spec: str) -> str:
    return {"bert": "bert-base-uncased:cls", "roberta": "roberta-base:mean512",
            "openai": "openai:text-embedding-3-large"}.get(spec, spec)


def embed_texts(texts: list[str], specs: list[str], cache: EmbeddingCache, device: str = "cpu") -> dict:
    """Retorna {spec: {texto: vetor}} para os textos (já em minúsculas), usando o cache."""
    texts = list(dict.fromkeys(texts))
    result = {}
    for spec in specs:
        key = encoder_key(spec)
        have = cache.get_many(key, texts)
        missing = [t for t in texts if t not in have]
        if missing:
            print(f"  {key}: calculando {len(missing)} de {len(texts)} textos")
            enc = make_encoder(spec, device=device)
            new = dict(zip(missing, enc.encode(missing)))
            cache.put_many(key, new)
            have.update({t: np.asarray(v, dtype=np.float32) for t, v in new.items()})
        result[spec] = have
    return result
