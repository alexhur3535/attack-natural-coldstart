"""E9. bge-m3 dense embeddings of technique texts. Runs in the separate env
`krease-emb` (torch 2.6, sentence-transformers 4.1), not in the TF env.

usage.
  EMB=<conda root>/envs/krease-emb/bin/python
  $EMB -I src/knowledge/embed_bge.py download <model_dir>
  $EMB -I src/knowledge/embed_bge.py encode <model_dir> data/processed/tech_texts.json data/processed/tech_emb_bge_m3.npz
Model BAAI/bge-m3 pinned to revision 5617a9f61b028005a4858fdac845db406aefb181. Only the
dense-embedding files are fetched (no ONNX, ColBERT or sparse heads). Weights are a
pickle file, loaded by transformers with torch.load(weights_only=True) under torch 2.6.
"""
import json
import sys

REPO, REV = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"
FILES = ["config.json", "config_sentence_transformers.json", "modules.json", "1_Pooling/config.json",
         "sentence_bert_config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "sentencepiece.bpe.model"]

cmd = sys.argv[1]
if cmd == "download":
    from huggingface_hub import snapshot_download
    p = snapshot_download(REPO, revision=REV, allow_patterns=FILES, local_dir=sys.argv[2])
    print("downloaded to", p)
elif cmd == "encode":
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    model_dir, src, dst = sys.argv[2:5]
    items = json.load(open(src))
    m = SentenceTransformer(model_dir, device="cuda" if torch.cuda.is_available() else "cpu",
                            trust_remote_code=False)
    m.max_seq_length = 1024
    E = m.encode([x["text"] for x in items], batch_size=16, normalize_embeddings=True,
                 show_progress_bar=False, convert_to_numpy=True)
    ntok = [len(m.tokenizer(x["text"])["input_ids"]) for x in items]
    np.savez_compressed(dst, E=E.astype(np.float32), tids=np.array([x["tid"] for x in items]),
                        n_tokens=np.array(ntok))
    print("wrote", dst, E.shape, "texts over 1024 tokens", sum(t > 1024 for t in ntok),
          "torch", torch.__version__, "repo", REPO, REV)
else:
    sys.exit(__doc__)
