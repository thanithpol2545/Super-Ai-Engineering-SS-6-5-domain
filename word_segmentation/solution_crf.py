"""
Thai Word Segmentation — LST20
Model: CRF (Conditional Random Field) via sklearn-crfsuite
Metric: F1 Macro (B_WORD / I_WORD / E_WORD)
"""

import re, glob
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score, classification_report
import sklearn_crfsuite

DATA_DIR  = Path("word_segmentation/data/LST20_Corpus")
TEST_FILE = Path("word_segmentation/data/ws_test.txt")
OUT_DIR   = Path("word_segmentation")
WINDOW    = 4

LABEL2ID = {"B_WORD": 0, "I_WORD": 1, "E_WORD": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# ============================================================
# Thai character sets
# ============================================================
THAI_CONS  = set("กขฃคฅฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ")
THAI_VOW   = set("าิีึืุูเแโใไๆ็่้๊๋์ํๅ")
THAI_TONE  = set("่้๊๋")
THAI_DIGIT = set("๐๑๒๓๔๕๖๗๘๙")
THAI_LO, THAI_HI = 0x0E00, 0x0E7F

def get_char_class(ch):
    if ch in THAI_CONS:  return "cons"
    if ch in THAI_TONE:  return "tone"
    if ch in THAI_VOW:   return "vow"
    if ch in THAI_DIGIT: return "tdig"
    cp = ord(ch)
    if THAI_LO <= cp <= THAI_HI: return "thai"
    if ch.isdigit():  return "dig"
    if ch.isupper():  return "up"
    if ch.islower():  return "lo"
    if ch == " ":     return "sp"
    return "oth"

# ============================================================
# CRF feature function
# ============================================================
def char_features(chars, i, window=WINDOW):
    feats = {}
    for off in range(-window, window + 1):
        idx = i + off
        prefix = f"c[{off}]"
        if 0 <= idx < len(chars):
            ch = chars[idx]
            feats[f"{prefix}.char"] = ch
            feats[f"{prefix}.cls"]  = get_char_class(ch)
            feats[f"{prefix}.ord"]  = str(ord(ch))
        else:
            feats[f"{prefix}.char"] = "PAD"
            feats[f"{prefix}.cls"]  = "PAD"
        # bigram
        if off < window:
            idx2 = i + off + 1
            if 0 <= idx < len(chars) and 0 <= idx2 < len(chars):
                feats[f"bi[{off},{off+1}]"] = chars[idx] + chars[idx2]
    feats["BOS"] = str(i == 0)
    feats["EOS"] = str(i == len(chars) - 1)
    return feats

def sent_to_features(chars):
    return [char_features(chars, i) for i in range(len(chars))]

def sent_to_labels(words):
    labels = []
    for word in words:
        chs = list(word)
        n = len(chs)
        for i in range(n):
            if n == 1 or i == 0:   labels.append("B_WORD")
            elif i == n - 1:       labels.append("E_WORD")
            else:                  labels.append("I_WORD")
    return labels

# ============================================================
# Load data
# ============================================================
def load_split(split_dir):
    sentences = []
    for fpath in sorted(f for f in Path(split_dir).glob("*.txt") if not f.name.startswith("._")):
        with open(fpath, encoding="utf-8") as f:
            current = []
            for line in f:
                if line in ("", " ", "\n"):
                    if current:
                        sentences.append(current)
                        current = []
                else:
                    token = line.split("\t")[0]
                    if token:
                        current.append(token)
            if current:
                sentences.append(current)
    return sentences

print("Loading data...")
train_sents = load_split(DATA_DIR / "train")
eval_sents  = load_split(DATA_DIR / "eval")
print(f"  train: {len(train_sents):,}  eval: {len(eval_sents):,}")

# ============================================================
# Build CRF features
# ============================================================
print("Building CRF features...")

def sents_to_crf(sentences):
    X, y = [], []
    for words in sentences:
        chars = list("".join(words))
        X.append(sent_to_features(chars))
        y.append(sent_to_labels(words))
    return X, y

train_X, train_y = sents_to_crf(train_sents)
eval_X,  eval_y  = sents_to_crf(eval_sents)
print(f"  train sequences: {len(train_X):,}")

# ============================================================
# Train CRF
# ============================================================
print("\nTraining CRF...")
crf = sklearn_crfsuite.CRF(
    algorithm="lbfgs",
    c1=0.05,
    c2=0.05,
    max_iterations=200,
    all_possible_transitions=True,
)
crf.fit(train_X, train_y)
print("Done")

# ============================================================
# Evaluate
# ============================================================
eval_preds = crf.predict(eval_X)

# flatten
y_true = [l for seq in eval_y  for l in seq]
y_pred = [l for seq in eval_preds for l in seq]

f1 = f1_score(y_true, y_pred, average="macro", labels=["B_WORD","I_WORD","E_WORD"])
print(f"\nEval F1 (macro): {f1:.4f}")
print(classification_report(y_true, y_pred, labels=["B_WORD","I_WORD","E_WORD"]))

# ============================================================
# Predict test
# ============================================================
print("Predicting test...")
with open(TEST_FILE, encoding="utf-8") as f:
    test_text = f.read()

# split test into sentences by whitespace boundaries for CRF
# treat whole text as one sequence (split by newline if any)
test_chars = list(test_text)

# build features for full text
test_feats = sent_to_features(test_chars)
test_preds = crf.predict([test_feats])[0]

# extract non-whitespace
test_ids, test_labels = [], []
for i, (ch, pred) in enumerate(zip(test_text, test_preds)):
    if not ch.isspace():
        test_ids.append(i + 1)
        test_labels.append(pred)

sub = pd.DataFrame({"Id": test_ids, "Predicted": test_labels})

existing = glob.glob(str(OUT_DIR / "submission_v*.csv"))
nums = [int(re.search(r"v(\d+)", f).group(1)) for f in existing if re.search(r"v(\d+)", f)]
next_v = max(nums) + 1 if nums else 1
out_path = OUT_DIR / f"submission_v{next_v}.csv"
sub.to_csv(out_path, index=False)

print(f"\nSaved: {out_path}  shape={sub.shape}")
print(sub["Predicted"].value_counts())
print(f"Eval F1 (macro): {f1:.4f}")
