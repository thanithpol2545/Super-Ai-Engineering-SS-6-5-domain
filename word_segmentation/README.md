# Thai Word Segmentation — LST20

## Setup

1. Download `AIFORTHAI-LST20Corpus.tar.gz` จาก https://aiforthai.in.th/corpus.php (ต้อง login)
2. Extract ไว้ที่ `word_segmentation/data/LST20Corpus/`
   - ควรมี folders: `train/`, `eval/`, `test/` แต่ละ folder มี `.txt` files

## Run

```bash
python word_segmentation/solution.py
```

## Approach

- Character-level BIES tagging (B=Begin, I=Inside, E=End, S=Single)
- Features: character ordinal + character type ใน sliding window ±3
- Model: LightGBM multiclass classifier
- Metric: Word-level F1 (precision/recall ของ word boundaries)
