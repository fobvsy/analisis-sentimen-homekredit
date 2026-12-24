import io
import os
import re
import json
from collections import Counter
import numpy as np
import pandas as pd
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory,
)
from werkzeug.exceptions import RequestEntityTooLarge

app = Flask(__name__)
MAX_UPLOAD_MB = 4
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024  # Selaras batas payload Vercel Hobby (4.5 MB)
MAX_RESPONSE_BYTES = 3_800_000  # Jaga agar respons JSON tetap di bawah batas 4.5 MB Vercel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "model", "model_weights.npz")
TOKENIZER_PATH = os.path.join(BASE_DIR, "model", "tokenizer.json")
CONFIG_PATH = os.path.join(BASE_DIR, "model", "config.json")
EVAL_DIR = os.path.join(BASE_DIR, "evaluasi")
EVAL_PATH = os.path.join(EVAL_DIR, "hasil_evaluasi.json")
EVAL_PLOT_FILENAME = "evaluasi_model_lstm.png"

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
PREFERRED_TEXT_COLUMNS = [
    "komentar",
    "ulasan",
    "review",
    "reviews",
    "text",
    "teks",
    "comment",
    "comments",
    "content",
    "isi",
    "kalimat",
    "tweet",
    "pesan",
]

# Stopwords fungsional Bahasa Indonesia agar WordCloud menonjolkan kata bermakna
STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "pada", "dengan",
    "adalah", "saya", "aku", "nya", "ya", "yg", "ada", "sudah", "kalau", "jadi",
    "juga", "tapi", "saja", "lagi", "atau", "karena", "bisa", "mau", "apa", "kita",
    "kami", "anda", "akan", "dalam", "oleh", "sebagai", "saat", "pun", "sih", "kok",
    "lah", "dong", "yah", "deh", "nih", "aja", "dg", "dgn", "utk", "krn", "tp", "jg",
    "dr", "sdh", "udh", "udah", "dah", "kalo", "sy", "gw", "gue", "lu", "lo", "kan", "pas",
    "hanya", "sama", "terus", "lebih", "sangat", "banget", "sekali", "masih", "belum",
    "harus", "tidak", "jangan", "padahal", "buat", "malah", "kali", "hari", "bulan",
    "tahun", "orang", "punya", "pernah", "selalu", "tetap", "sekarang", "nanti",
    "sampai", "lewat", "baru", "cuma", "cuman", "emang", "memang", "bukan", "agar",
    "supaya", "jika", "bila", "ketika", "setelah", "sebelum", "semua", "setiap",
    "tiap", "para", "mereka", "dia", "kamu", "kalian", "sini", "situ", "sana",
    "gitu", "gini", "begitu", "begini", "kenapa", "gimana", "bagaimana", "kapan",
    "mana", "siapa", "berapa", "home", "credit", "hci", "aplikasi", "aplikasinya",
}

# Load bobot NumPy (hasil ekspor model BiLSTM Keras agar ringan di serverless Vercel)
_raw_weights = np.load(WEIGHTS_PATH)
WEIGHTS = {key: _raw_weights[key].astype(np.float32) for key in _raw_weights.files}
_raw_weights.close()

# Load tokenizer JSON langsung tanpa ketergantungan TensorFlow/Keras
with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
    _tok_raw = json.load(f)
_tok_cfg = _tok_raw["config"]
_word_index_raw = _tok_cfg["word_index"]
WORD_INDEX = json.loads(_word_index_raw) if isinstance(_word_index_raw, str) else _word_index_raw
OOV_TOKEN = _tok_cfg.get("oov_token")
OOV_INDEX = WORD_INDEX.get(OOV_TOKEN) if OOV_TOKEN else None
NUM_WORDS = _tok_cfg.get("num_words")
TOK_LOWER = bool(_tok_cfg.get("lower", True))
TOK_SPLIT = _tok_cfg.get("split", " ")
_TOK_FILTERS = _tok_cfg.get("filters", '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n')
TOK_TRANS_TABLE = str.maketrans({c: TOK_SPLIT for c in _TOK_FILTERS})

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

MAX_LEN = int(config["max_len"])
SLANG_DICT = config["slang_dict"]

eval_metrics = {}
if os.path.exists(EVAL_PATH):
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        eval_metrics = json.load(f)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def _run_lstm(
    x: np.ndarray,
    w_kernel: np.ndarray,
    w_rec: np.ndarray,
    bias: np.ndarray,
    go_backwards: bool = False,
) -> np.ndarray:
    batch_size, timesteps, _ = x.shape
    units = w_rec.shape[0]
    h = np.zeros((batch_size, units), dtype=np.float32)
    c = np.zeros((batch_size, units), dtype=np.float32)
    x_proj = np.matmul(x, w_kernel) + bias
    order = range(timesteps - 1, -1, -1) if go_backwards else range(timesteps)
    for t in order:
        z = x_proj[:, t, :] + np.matmul(h, w_rec)
        i = _sigmoid(z[:, :units])
        f = _sigmoid(z[:, units : 2 * units])
        c_hat = np.tanh(z[:, 2 * units : 3 * units])
        o = _sigmoid(z[:, 3 * units :])
        c = f * c + i * c_hat
        h = o * np.tanh(c)
    return h


def texts_to_padded_sequences(texts: list[str], maxlen: int = MAX_LEN) -> np.ndarray:
    out = np.zeros((len(texts), maxlen), dtype=np.int32)
    for row_idx, text in enumerate(texts):
        if TOK_LOWER:
            text = text.lower()
        text = text.translate(TOK_TRANS_TABLE)
        seq: list[int] = []
        for word in text.split(TOK_SPLIT):
            if not word:
                continue
            idx = WORD_INDEX.get(word)
            if idx is not None:
                if NUM_WORDS and idx >= NUM_WORDS:
                    if OOV_INDEX is not None:
                        seq.append(OOV_INDEX)
                else:
                    seq.append(idx)
            elif OOV_INDEX is not None:
                seq.append(OOV_INDEX)
            if len(seq) >= maxlen:
                break
        if seq:
            out[row_idx, : len(seq)] = seq
    return out


def predict_probabilities(padded: np.ndarray, batch_size: int = 128) -> np.ndarray:
    total = padded.shape[0]
    probs = np.empty(total, dtype=np.float32)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        x = WEIGHTS["emb"][padded[start:end]]
        h_fwd = _run_lstm(
            x,
            WEIGHTS["fwd_kernel"],
            WEIGHTS["fwd_rec"],
            WEIGHTS["fwd_bias"],
            go_backwards=False,
        )
        h_bwd = _run_lstm(
            x,
            WEIGHTS["bwd_kernel"],
            WEIGHTS["bwd_rec"],
            WEIGHTS["bwd_bias"],
            go_backwards=True,
        )
        h = np.concatenate([h_fwd, h_bwd], axis=-1)
        d1 = np.maximum(0.0, np.matmul(h, WEIGHTS["d1_kernel"]) + WEIGHTS["d1_bias"])
        d2 = _sigmoid(np.matmul(d1, WEIGHTS["d2_kernel"]) + WEIGHTS["d2_bias"])
        probs[start:end] = d2.reshape(-1)
    return probs


def clean_text(text: str) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|@\w+|#\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    words = text.split()
    normalized = [SLANG_DICT.get(w, w) for w in words]
    return re.sub(r"\s+", " ", " ".join(normalized)).strip()


def predict_sentiment(raw_text: str) -> dict:
    cleaned = clean_text(raw_text)
    if not cleaned:
        return {"error": "Teks tidak mengandung kata yang valid setelah preprocessing."}

    padded = texts_to_padded_sequences([cleaned], maxlen=MAX_LEN)
    prob_positif = float(predict_probabilities(padded)[0])
    prob_negatif = 1.0 - prob_positif

    sentimen = "Positif" if prob_positif >= 0.5 else "Negatif"
    confidence = prob_positif if prob_positif >= 0.5 else prob_negatif

    return {
        "teks_asli": raw_text,
        "teks_bersih": cleaned,
        "sentimen": sentimen,
        "confidence": round(confidence * 100, 2),
        "prob_positif": round(prob_positif * 100, 2),
        "prob_negatif": round(prob_negatif * 100, 2),
    }


def _get_extension(filename: str) -> str:
    return os.path.splitext((filename or "").strip())[1].lower()


def _read_uploaded_dataframe(file_storage, nrows=None) -> pd.DataFrame:
    filename = file_storage.filename or ""
    ext = _get_extension(filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Format berkas '{ext or 'tidak dikenal'}' tidak didukung. Gunakan file CSV (.csv) atau Excel (.xlsx / .xls)."
        )

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("Berkas yang diunggah kosong. Pilih berkas CSV atau Excel yang berisi data.")

    if ext == ".csv":
        last_err = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text_stream = io.StringIO(raw_bytes.decode(encoding))
                df = pd.read_csv(
                    text_stream,
                    sep=None,
                    engine="python",
                    nrows=nrows,
                )
                return df
            except Exception as exc:
                last_err = exc
        raise ValueError(f"Berkas CSV tidak dapat dibaca. Pastikan format delimiter valid ({last_err}).")

    engine = "openpyxl" if ext == ".xlsx" else "xlrd"
    try:
        return pd.read_excel(io.BytesIO(raw_bytes), engine=engine, nrows=nrows)
    except Exception as exc:
        raise ValueError(
            f"Berkas Excel tidak dapat dibaca. Pastikan berkas tidak rusak atau terproteksi kata sandi ({exc})."
        )


def _detect_text_column(df: pd.DataFrame, requested_col: str = "") -> str:
    columns = [str(c) for c in df.columns]
    if not columns:
        raise ValueError("Berkas tidak memiliki header kolom.")

    if requested_col:
        if requested_col in columns:
            return requested_col
        lower_map = {c.lower(): c for c in columns}
        if requested_col.lower() in lower_map:
            return lower_map[requested_col.lower()]
        raise ValueError(
            f"Kolom '{requested_col}' tidak ditemukan. Kolom yang tersedia: {', '.join(columns)}."
        )

    lower_map = {c.lower().strip(): c for c in columns}
    for candidate in PREFERRED_TEXT_COLUMNS:
        if candidate in lower_map:
            return lower_map[candidate]

    string_cols = [
        c for c in columns
        if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object
    ]
    if string_cols:
        best_col = max(
            string_cols,
            key=lambda c: df[c].dropna().astype(str).str.len().mean()
            if not df[c].dropna().empty
            else 0,
        )
        return best_col

    raise ValueError(
        "Tidak ditemukan kolom berisi teks ulasan pada berkas ini. Pastikan terdapat kolom teks (misalnya: komentar, ulasan, atau review)."
    )


def _extract_word_frequencies(cleaned_texts: list[str], top_n: int = 45) -> list[dict]:
    counter: Counter = Counter()
    for text in cleaned_texts:
        for word in text.split():
            if len(word) >= 3 and word not in STOPWORDS_ID:
                counter[word] += 1
    return [{"word": w, "count": int(c)} for w, c in counter.most_common(top_n)]


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    return jsonify({"error": f"Ukuran berkas melebihi batas maksimal {MAX_UPLOAD_MB} MB."}), 413


@app.route("/")
def index():
    model_info = {
        "vocab_size": config.get("vocab_size", 0),
        "max_len": MAX_LEN,
        "slang_count": len(SLANG_DICT),
        "has_eval_plot": os.path.exists(os.path.join(EVAL_DIR, EVAL_PLOT_FILENAME)),
    }
    return render_template("index.html", metrics=eval_metrics, model_info=model_info)


@app.route("/evaluasi/grafik")
def eval_plot():
    return send_from_directory(EVAL_DIR, EVAL_PLOT_FILENAME)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Masukkan teks ulasan terlebih dahulu."}), 400

    result = predict_sentiment(text)
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


@app.route("/api/batch-columns", methods=["POST"])
def api_batch_columns():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Pilih berkas CSV atau Excel terlebih dahulu."}), 400

    try:
        df_sample = _read_uploaded_dataframe(uploaded, nrows=25)
        columns = [str(c) for c in df_sample.columns]
        if not columns:
            return jsonify({"error": "Berkas tidak memiliki kolom yang terbaca."}), 400
        detected = _detect_text_column(df_sample)
        return jsonify({"columns": columns, "detected_column": detected})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Gagal membaca struktur berkas: {exc}"}), 400


@app.route("/api/batch-predict", methods=["POST"])
def api_batch_predict():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Pilih berkas CSV atau Excel terlebih dahulu."}), 400

    requested_col = (request.form.get("column") or "").strip()

    try:
        df = _read_uploaded_dataframe(uploaded)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Gagal memproses berkas: {exc}"}), 400

    if df.empty:
        return jsonify({"error": "Berkas tidak berisi baris data untuk dianalisis."}), 400

    df.columns = [str(c) for c in df.columns]

    try:
        text_col = _detect_text_column(df, requested_col)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    raw_series = df[text_col].fillna("").astype(str).tolist()
    cleaned_list = [clean_text(t) for t in raw_series]

    valid_indices = [i for i, c in enumerate(cleaned_list) if c]
    if not valid_indices:
        return jsonify(
            {
                "error": f"Kolom '{text_col}' tidak berisi teks ulasan yang valid setelah preprocessing."
            }
        ), 400

    valid_cleaned = [cleaned_list[i] for i in valid_indices]
    padded = texts_to_padded_sequences(valid_cleaned, maxlen=MAX_LEN)
    raw_probs = predict_probabilities(padded, batch_size=128)

    sentimen_col = ["Tidak Valid"] * len(raw_series)
    confidence_col = [None] * len(raw_series)
    prob_pos_col = [None] * len(raw_series)
    prob_neg_col = [None] * len(raw_series)

    pos_texts: list[str] = []
    neg_texts: list[str] = []
    pos_count = 0
    neg_count = 0
    conf_sum = 0.0

    for idx, prob_pos_val in zip(valid_indices, raw_probs):
        prob_pos = float(prob_pos_val)
        prob_neg = 1.0 - prob_pos
        is_pos = prob_pos >= 0.5
        label = "Positif" if is_pos else "Negatif"
        conf = prob_pos if is_pos else prob_neg

        sentimen_col[idx] = label
        confidence_col[idx] = round(conf * 100, 2)
        prob_pos_col[idx] = round(prob_pos * 100, 2)
        prob_neg_col[idx] = round(prob_neg * 100, 2)
        conf_sum += conf * 100

        if is_pos:
            pos_count += 1
            pos_texts.append(cleaned_list[idx])
        else:
            neg_count += 1
            neg_texts.append(cleaned_list[idx])

    out_df = df.copy()
    out_df["teks_bersih"] = cleaned_list
    out_df["sentimen_prediksi"] = sentimen_col
    out_df["confidence_persen"] = confidence_col
    out_df["prob_positif_persen"] = prob_pos_col
    out_df["prob_negatif_persen"] = prob_neg_col

    base_name = os.path.splitext(os.path.basename(uploaded.filename))[0]
    safe_base = re.sub(r"[^a-zA-Z0-9_-]+", "_", base_name).strip("_") or "hasil_sentimen"
    download_filename = f"{safe_base}_prediksi_sentimen.csv"
    csv_content = out_df.to_csv(index=False)

    total_rows = len(raw_series)
    valid_count = len(valid_indices)
    invalid_count = total_rows - valid_count
    avg_confidence = round(conf_sum / valid_count, 2) if valid_count else 0.0

    preview_rows = [
        {
            "row_number": i + 1,
            "teks_asli": raw_series[i],
            "teks_bersih": cleaned_list[i],
            "sentimen": sentimen_col[i],
            "confidence": confidence_col[i],
            "prob_positif": prob_pos_col[i],
            "prob_negatif": prob_neg_col[i],
        }
        for i in range(total_rows)
    ]

    payload = {
        "download_filename": download_filename,
        "csv_content": csv_content,
        "source_filename": os.path.basename(uploaded.filename),
        "selected_column": text_col,
        "available_columns": list(df.columns),
        "summary": {
            "total_rows": total_rows,
            "valid_rows": valid_count,
            "invalid_rows": invalid_count,
            "positif_count": pos_count,
            "negatif_count": neg_count,
            "positif_pct": round((pos_count / valid_count) * 100, 2) if valid_count else 0.0,
            "negatif_pct": round((neg_count / valid_count) * 100, 2) if valid_count else 0.0,
            "avg_confidence": avg_confidence,
        },
        "wordclouds": {
            "positif": _extract_word_frequencies(pos_texts, top_n=45),
            "negatif": _extract_word_frequencies(neg_texts, top_n=45),
        },
        "rows": preview_rows,
    }

    encoded_size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    if encoded_size > MAX_RESPONSE_BYTES:
        return jsonify(
            {
                "error": (
                    "Hasil prediksi terlalu besar untuk satu permintaan server. "
                    "Pecah berkas menjadi beberapa bagian yang lebih kecil lalu proses kembali."
                )
            }
        ), 413

    return jsonify(payload)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=os.environ.get("FLASK_DEBUG") == "1")
