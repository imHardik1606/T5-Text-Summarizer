# Text Summarizer App

A simple web application built with **FastAPI** and **Hugging Face Transformers** that uses the **T5 model** to generate concise summaries from dialogue or long text.

## Features
- **Data Training Pipeline**: Includes a Jupyter Notebook for data preprocessing and model training.
- **T5-based Summarization**: Uses a fine-tuned T5 model for high-quality text compression.
- **FastAPI Backend**: High-performance asynchronous API.
- **Jinja2 Templates**: Simple HTML interface for easy interaction.
- **Hardware Acceleration**: Automatically detects and uses CUDA (NVIDIA) or MPS (Apple Silicon) if available, falling back to CPU.

## Workflow

```mermaid
graph TD
    A[CSV Data] --> B[Notebook: Preprocessing]
    B --> C[Notebook: Model Training]
    C --> D[Saved Model Artifacts]
    D --> E[FastAPI /summarize Endpoint]
    E --> F[Data Cleaning / Regex]
    F --> G[T5 Tokenization]
    G --> H[Model Inference]
    H --> I[Return Summary JSON]
```

## Project Structure
```text
.
├── app.py                  # FastAPI application logic
├── index.html              # Frontend UI
├── text_summarizer.ipynb   # Data preprocessing & training pipeline
├── data/                   # Source .csv datasets for training
├── saved_summary_model/    # Local T5 model weights and tokenizer (output of notebook)
└── venv/                   # Python virtual environment
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone github.com/imHardik1606/T5-Text-Summarizer
   cd "Summarizer App"
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install fastapi uvicorn transformers torch jinja2 sentencepiece
   ```

4. **Add your model:**
   Place your fine-tuned T5 model files inside the `saved_summary_model/` folder.

## Running the App

Start the server using `uvicorn`:
```bash
uvicorn app:app --reload
```

Open your browser and navigate to `http://127.0.0.1:8000`.

## API Endpoints
- `GET /`: Serves the web-based UI.
- `POST /summarize`: Accepts a JSON body `{"dialogue": "your text here"}` and returns a summary.

## ROUGE Evaluation

Evaluate the already fine-tuned local checkpoint on the complete, held-out
SAMSum test split. This does not train or save model weights. From the project
root, install the evaluation dependencies into the project environment:

```powershell
.\venv\Scripts\Activate.ps1
pip install torch transformers sentencepiece rouge-score
python evaluate_rouge.py
```

By default, the script loads `saved_summary_model/`, reads
`data/samsum-test.csv`, and writes `rouge_results.json` and
`rouge_predictions.csv` in the project root. Use `--device cpu` or
`--device cuda` to select an inference device (`--device auto` selects CUDA
when available and CPU otherwise); use `--batch-size` to control inference
batching. The script checks the expected 819 test examples, unique IDs, split
isolation against train and validation, and exact prediction-to-reference ID
alignment. Empty generations and decoding failures stop evaluation with an
error rather than producing partial scores.
The repository does not include an upstream dataset checksum/version manifest;
the local CSVs have the standard SAMSum split sizes and disjoint IDs, but the
script cannot independently authenticate their upstream origin.

Notebook versions are available in [`notebook/`](./notebook/):
`evaluate_rouge.ipynb` embeds the evaluator and
`test_evaluate_rouge.ipynb` embeds its sanity tests. Run from the repository
root (or keep the notebook under the project so it can locate the data files).

The test dialogues and references use the notebook's normalization
(whitespace and HTML-tag cleanup, then lowercase). Dialogues are tokenized
with the training settings (max length 512, max-length padding, truncation);
references use the training target settings (max length 150, max-length
padding, truncation), with `-100` label padding restored before decoding.
Generation mirrors `app.py`: `num_beams=4`, `max_length=150`, and
`early_stopping=True`. Sampling is disabled (`do_sample=False`, the
Transformers default used by the API); `max_new_tokens` is not set.

ROUGE-1 measures unigram overlap, ROUGE-2 bigram overlap, and ROUGE-L
longest-common-subsequence overlap. The evaluator uses the recognized
`rouge-score` implementation with Porter stemming enabled and its default
case-insensitive tokenization. Corpus results use
`rouge_score.scoring.BootstrapAggregator`'s standard aggregate, reporting its
mid F1 estimate both as a 0–1 score and a percentage. The CSV includes each
example's F1 values alongside its ID, dialogue, normalized reference, and
generated summary. The JSON records the checkpoint, split, generation
settings, metric configuration, and relevant package versions.

**Scores:** Not reported yet. Evaluation has not completed in the current
environment because its Python environments do not have the required model
and metric packages installed. Run `python evaluate_rouge.py` successfully to
produce the measured results; no ROUGE values are assumed or hardcoded here.

## License
MIT
