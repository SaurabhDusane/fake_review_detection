# Fake News Video Detection (prototype)

An early prototype of a system for spotting misinformation in videos. It lays out the main parts: a model that looks at frames and text together, similar-video search, an API, evaluation code and a monitoring dashboard.

**It doesn't detect fake news yet.** The model is untrained and stops with an error before it reaches a result, so there are no accuracy figures. The demo API returns made-up answers. (Despite the repository's name, it is about news videos, not reviews.)

## What's here

| Part | File | State |
| --- | --- | --- |
| Detection model | `models/detector.py` | Samples frames with OpenCV, captions them with BLIP, and combines CLIP and sentence embeddings in a classifier. Untrained, and fails on its first pass (see below). |
| Similar-video search | `models/retrieval.py` | Image and text embeddings, a FAISS index and SQLite storage. The audio part is a placeholder that returns random numbers. |
| Prompts and fine-tuning | `models/prompt_engineering.py` | Five prompt templates, text augmentation and fine-tuning code. Prompts are scored against a stand-in that counts words, not a language model. |
| Evaluation | `evaluation/framework.py` | Accuracy, precision, recall, F1 and AUC, with charts. Cross-validation is a placeholder that scores random predictions. |
| Full API | `api/main.py` | FastAPI endpoints for uploads, URLs, batches, history and metrics. Depends on the model above. No login or rate limiting. |
| Demo API | `simple_api.py` | Runs without the model. **Its answers are made up from the file name.** |
| Monitoring | `monitoring/dashboard.py` | Streamlit dashboard for system and detection metrics, with alert rules. |

## Try the demo API

It shows the shape of a request and a response, nothing more.

```bash
pip install fastapi uvicorn python-multipart
python simple_api.py
```

In a second terminal:

```bash
curl -F "file=@clip.mp4;type=video/mp4" http://localhost:8000/detect
```

The same file can come back as fake or real after a restart, because the answer isn't based on the video. Interactive documentation is at `http://localhost:8000/docs`.

## Known problems

1. **The detector's layers don't fit together.** The image layer expects 768 values and CLIP supplies 512. Frames and captions are joined although there can be a different number of each. The attention layer expects 1,280 values per frame and receives 2.
2. **There is no training data, trained model or benchmark** in this repository.
3. **The fine-tuning comparison isn't real yet.** Its baseline accuracy is a fixed 0.75, and one of the two scores it compares is a loss, not an accuracy.
4. **Not tested:** the Docker setup, similar-video search and the monitoring dashboard. There is no AWS deployment code.

`DEPLOYMENT.md` describes the intended setup and refers to some files that don't exist yet.

## Next steps

- [ ] Fix the detector so one video passes through from start to finish
- [ ] Choose a public dataset of labelled news videos and train on it
- [ ] Replace the placeholder cross-validation and report results on held-out videos
- [ ] Remove the made-up answers from the demo API
- [ ] Add automated tests and a login for the full API

## Built with

Python, PyTorch, Hugging Face Transformers, Sentence Transformers, OpenCV, FAISS, FastAPI, Streamlit, Prometheus and Docker.

## License

MIT. See [LICENSE](LICENSE).
