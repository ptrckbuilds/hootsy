"""The web server: receives uploads and questions, checks them, and sends back replies."""

import os
import tempfile
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from . import chunker, config, extract, images, llm, rag, store

app = FastAPI(title="Hootsy, your chapter tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")
IMAGES = images.load_images()


@app.exception_handler(llm.ModelUnavailable)
def model_unavailable(request, error):
    return JSONResponse(status_code=503, content={"detail": str(error)})


def _load_topic(topic_id: str):
    try:
        topic = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if topic is None:
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    return topic


@app.get("/", include_in_schema=False)
def home():
    return FileResponse("static/index.html")


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    limit = config.MAX_PDF_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The PDF is larger than {config.MAX_PDF_MB} MB.")
    if not data.startswith(b"%PDF"):  # check the content, since a file name can lie
        raise HTTPException(400, "This file is not a real PDF.")

    topic_id = store.topic_id_for(data)
    topic = store.load(topic_id)
    if topic is None:
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "chapter.pdf")
            with open(path, "wb") as f:
                f.write(data)
            try:
                pages = extract.extract_pages(path)
            except ValueError as error:
                raise HTTPException(422, str(error))
        chunks = chunker.chunk_pages(pages)
        vectors = llm.embed_documents([chunker.text_to_embed(c) for c in chunks])
        store.save(topic_id, chunks, vectors)
        topic = (chunks, vectors)

    chunks = topic[0]
    pages = {p for c in chunks for p in c["pages"]}
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}


Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)
]


class PreviousTurn(BaseModel):
    question: Question
    answer: Annotated[str, StringConstraints(max_length=4000)]


class ChatRequest(BaseModel):
    topicId: str
    question: Question
    previous: PreviousTurn | None = None  # the last question and answer, for follow-ups


@app.post("/chat")
def chat(request: ChatRequest):
    chunks, vectors = _load_topic(request.topicId)
    previous = request.previous.model_dump() if request.previous else None
    result = rag.answer(request.question, chunks, vectors, previous)
    image = None
    if result["grounded"]:
        image = images.pick_image(result["search_text"], result["answer"], IMAGES)
    return {
        "answer": result["answer"],
        "image": image,
        "sources": result["sources"],
        "followUpTo": result["follow_up_to"],
        "debug": {"top_score": round(result["top_score"], 3)},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    _load_topic(topic_id)
    return IMAGES
