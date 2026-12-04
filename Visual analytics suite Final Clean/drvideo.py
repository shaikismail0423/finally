"""
DrVideo: answer a question about a video (Ma et al., "DrVideo: Document Retrieval Based
Long Video Understanding").

Settings come from a .env file next to this script (see .env.example):
    QWEN_BASE_URL, QWEN_API_KEY, QWEN_VL_MODEL, QWEN_LLM_MODEL (optional)

Command line:
    python drvideo.py my_video.mp4 "What is the person doing?"

From other Python code:
    from drvideo import drvideo
    result = drvideo("my_video.mp4", "What is the person doing?")
    print(result["answer"])
"""

import argparse
import base64
import json
import os
import re

import cv2
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

BASE_URL = os.getenv("QWEN_BASE_URL")
API_KEY = os.getenv("QWEN_API_KEY")
VL_MODEL = os.getenv("QWEN_VL_MODEL")
LLM_MODEL = os.getenv("QWEN_LLM_MODEL") or VL_MODEL

EMBED_MODEL = "BAAI/bge-large-en-v1.5"

TOP_K = 5            # frames picked by retrieval (paper: 5 is best)
NUM_NEW_FRAMES = 3   # frames the agent may add per round (paper: N < K)
MAX_ROUNDS = 2       # agent rounds (paper: 2 is best)

missing = [name for name, value in [("QWEN_BASE_URL", BASE_URL), ("QWEN_API_KEY", API_KEY),
                                    ("QWEN_VL_MODEL", VL_MODEL)] if not value]
if missing:
    raise SystemExit(f"Missing in .env: {', '.join(missing)} (copy .env.example to .env and fill it in)")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
_bge = None   # loaded on first use, so importing this file is fast


# ----------------------------------------------------------------------------
# Talking to the models
# ----------------------------------------------------------------------------

def _clean(text):
    # some Qwen models write hidden reasoning in <think>...</think> before the answer
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def ask_llm(prompt):
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return _clean(response.choices[0].message.content)


def ask_vlm(image, prompt, max_words=300):
    image_url = "data:image/jpeg;base64," + base64.b64encode(image).decode()
    response = client.chat.completions.create(
        model=VL_MODEL,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": prompt},
        ]}],
        temperature=0,
        max_tokens=max_words,
    )
    return _clean(response.choices[0].message.content)


def read_json(text):
    match = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
    if match is None:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


def embed(texts):
    global _bge
    if _bge is None:
        _bge = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _bge.encode(texts, normalize_embeddings=True)


# ----------------------------------------------------------------------------
# Step 1: video -> document (paper Eq. 1)
# ----------------------------------------------------------------------------

def read_frames(video_path, fps=None):
    video = cv2.VideoCapture(video_path)
    video_fps = video.get(cv2.CAP_PROP_FPS) or 30
    duration = video.get(cv2.CAP_PROP_FRAME_COUNT) / video_fps
    if fps is None:
        # 1 frame / 2 s fits ~45 min in a 120k context; longer videos use 1 frame / 5 s
        fps = 0.5 if duration <= 45 * 60 else 0.2

    frames = []
    second = 0.0
    while second < duration:
        video.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ok, frame = video.read()
        if ok:
            height, width = frame.shape[:2]
            frame = cv2.resize(frame, (512, int(height * 512 / width)))
            _, jpg = cv2.imencode(".jpg", frame)
            frames.append(jpg.tobytes())
        second += 1 / fps

    video.release()
    return frames, duration, fps


CAPTION_PROMPT = "Describe this image in no more than 50 words. Focus on people, objects, actions and the scene."


def make_document(video_path, frames, fps, log=print):
    # captions are cached next to the video, so later questions on the same video are fast
    save_file = f"{video_path}.{fps}fps.captions.json"
    if os.path.exists(save_file):
        with open(save_file, encoding="utf-8") as f:
            return json.load(f)

    captions = []
    for i, frame in enumerate(frames):
        captions.append(ask_vlm(frame, CAPTION_PROMPT, max_words=100))
        log(f"captioned frame {i + 1}/{len(frames)}")

    with open(save_file, "w", encoding="utf-8") as f:
        json.dump(captions, f, ensure_ascii=False)
    return captions


def document_text(captions, notes):
    lines = []
    for number, caption in enumerate(captions, start=1):
        line = f"Frame {number}: {caption}"
        for note in notes.get(number, []):
            line += f" [{note}]"
        lines.append(line)
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Step 2: retrieval (paper Eq. 2)
# ----------------------------------------------------------------------------

def retrieve(question, captions, k=TOP_K):
    caption_vectors = embed(captions)
    question_vector = embed(["Represent this sentence for searching relevant passages: " + question])[0]
    scores = caption_vectors @ question_vector
    best = np.argsort(-scores)[:k]
    return sorted(int(i) + 1 for i in best)


# ----------------------------------------------------------------------------
# Step 3: augmentation (paper Eq. 3)
# ----------------------------------------------------------------------------

AUGMENT_PROMPTS = {
    "first": "If there are factual errors in the question, provide a precise description of the image; "
             "if not, proceed to answer the question: {question}",
    "A": "Describe this image in detail: people, objects, colors, text, actions and the scene.",
    "B": "Answer this question using the image. If the image cannot answer it, describe what is relevant. "
         "Question: {question}",
}


def augment(frames, notes, requests, question):
    for number, kind in requests.items():
        prompt = AUGMENT_PROMPTS[kind].format(question=question)
        answer = ask_vlm(frames[number - 1], prompt)
        label = "Detailed description" if kind == "A" else "Question-related detail"
        notes.setdefault(number, []).append(f"{label}: {answer}")


# ----------------------------------------------------------------------------
# Step 4: the agents (paper Sec. 3.4 and 3.5)
# ----------------------------------------------------------------------------

def video_intro(duration, num_frames):
    return (
        "You are given some language descriptions of a video along with a question about the video.\n"
        f"1. The video is {duration / 60:.1f} minutes long, containing a total of {num_frames} frames.\n"
        "2. Each sentence in these language descriptions represents the text description for a single frame.\n"
        "3. The format of each sentence is frame id: description. The frame id indicates the temporal "
        f"position of the frame, ranging from 1 to {num_frames}.\n"
    )


def planning_agent(intro, document, question, memory):
    prompt = f"""{intro}
Here are the descriptions of this video:
{document}

Here is the question: {question}
Here is the memory: {memory}

Your task is to determine whether these descriptions can answer the question accurately, reasonably, and without contradiction.
If yes, the confidence is 1 and give a reasonable explanation.
If no, the confidence is 0 and explain what frame information is missing, focusing on objects, humans, interactions, actions and scenes.
Reply in JSON like this: {{"confidence": "0 or 1", "explanation": "..."}}"""

    result = read_json(ask_llm(prompt)) or {}
    enough = str(result.get("confidence", "0")).strip() == "1"
    return enough, str(result.get("explanation", ""))


def interaction_agent(intro, document, question, memory, num_frames, retrieved, notes):
    prompt = f"""{intro}
Here are the descriptions of this video:
{document}

Here is the memory: {memory}
To answer the following question: {question}
These descriptions are insufficient and cannot answer this question accurately, reasonably, and without contradiction.
Your task is to determine which frame needs which type of information to answer the question.
The two types of information are:
A: Given an image, get a detailed description of the image.
B: Given an image, get a response to the above question (visual question answering).
Pick at most {NUM_NEW_FRAMES} frames between 1 and {num_frames}. Do not pick these frames: {retrieved}.
Reply in JSON like this: {{"frames": [{{"frame": 12, "type": "A"}}, {{"frame": 40, "type": "B"}}]}}"""

    result = read_json(ask_llm(prompt)) or {}
    picks = result.get("frames", []) if isinstance(result, dict) else result

    requests = {}
    for pick in picks:
        try:
            number = int(pick["frame"])
            kind = str(pick["type"]).upper()
        except (KeyError, ValueError, TypeError):
            continue
        label = "Detailed" if kind == "A" else "Question"
        already_have = any(note.startswith(label) for note in notes.get(number, []))
        if 1 <= number <= num_frames and number not in retrieved and kind in ("A", "B") and not already_have:
            requests[number] = kind
    return dict(list(requests.items())[:NUM_NEW_FRAMES])


def answer_agent(intro, document, question):
    prompt = f"""{intro}
Here are the descriptions of this video:
{document}

Please answer the following question: {question}

Please think step by step, then give a short, direct answer based only on the descriptions.
The confidence must be 1, 2 or 3 (3 = very sure).
Reply in JSON like this: {{"reasoning": "...", "answer": "...", "confidence": "2"}}"""

    reply = ask_llm(prompt)
    return read_json(reply) or {"answer": reply}


# ----------------------------------------------------------------------------
# The full pipeline (paper Algorithm 1)
# ----------------------------------------------------------------------------

def drvideo(video_path, question, fps=None, verbose=True):
    """Answer `question` about the video at `video_path`.

    Returns a dict with: answer, confidence, reasoning, retrieved_frames,
    looked_again_at, and document (the final text the LLM read).
    """
    log = print if verbose else (lambda *args: None)
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)

    frames, duration, fps = read_frames(video_path, fps)
    if not frames:
        raise ValueError(f"Could not read any frames from {video_path}")
    log(f"Video is {duration:.0f} s long, using {len(frames)} frames ({fps} fps)")

    captions = make_document(video_path, frames, fps, log)
    intro = video_intro(duration, len(frames))
    notes = {}

    retrieved = retrieve(question, captions)
    log(f"Retrieved frames: {retrieved}")
    augment(frames, notes, {number: "first" for number in retrieved}, question)
    memory = [f"Frames {retrieved} were retrieved as the key frames and given extra details."]

    looked_again_at = {}
    for round_number in range(1, MAX_ROUNDS + 1):
        document = document_text(captions, notes)
        enough, explanation = planning_agent(intro, document, question, memory)
        log(f"Round {round_number}: enough info = {enough}. {explanation}")
        if enough:
            break

        memory.append(explanation)
        requests = interaction_agent(intro, document, question, memory, len(frames), retrieved, notes)
        log(f"Round {round_number}: looking again at {requests}")
        if not requests:
            break
        augment(frames, notes, requests, question)
        looked_again_at.update(requests)
        memory.append(f"Frames {list(requests)} were given extra details.")

    final_document = document_text(captions, notes)
    result = answer_agent(intro, final_document, question)
    return {
        "answer": result.get("answer"),
        "confidence": result.get("confidence"),
        "reasoning": result.get("reasoning"),
        "retrieved_frames": retrieved,
        "looked_again_at": looked_again_at,
        "document": final_document,
    }


def main():
    parser = argparse.ArgumentParser(description="Answer a question about a video with DrVideo.")
    parser.add_argument("video", help="path to the video file")
    parser.add_argument("question", help="your question about the video (use quotes)")
    parser.add_argument("--fps", type=float, default=None,
                        help="frames per second to sample (default: 0.5, or 0.2 for videos over 45 min)")
    parser.add_argument("--quiet", action="store_true", help="only print the answer")
    parser.add_argument("--show-document", action="store_true", help="also print the final document")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()

    result = drvideo(args.video, args.question, fps=args.fps, verbose=not (args.quiet or args.json))

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.show_document:
        print("\n--- Final document ---\n" + result["document"])
    if args.quiet:
        print(result["answer"])
    else:
        print("\nAnswer:    ", result["answer"])
        print("Confidence:", result["confidence"])
        print("Reasoning: ", result["reasoning"])


if __name__ == "__main__":
    main()
