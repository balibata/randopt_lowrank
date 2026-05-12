"""LVBench dataset handler - Long Video Understanding Benchmark (Multiple Choice QA)."""
import json
import os
import re
from typing import Dict, List, Optional

from .base import DatasetHandler

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Map int index → letter choice
_IDX_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}
_LETTER_TO_IDX = {v: k for k, v in _IDX_TO_LETTER.items()}

# Default directories (relative to project root)
_DEFAULT_VIDEO_DIR = "data/lvbench/videos"
_DEFAULT_SUBTITLE_DIR = "data/lvbench/subtitles"


class LVBenchHandler(DatasetHandler):
    """Handler for the LVBench long-video understanding benchmark.

    Each sample is a multiple-choice question (4–5 candidates) grounded
    in a long YouTube video.  We support three input modes:

    1. **text-only**  – question + candidates only (no video/subtitle).
    2. **subtitle**   – question + candidates + subtitle text loaded from
                        the JSON subtitle file in *subtitle_dir*.
    3. **multimodal** – question + candidates + video frames, used when
                        a VLM backbone and a *video_dir* are provided.
                        (Frame sampling is left to the model's processor;
                        we just embed the video path in the message.)

    The mode is chosen automatically at load time based on what is found
    on disk, following the same pattern as the GQA handler.
    """

    name = "lvbench"
    default_train_path = "data/lvbench/train.json"
    default_test_path = "data/lvbench/val.json"
    default_max_tokens = 512
    has_video = False   # set during load_data
    has_subtitle = False

    # -------------------------------------------------------------------------
    # Data loading
    # -------------------------------------------------------------------------

    def load_data(
        self,
        path: str,
        split: str = "train",
        max_samples: Optional[int] = None,
        start_index: int = 0,
        video_dir: Optional[str] = None,
        subtitle_dir: Optional[str] = None,
    ) -> List[Dict]:
        """Load LVBench from a JSON file.

        The JSON is a list of objects with at minimum:
            video_id, question, candidates, correct_choice, id
        Optionally: subtitle_path, video_path, topic_category,
                    question_category, level.

        Args:
            path: Path to the JSON file.
            split: "train" or "test" (for logging only).
            max_samples: Cap the number of returned samples.
            start_index: Skip this many items from the top.
            video_dir: Directory containing ``<video_id>.mp4`` files.
                       Falls back to *_DEFAULT_VIDEO_DIR*.
            subtitle_dir: Directory containing subtitle JSON files.
                          Falls back to directory of *path* / "subtitles",
                          then *_DEFAULT_SUBTITLE_DIR*.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"LVBench data not found: {path}.\n"
                "Download it from https://huggingface.co/datasets/THUDM/LVBench"
            )

        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        # Resolve directories
        data_dir = os.path.dirname(path)
        if video_dir is None:
            video_dir = os.path.join(data_dir, "videos")
            if not os.path.isdir(video_dir):
                video_dir = _DEFAULT_VIDEO_DIR
        if subtitle_dir is None:
            subtitle_dir = os.path.join(data_dir, "subtitles")
            if not os.path.isdir(subtitle_dir):
                subtitle_dir = _DEFAULT_SUBTITLE_DIR

        # Probe availability
        videos_available = self._probe_exists(raw[:5], video_dir, "video_id", ".mp4")
        subtitles_available = self._probe_exists(raw[:5], subtitle_dir, "subtitle_path", "")

        task_datas = []
        with_video, with_sub, missing_video, missing_sub = 0, 0, 0, 0

        for idx, row in enumerate(raw):
            if idx < start_index:
                continue

            question = row["question"]
            candidates = row["candidates"]        # list of strings
            correct_idx = int(row["correct_choice"])
            correct_letter = _IDX_TO_LETTER.get(correct_idx, str(correct_idx))
            video_id = row.get("video_id", "")
            item_id = row.get("id", f"{video_id}_{idx}")

            # Build choice string: "A. xxx\nB. yyy\n..."
            choices_str = "\n".join(
                f"{_IDX_TO_LETTER[i]}. {c}" for i, c in enumerate(candidates)
            )
            letters = ", ".join(_IDX_TO_LETTER[i] for i in range(len(candidates)))

            # ---- subtitle loading ----------------------------------------
            subtitle_text = ""
            if subtitles_available:
                sub_path = row.get("subtitle_path", "")
                sub_full = os.path.join(subtitle_dir, sub_path) if sub_path else ""
                if sub_full and os.path.exists(sub_full):
                    subtitle_text = self._load_subtitle(sub_full)
                    with_sub += 1
                else:
                    missing_sub += 1

            # ---- build prompt --------------------------------------------
            if subtitle_text:
                text_prompt = (
                    f"The following are subtitles from a video:\n\n"
                    f"{subtitle_text}\n\n"
                    f"Based on the video subtitles, answer the following "
                    f"multiple-choice question.\n\n"
                    f"Question: {question}\n\n"
                    f"Choices:\n{choices_str}\n\n"
                    f"Please reason step by step, then put your final answer "
                    f"(a single letter: {letters}) within \\boxed{{}}."
                )
            else:
                text_prompt = (
                    f"Answer the following multiple-choice question about a video.\n\n"
                    f"Question: {question}\n\n"
                    f"Choices:\n{choices_str}\n\n"
                    f"Please reason step by step, then put your final answer "
                    f"(a single letter: {letters}) within \\boxed{{}}."
                )

            # ---- video multimodal mode -----------------------------------
            video_path = ""
            if videos_available:
                vp = os.path.join(video_dir, f"{video_id}.mp4")
                if os.path.exists(vp):
                    video_path = vp
                    with_video += 1
                else:
                    missing_video += 1

            if video_path:
                messages = [{"role": "user", "content": [
                    {"type": "video", "video": video_path},
                    {"type": "text", "text": text_prompt},
                ]}]
                data_entry = {"messages": messages, "video_path": video_path}
            else:
                messages = [{"role": "user", "content": text_prompt}]
                data_entry = {"messages": messages}

            data_entry.update({
                "ground_truth": {
                    "correct_idx": correct_idx,
                    "correct_letter": correct_letter,
                    "candidates": candidates,
                },
                "question_id": item_id,
                # Extra metadata (useful for breakdown analysis)
                "topic_category": row.get("topic_category", ""),
                "question_category": row.get("question_category", ""),
                "level": row.get("level", ""),
            })
            task_datas.append(data_entry)

            if max_samples and len(task_datas) >= max_samples:
                break

        self.has_video = videos_available
        self.has_subtitle = subtitles_available
        n = len(task_datas)

        mode = "text-only"
        if videos_available and with_video > 0:
            mode = "multimodal (video)"
        elif subtitles_available and with_sub > 0:
            mode = "subtitle-augmented"

        print(f"  [LVBench] {split}: {n} samples | mode={mode}")
        if videos_available:
            print(f"    video  : {with_video}/{n} found, {missing_video} missing")
        if subtitles_available:
            print(f"    subtitle: {with_sub}/{n} found, {missing_sub} missing")
        if not videos_available and not subtitles_available:
            print(f"    No videos found in {video_dir}/")
            print(f"    No subtitles found in {subtitle_dir}/")
            print(f"    Running text-only (question + candidates only).")

        return task_datas

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _probe_exists(rows: List[Dict], directory: str, key: str, ext: str) -> bool:
        """Return True if at least one resource file can be found on disk."""
        if not os.path.isdir(directory):
            return False
        for row in rows:
            val = row.get(key, "")
            if not val:
                continue
            # If key is subtitle_path it already has a filename; if video_id we add ext
            if ext:
                candidate = os.path.join(directory, f"{val}{ext}")
            else:
                candidate = os.path.join(directory, val)
            if os.path.exists(candidate):
                return True
        return False

    @staticmethod
    def _load_subtitle(path: str, max_chars: int = 4000) -> str:
        """Load and flatten a subtitle JSON into plain text (truncated).

        LVBench subtitle JSONs are typically a list of
        ``{"start": float, "end": float, "text": str}`` entries.
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                subs = json.load(f)
            if isinstance(subs, list):
                parts = []
                for entry in subs:
                    if isinstance(entry, dict):
                        t = entry.get("text", "").strip()
                    else:
                        t = str(entry).strip()
                    if t:
                        parts.append(t)
                text = " ".join(parts)
            else:
                text = str(subs)
            # Truncate to avoid context overflow
            return text[:max_chars]
        except Exception:
            return ""

    # -------------------------------------------------------------------------
    # Answer extraction
    # -------------------------------------------------------------------------

    def _extract_boxed(self, response: str) -> Optional[str]:
        """Extract content from \\boxed{...}."""
        m = re.search(r"\\boxed\{([^}]*)\}", response)
        return m.group(1).strip() if m else None

    def _extract_letter(self, text: str) -> Optional[str]:
        """Extract a single letter choice (A–E) from text."""
        if not text:
            return None
        text = text.strip().upper()
        # Direct single letter
        if text in _LETTER_TO_IDX:
            return text
        # "The answer is A" / "Answer: B" patterns
        m = re.search(r"\b(?:answer(?:\s+is)?|choice|option)\s*[:\s]*([A-E])\b", text, re.I)
        if m:
            return m.group(1).upper()
        # Any standalone letter: look for first A–E not embedded in a longer word
        m = re.search(r"\b([A-E])\b", text)
        if m:
            return m.group(1).upper()
        return None

    def extract_answer(self, response: str) -> str:
        """Extract the predicted letter choice from a model response."""
        # Priority 1: \\boxed{}
        boxed = self._extract_boxed(response)
        if boxed:
            letter = self._extract_letter(boxed)
            if letter:
                return letter

        # Priority 2: explicit answer patterns in full response
        letter = self._extract_letter(response)
        if letter:
            return letter

        return ""

    # -------------------------------------------------------------------------
    # Reward / correctness
    # -------------------------------------------------------------------------

    def compute_reward(self, response: str, ground_truth) -> float:
        """Return 1.0 if the predicted letter matches the correct choice, else 0.0."""
        if isinstance(ground_truth, dict):
            correct = ground_truth.get("correct_letter", "")
        else:
            correct = str(ground_truth).strip().upper()

        pred = self.extract_answer(response).upper()
        return 1.0 if pred and pred == correct else 0.0

    def is_answer_correct(self, response: str, ground_truth) -> bool:
        return self.compute_reward(response, ground_truth) > 0

    def extract_answer_for_voting(self, response: str) -> str:
        """Extract normalised letter for majority-vote ensembling."""
        return self.extract_answer(response)

    def is_voted_answer_correct(self, voted_answer: str, ground_truth) -> bool:
        if isinstance(ground_truth, dict):
            correct = ground_truth.get("correct_letter", "")
        else:
            correct = str(ground_truth).strip().upper()
        return voted_answer.strip().upper() == correct

    def format_answer_for_check(self, answer: str) -> str:
        return answer.strip().upper()

    # -------------------------------------------------------------------------
    # postprocess_outputs (called by RandOpt)
    # -------------------------------------------------------------------------

    def postprocess_outputs(self, outputs, task_datas) -> float:
        """Compute accuracy over a list of vLLM outputs."""
        correct = 0
        for output, data in zip(outputs, task_datas):
            response = output.outputs[0].text
            if self.compute_reward(response, data["ground_truth"]) > 0:
                correct += 1
        return correct / len(task_datas) if task_datas else 0.0

    # -------------------------------------------------------------------------
    # Debug
    # -------------------------------------------------------------------------

    def postprocess_outputs_with_debug(self, outputs, task_datas, sample_size: int = 20):
        correct, incorrect, total = 0, 0, len(outputs)
        incorrect_examples = []

        for i, (output, data) in enumerate(zip(outputs, task_datas)):
            response = output.outputs[0].text
            gt = data["ground_truth"]
            reward = self.compute_reward(response, gt)
            if reward > 0:
                correct += 1
            else:
                incorrect += 1
                incorrect_examples.append((i, response, gt.get("correct_letter", "")))

        return {
            "total": total,
            "correct": correct,
            "incorrect": incorrect,
            "accuracy": correct / total if total > 0 else 0,
            "incorrect_examples": incorrect_examples[:sample_size],
        }

    def print_debug_report(self, debug_info):
        print(f"\n{'='*60}")
        print(
            f"LVBench Debug Report: {debug_info['correct']}/{debug_info['total']} "
            f"correct ({debug_info['accuracy']*100:.1f}%)"
        )
        print(f"{'='*60}")
        print(f"\nSample incorrect predictions ({len(debug_info['incorrect_examples'])} shown):")
        for idx, response, gt in debug_info["incorrect_examples"]:
            pred = self.extract_answer(response)
            print(f"  [{idx:4d}] GT: '{gt}' | Pred: '{pred}' | Raw: '{response[:80]}'")
        print()