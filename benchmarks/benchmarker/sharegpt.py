"""
ShareGPT benchmark evaluation script.
"""

from typing import Any, Dict, List, Optional, Tuple

from sglang.utils import read_jsonl

from .base import Benchmarker
from .registry import BENCHMARKS
from .utils import create_multi_turn_sgl_function

SYSTEM_PROMPT = "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."


@BENCHMARKS.register("sharegpt")
class ShareGPTBenchmarker(Benchmarker):
    """ShareGPT benchmark implementation."""

    def __init__(
        self, num_samples: Optional[int] = None, subset: Optional[List[str]] = None
    ):
        super().__init__(num_samples, subset)
        self.max_turns = 1

    def load_data(self) -> Tuple[List[Dict[str, Any]], List[None]]:
        """Load and preprocess ShareGPT dataset."""
        # Read from local path
        file_path = "/root/specforge_experiments/cache/dataset/sharegpt_train.jsonl"
        questions_data = list(read_jsonl(file_path))

        if self.num_samples is not None:
            questions_data = questions_data[: self.num_samples]

        # Calculate max turns in this dataset (or subset)
        # self.max_turns = 0
        questions = []
        
        for q in questions_data:
            conversations = q["conversations"]
            # Filter for user messages to determine turns
            user_turns = [msg["content"] for msg in conversations if msg["role"] == "user"][:self.max_turns]
            # current_turns = len(user_turns)
            # self.max_turns = max(self.max_turns, current_turns)
            
            # Construct question dictionary: {"question_1": "...", "question_2": "..."}
            q_dict = {}
            for i, content in enumerate(user_turns):
                q_dict[f"question_{i+1}"] = content
            questions.append(q_dict)

        # ShareGPT doesn't have labels for accuracy computation
        labels = [None] * len(questions)

        return questions, labels

    def create_sgl_function(self):
        """Create SGL function for ShareGPT (variable turn conversation)."""
        return create_multi_turn_sgl_function(
            function_name="answer_sharegpt",
            system_prompt=SYSTEM_PROMPT,
            num_turns=self.max_turns,
            max_tokens=self.get_max_new_tokens(),
        )

    def get_answer_keys(self) -> List[str]:
        """Return answer keys for multi-turn conversation."""
        return [f"answer_{i+1}" for i in range(self.max_turns)]
