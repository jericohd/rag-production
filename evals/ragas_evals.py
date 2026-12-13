from __future__ import annotations

from dataclasses import dataclass

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_recall, faithfulness

from observability.logger import get_logger

logger = get_logger(__name__)

_METRICS = [faithfulness, answer_relevancy, context_recall]


@dataclass
class EvalSample:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str


@dataclass
class EvalReport:
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    num_samples: int

    def passed(
        self,
        faithfulness_threshold: float = 0.7,
        relevancy_threshold: float = 0.7,
        recall_threshold: float = 0.6,
    ) -> bool:
        return (
            self.faithfulness >= faithfulness_threshold
            and self.answer_relevancy >= relevancy_threshold
            and self.context_recall >= recall_threshold
        )


def run_ragas_eval(samples: list[EvalSample]) -> EvalReport:
    if not samples:
        raise ValueError("Cannot evaluate an empty sample list.")

    dataset = Dataset.from_list(
        [
            {
                "question": s.question,
                "answer": s.answer,
                "contexts": s.contexts,
                "ground_truth": s.ground_truth,
            }
            for s in samples
        ]
    )

    result = evaluate(dataset, metrics=_METRICS)
    df = result.to_pandas()

    report = EvalReport(
        faithfulness=float(df["faithfulness"].mean()),
        answer_relevancy=float(df["answer_relevancy"].mean()),
        context_recall=float(df["context_recall"].mean()),
        num_samples=len(samples),
    )

    logger.info(
        "ragas_eval_complete",
        faithfulness=round(report.faithfulness, 3),
        answer_relevancy=round(report.answer_relevancy, 3),
        context_recall=round(report.context_recall, 3),
        num_samples=report.num_samples,
        passed=report.passed(),
    )
    return report
