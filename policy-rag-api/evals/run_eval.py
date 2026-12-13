import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from datasets import Dataset
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_recall, faithfulness
from ragas.run_config import RunConfig

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
load_dotenv(dotenv_path=ROOT_DIR / ".env", override=True)

from app.rag_engine import (
    generate_grounded_answer,
    rag_state,
    retrieve_top_contexts,
    sync_bm25_from_db,
)


def main():
    sync_bm25_from_db()
    if not rag_state["chunks"]:
        raise RuntimeError("ChromaDB is empty. Upload company_policy.pdf before running evals.")

    dataset_path = Path(__file__).resolve().parent / "eval_dataset.json"
    golden_items = json.loads(dataset_path.read_text(encoding="utf-8"))

    rows = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }
    guardrail_matches = 0

    for item in golden_items:
        q = item["question"]
        top_items = retrieve_top_contexts(q, filter_by_file="company_policy.pdf")
        res = generate_grounded_answer(
            q,
            filter_by_file="company_policy.pdf",
            pre_retrieved=top_items,
        )

        if res.is_answered_from_context == item["expected_answered"]:
            guardrail_matches += 1

        rows["question"].append(q)
        rows["answer"].append(res.answer)
        rows["contexts"].append([entry["text"] for entry in top_items])
        rows["ground_truth"].append(item["ground_truth"])

    judge_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.0,
        )
    )
    local_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    )

    eval_dataset = Dataset.from_dict(rows)
    run_config = RunConfig(max_workers=2, timeout=120, max_retries=5)

    scores = evaluate(
        dataset=eval_dataset,
        metrics=[context_recall, faithfulness, answer_relevancy],
        llm=judge_llm,
        embeddings=local_embeddings,
        run_config=run_config,
    )

    df = scores.to_pandas()
    output_csv = Path(__file__).resolve().parent / "latest_eval_results.csv"
    df.to_csv(output_csv, index=False)

    print(
        f"\nGuardrail flag accuracy: {guardrail_matches}/{len(golden_items)}"
    )
    print(df[["user_input", "context_recall", "faithfulness", "answer_relevancy"]].to_string(index=False))
    print(f"\nSaved detailed report to {output_csv}")


if __name__ == "__main__":
    main()
