"""RAGAS evaluation of the LLM path on 30 uncertain cases.

Usage (from backend/, needs the app's LLM key; costs money):
    uv run --group eval python -m scripts.eval_ragas [--cases 30] [--judge-model MODEL]

1. Find "uncertain" cases: messages the router sends to the LLM. They come from the
   hand-written short-message set first, then (if available locally) the Kaggle test split.
2. Run the real pipeline with the live LLM on each.
3. Score with RAGAS. The judge is the app's own chat model (`get_chat_model()`, so
   Anthropic unless LLM_PROVIDER says otherwise; --judge-model swaps only the model name)
   and the embeddings are the app's fastembed model; see scripts/ragas_judge.py.
   No OPENAI_API_KEY is needed.
   - faithfulness: are the claims in the verdict explanation and red flags supported by
     what the LLM was shown (the redacted message, the rule hits and the KB chunks)?
   - context relevance: are the retrieved KB chunks relevant to the message?
     (Cases where nothing was retrieved above the threshold are skipped for this metric.)
   - answer relevancy: do questions generated back from the answer match the question
     asked (cosine similarity of fastembed vectors)?
4. Append the averages to docs/EVAL_RESULTS.md.
"""

import argparse
import asyncio
import statistics

from app.agent.graph import _retrieve, build_graph
from app.agent.nodes import GraphDeps
from app.config import get_settings
from app.llm.client import get_chat_model, get_structured_model
from app.ml.predict import predict_proba
from app.schemas.llm import LLMReasoning
from app.services.analyzer import prepare_input
from scripts.eval_pipeline import TEST_CSV, Example, load_kaggle, load_smoke, no_llm
from scripts.report import append_section, markdown_table

QUESTION = "Is this job or internship message genuine, suspicious or a scam? Message: "


def uncertain_cases(n: int) -> list[Example]:
    """Messages the router sends to the LLM (checked without calling it)."""
    router = build_graph(GraphDeps(predict=predict_proba, retrieve=_retrieve, reasoner=no_llm))
    pool = load_smoke()
    if TEST_CSV.exists():
        pool += load_kaggle(sample=600)
    picked = []
    for ex in pool:
        if router.invoke(prepare_input(ex.text))["path"] == "llm":
            picked.append(ex)
        if len(picked) == n:
            break
    return picked


def describe_hits(state) -> str:
    hits = [f"{h.id}: {h.message}" for h in state["rule_hits"]]
    return "Rule hits: " + ("; ".join(hits) if hits else "none")


async def score(cases: list[Example], judge, embeddings) -> list[dict]:
    from ragas.metrics.collections import AnswerRelevancy, ContextRelevance, Faithfulness

    faithfulness, relevance = Faithfulness(llm=judge), ContextRelevance(llm=judge)
    answer_relevancy = AnswerRelevancy(llm=judge, embeddings=embeddings)
    graph = build_graph(
        GraphDeps(
            predict=predict_proba,
            retrieve=_retrieve,
            reasoner=lambda: get_structured_model(LLMReasoning),
        )
    )
    rows = []
    for i, ex in enumerate(cases, 1):
        state = await asyncio.to_thread(graph.invoke, prepare_input(ex.text))
        if not state["llm_used"]:
            print(f"[{i}] LLM did not answer ({state['guardrail_notes']}); skipped")
            continue
        message = state["text"]
        chunks = [c.content for c in state["retrieved"]]
        reasoning = state["llm_reasoning"]
        response = " ".join([*reasoning.red_flags, reasoning.explanation])
        question = QUESTION + message

        faith = await faithfulness.ascore(
            user_input=question,
            response=response,
            retrieved_contexts=[message, describe_hits(state), *chunks],
        )
        rel = (
            await relevance.ascore(user_input=question, retrieved_contexts=chunks)
            if chunks
            else None
        )
        ans = await answer_relevancy.ascore(user_input=question, response=response)
        row = {
            "label": ex.label,
            "verdict": state["verdict"],
            "faithfulness": float(faith.value),
            "context_relevance": float(rel.value) if rel is not None else None,
            "answer_relevancy": float(ans.value),
        }
        rows.append(row)
        print(f"[{i}] {row}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", type=int, default=30)
    parser.add_argument("--judge-model", default=None, help="default: LLM_MODEL")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    from scripts.ragas_judge import ragas_models

    settings = get_settings()
    get_chat_model()  # fail fast without a key
    judge, embeddings = ragas_models(args.judge_model)
    judge_model = args.judge_model or settings.llm_model

    cases = uncertain_cases(args.cases)
    print(f"{len(cases)} uncertain cases ({sum(c.label for c in cases)} scams)")
    rows = asyncio.run(score(cases, judge, embeddings))

    faith = [r["faithfulness"] for r in rows]
    rel = [r["context_relevance"] for r in rows if r["context_relevance"] is not None]
    ans = [r["answer_relevancy"] for r in rows]
    mean = lambda xs: round(statistics.mean(xs), 3) if xs else None  # noqa: E731
    table = markdown_table(
        ["Metric", "Mean", "Cases scored"],
        [
            ["Faithfulness", mean(faith), len(faith)],
            ["Context relevance", mean(rel), len(rel)],
            ["Answer relevancy", mean(ans), len(ans)],
        ],
    )
    body = (
        f"{len(rows)} uncertain cases answered by the LLM ({settings.llm_provider} / "
        f"{settings.llm_model}), judged by {judge_model} through the app's own chat model "
        f"client, with {settings.embedding_model} (fastembed) embeddings, using RAGAS "
        "(`ragas.metrics.collections`).\n\n"
        f"{table}\n\nFaithfulness is measured against everything the LLM was shown (redacted "
        "message, rule hits, KB chunks); context relevance only over the KB chunks, for cases "
        "that retrieved any. Answer relevancy compares the question with questions generated "
        "back from the answer."
    )
    print(body)
    if not args.no_report:
        append_section("RAGAS: faithfulness and context relevance (live LLM)", body)


if __name__ == "__main__":
    main()
