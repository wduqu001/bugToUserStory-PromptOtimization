"""
Script COMPLETO para avaliar prompts otimizados.

Este script:
1. Carrega dataset de avaliação de arquivo .jsonl (datasets/bug_to_user_story.jsonl)
2. Cria/atualiza dataset no LangSmith
3. Puxa prompts otimizados do LangSmith Hub (fonte única de verdade)
4. Executa prompts contra o dataset
5. Calcula 5 métricas (Helpfulness, Correctness, F1-Score, Clarity, Precision)
6. Publica resultados no dashboard do LangSmith
7. Exibe resumo no terminal

Suporta múltiplos providers de LLM:
- OpenAI (gpt-6-luna, gpt-6.2-sol para avaliação)
- Google Gemini (gemini-3.5-flash-lite, gemini-3.8-flash para avaliação)
- Anthropic Claude (claude-haiku-5-5, claude-sonnet-5-5 para avaliação)

Configure o provider no arquivo .env através da variável LLM_PROVIDER.
"""

import os
import sys
from typing import Dict, Any
from pathlib import Path
from dotenv import load_dotenv
from langsmith import Client
from langchain_core.prompts import ChatPromptTemplate

from .dataset import DatasetMismatch, content_hash, default_dataset_name, load_examples, sync_dataset
from .langsmith_gateway import LangSmithGateway
from .runner import run_experiment
from .utils import (
    check_env_vars,
    format_score,
    print_section_header,
    get_llm as get_configured_llm,
    get_project_name,
    resolve_models,
    invoke_with_throttle_retry,
)
from .metrics import evaluate_f1_score, evaluate_clarity, evaluate_precision

load_dotenv()


def get_llm():
    return get_configured_llm()


def pull_prompt_from_langsmith(prompt_name: str) -> ChatPromptTemplate:
    try:
        print(f"   Puxando prompt do LangSmith Hub: {prompt_name}")
        prompt = LangSmithGateway().pull(prompt_name)
        print("   ✓ Prompt carregado com sucesso")
        return prompt

    except Exception as e:
        error_msg = str(e).lower()

        print(f"\n{'=' * 70}")
        print(f"❌ ERRO: Não foi possível carregar o prompt '{prompt_name}'")
        print(f"{'=' * 70}\n")

        if "not found" in error_msg or "404" in error_msg:
            print("⚠️  O prompt não foi encontrado no LangSmith Hub.\n")
            print("AÇÕES NECESSÁRIAS:")
            print("1. Verifique se você já fez push do prompt otimizado:")
            print("   python src/push_prompts.py")
            print()
            print("2. Confirme se o prompt foi publicado com sucesso em:")
            print("   https://smith.langchain.com/prompts")
            print()
            print(f"3. Certifique-se de que o nome do prompt está correto: '{prompt_name}'")
            print()
            print("4. Se você alterou o prompt no YAML, refaça o push:")
            print("   python src/push_prompts.py")
        else:
            print(f"Erro técnico: {e}\n")
            print("Verifique:")
            print("- LANGSMITH_API_KEY está configurada corretamente no .env")
            print("- Você tem acesso ao workspace do LangSmith")
            print("- Sua conexão com a internet está funcionando")

        print(f"\n{'=' * 70}\n")
        raise


def evaluate_prompt_on_example(
    prompt_template: ChatPromptTemplate,
    example: Any,
    llm: Any
) -> Dict[str, Any]:
    try:
        inputs = example.inputs if hasattr(example, 'inputs') else {}
        outputs = example.outputs if hasattr(example, 'outputs') else {}

        chain = prompt_template | llm

        response = invoke_with_throttle_retry(
            lambda: chain.invoke(inputs),
            context="evaluate_prompt_on_example"
        )
        answer = response.text

        reference = outputs.get("reference", "") if isinstance(outputs, dict) else ""

        if isinstance(inputs, dict):
            question = inputs.get("question", inputs.get("bug_report", inputs.get("pr_title", "N/A")))
        else:
            question = "N/A"

        return {
            "answer": answer,
            "reference": reference,
            "question": question
        }

    except Exception as e:
        print(f"      ⚠️  Erro ao avaliar exemplo: {e}")
        import traceback
        print(f"      Traceback: {traceback.format_exc()}")
        return {
            "answer": "",
            "reference": "",
            "question": ""
        }


def evaluate_prompt(
    prompt_name: str,
    dataset_name: str,
    client: Client
) -> Dict[str, float]:
    print(f"\n🔍 Avaliando: {prompt_name}")

    try:
        prompt_template = pull_prompt_from_langsmith(prompt_name)

        examples = list(client.list_examples(dataset_name=dataset_name))
        print(f"   Dataset: {len(examples)} exemplos")

        llm = get_llm()

        f1_scores = []
        clarity_scores = []
        precision_scores = []

        print("   Avaliando exemplos...")

        for i, example in enumerate(examples[:10], 1):
            result = evaluate_prompt_on_example(prompt_template, example, llm)

            if result["answer"]:
                f1 = evaluate_f1_score(result["question"], result["answer"], result["reference"])
                clarity = evaluate_clarity(result["question"], result["answer"], result["reference"])
                precision = evaluate_precision(result["question"], result["answer"], result["reference"])

                f1_scores.append(f1["score"])
                clarity_scores.append(clarity["score"])
                precision_scores.append(precision["score"])

                print(f"      [{i}/{min(10, len(examples))}] F1:{f1['score']:.2f} Clarity:{clarity['score']:.2f} Precision:{precision['score']:.2f}")

        avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
        avg_clarity = sum(clarity_scores) / len(clarity_scores) if clarity_scores else 0.0
        avg_precision = sum(precision_scores) / len(precision_scores) if precision_scores else 0.0

        avg_helpfulness = (avg_clarity + avg_precision) / 2
        avg_correctness = (avg_f1 + avg_precision) / 2

        return {
            "helpfulness": round(avg_helpfulness, 4),
            "correctness": round(avg_correctness, 4),
            "f1_score": round(avg_f1, 4),
            "clarity": round(avg_clarity, 4),
            "precision": round(avg_precision, 4)
        }

    except Exception as e:
        print(f"   ❌ Erro na avaliação: {e}")
        return {
            "helpfulness": 0.0,
            "correctness": 0.0,
            "f1_score": 0.0,
            "clarity": 0.0,
            "precision": 0.0
        }

def run_official_evaluation(
    prompt_name: str,
    dataset_name: str,
    client: Client,
    dataset_hash: str,
) -> Dict[str, float]:
    """
    Substituição do evaluate_prompt usando a função oficial do LangSmith.
    Mantém a compatibilidade com o retorno original para display_results.
    """
    print(f"\n🔍 Iniciando Avaliação Oficial no LangSmith: {prompt_name}")

    # 1. Preparar o modelo (Target)
    prompt_template = pull_prompt_from_langsmith(prompt_name)
    llm = get_llm()
    chain = prompt_template | llm

    # 2. Experimento oficial: o target e os avaliadores leem bug_report/reference
    experiment_results = run_experiment(
        client,
        chain,
        prompt_name=prompt_name,
        dataset_name=dataset_name,
        model=os.getenv("LLM_MODEL", "unknown"),
        dataset_hash=dataset_hash,
        limit=None,
    )

    # 4. Extração de médias para manter compatibilidade com display_results()
    from collections import defaultdict
    score_lists = defaultdict(list)

    for result_row in experiment_results:
        eval_results = result_row.get("evaluation_results", {})
        for er in eval_results.get("results", []):
            if er.key and er.score is not None:
                score_lists[er.key].append(er.score)

    aggregate = {k: sum(v) / len(v) for k, v in score_lists.items() if v}

    # Mapeia de volta para o dicionário esperado pelo resto do script
    scores = {
        "f1_score": aggregate.get("f1_score", 0),
        "clarity": aggregate.get("clarity", 0),
        "precision": aggregate.get("precision", 0),
        "tone": aggregate.get("tone", 0),
        "acceptance_criteria": aggregate.get("acceptance_criteria", 0),
        "user_story_format": aggregate.get("user_story_format", 0),
        "completeness": aggregate.get("completeness", 0),
        "helpfulness": (aggregate.get("clarity", 0) + aggregate.get("precision", 0)) / 2,
        "correctness": (aggregate.get("f1_score", 0) + aggregate.get("precision", 0)) / 2
    }

    return scores

APPROVAL_THRESHOLD = 0.9
APPROVAL_METRICS = ("tone", "acceptance_criteria", "user_story_format", "completeness")


def check_approval(scores: Dict[str, float]) -> tuple[bool, list]:
    """The challenge requires every one of the four criteria metrics to reach the threshold."""
    failing = [m for m in APPROVAL_METRICS if scores.get(m, 0) < APPROVAL_THRESHOLD]
    return (not failing, failing)


def display_results(prompt_name: str, scores: Dict[str, float]) -> bool:
    print("\n" + "=" * 50)
    print(f"Prompt: {prompt_name}")
    print("=" * 50)

    print("\nMétricas LangSmith:")
    print(f"  - Helpfulness: {format_score(scores['helpfulness'], threshold=0.9)}")
    print(f"  - Correctness: {format_score(scores['correctness'], threshold=0.9)}")

    print("\nMétricas Customizadas:")
    print(f"  - F1-Score: {format_score(scores['f1_score'], threshold=0.9)}")
    print(f"  - Clarity: {format_score(scores['clarity'], threshold=0.9)}")
    print(f"  - Precision: {format_score(scores['precision'], threshold=0.9)}")

    print("\nCritérios de aprovação (todos >= 0.9):")
    for metric in APPROVAL_METRICS:
        print(f"  - {metric}: {format_score(scores.get(metric, 0), threshold=APPROVAL_THRESHOLD)}")

    average_score = sum(scores.get(m, 0) for m in APPROVAL_METRICS) / len(APPROVAL_METRICS)

    print("\n" + "-" * 50)
    print(f"📊 MÉDIA GERAL: {average_score:.4f}")
    print("-" * 50)

    passed, failing = check_approval(scores)

    if passed:
        print("\n✅ STATUS: APROVADO (as 4 métricas >= 0.9)")
    else:
        print(f"\n❌ STATUS: REPROVADO (abaixo de 0.9: {', '.join(failing)})")
        print(f"⚠️  Média das 4 métricas: {average_score:.4f}")

    return passed


def main():
    print_section_header("AVALIAÇÃO DE PROMPTS OTIMIZADOS")

    provider, llm_model, eval_model = resolve_models()

    print(f"Provider: {provider}")
    print(f"Modelo Principal: {llm_model}")
    print(f"Modelo de Avaliação: {eval_model}\n")

    required_vars = ["LANGSMITH_API_KEY", "LLM_PROVIDER"]
    if provider == "openai":
        required_vars.append("OPENAI_API_KEY")
    elif provider == "anthropic":
        required_vars.append("ANTHROPIC_API_KEY")
    elif provider in ["google", "gemini"]:
        required_vars.append("GOOGLE_API_KEY")

    if not check_env_vars(required_vars):
        return 1

    client = Client()
    project_name = get_project_name()

    jsonl_path = "datasets/bug_to_user_story.jsonl"

    if not Path(jsonl_path).exists():
        print(f"❌ Arquivo de dataset não encontrado: {jsonl_path}")
        print("\nCertifique-se de que o arquivo existe antes de continuar.")
        return 1

    try:
        examples = load_examples(jsonl_path)
        dataset_hash = content_hash(examples)
        dataset_name = default_dataset_name(project_name, dataset_hash)
        print(f"Dataset '{dataset_name}': {sync_dataset(client, dataset_name, examples)}")
    except (ValueError, DatasetMismatch) as exc:
        print(f"❌ {exc}")
        print("Para sincronizar manualmente: prompt-eval dataset sync --name NOME [--replace]")
        return 1

    print("\n" + "=" * 70)
    print("PROMPTS PARA AVALIAR")
    print("=" * 70)
    print("\nEste script irá puxar prompts do LangSmith Hub.")
    print("Certifique-se de ter feito push dos prompts antes de avaliar:")
    print("  python src/push_prompts.py\n")

    prompts_to_evaluate = [
        "bug_to_user_story_v2",
    ]

    all_passed = True
    evaluated_count = 0
    results_summary = []

    for prompt_name in prompts_to_evaluate:
        evaluated_count += 1

        try:
            # scores = evaluate_prompt(prompt_name, dataset_name, client)
            scores = run_official_evaluation(prompt_name, dataset_name, client, dataset_hash)

            passed = display_results(prompt_name, scores)
            all_passed = all_passed and passed

            results_summary.append({
                "prompt": prompt_name,
                "scores": scores,
                "passed": passed
            })

        except Exception as e:
            print(f"\n❌ Falha ao avaliar '{prompt_name}': {e}")
            all_passed = False

            results_summary.append({
                "prompt": prompt_name,
                "scores": {
                    "helpfulness": 0.0,
                    "correctness": 0.0,
                    "f1_score": 0.0,
                    "clarity": 0.0,
                    "precision": 0.0
                },
                "passed": False
            })

    print("\n" + "=" * 50)
    print("RESUMO FINAL")
    print("=" * 50 + "\n")

    if evaluated_count == 0:
        print("⚠️  Nenhum prompt foi avaliado")
        return 1

    print(f"Prompts avaliados: {evaluated_count}")
    print(f"Aprovados: {sum(1 for r in results_summary if r['passed'])}")
    print(f"Reprovados: {sum(1 for r in results_summary if not r['passed'])}\n")

    if all_passed:
        print("✅ Todos os prompts atingiram >= 0.9 nas 4 métricas!")
        print("\n✓ Confira os resultados em:")
        print(f"  https://smith.langchain.com/projects/{project_name}")
        print("\nPróximos passos:")
        print("1. Documente o processo no README.md")
        print("2. Capture screenshots das avaliações")
        print("3. Faça commit e push para o GitHub")
        return 0
    else:
        print("⚠️  Alguns prompts não atingiram >= 0.9 em todas as 4 métricas")
        print("\nPróximos passos:")
        print("1. Refatore os prompts com score baixo")
        print("2. Faça push novamente: python src/push_prompts.py")
        print("3. Execute: python src/evaluate.py novamente")
        return 1

if __name__ == "__main__":
    sys.exit(main())
