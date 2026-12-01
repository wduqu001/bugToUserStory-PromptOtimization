# Bug → User Story: Prompt Engineering with LangChain & LangSmith

[![CI](https://github.com/wduqu001/bugToUserStory-PromptOtimization/actions/workflows/ci.yml/badge.svg)](https://github.com/wduqu001/bugToUserStory-PromptOtimization/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-1.x-green)

A prompt-engineering project: take a weak public prompt that turns bug reports into user stories, optimize it with
advanced prompting techniques, publish it to the LangSmith Prompt Hub, and **measure the result with custom
LLM-as-judge metrics** on a 20-example dataset.

*(Project written in Portuguese for an MBA challenge; the summary below is in English. The detailed sections that follow keep the challenge's Portuguese headings.)*

## At a glance

| | |
|---|---|
| **Problem** | Bug reports are noisy; a good user story needs a persona, testable acceptance criteria and the bug's exact facts. |
| **Approach** | Role prompting, chain of thought, few-shot (5 examples), skeleton of thought and constraint prompting, refined over 6 evaluation-driven iterations. |
| **Result** | Mean score 0.82 → 0.96 over 7 metrics (20 examples, `gemini-2.5-flash`). The four challenge criteria (tone, acceptance criteria, user story format, completeness) are 0.95–0.98; F1 is 0.84. Measured with the pipeline *before* the modernization below. |
| **Engineering** | Offline-first validation (`prompt-eval validate`), 66 unit tests that need no API keys, locked dependencies with `uv`, CI without secrets, paid LangSmith runs only on explicit opt-in. |

## What this project demonstrates

- **Evaluation-driven prompt design:** each iteration starts from a judge's low score and a concrete failure (duplicated sections, altered numbers, generic webhook criteria), not from intuition. See *Iterações de Otimização*.
- **LLM-as-judge done carefully:** structured judge outputs (Pydantic, bounded scores) instead of parsing JSON text; rate-limit-only retries; F1 computed deterministically from precision and recall.
- **Migration and safe defaults:** moved from LangChain 0.3 (`langchain.hub`, removed in 1.x) to `langsmith.Client`; private-by-default pushes; content-hash dataset names so existing experiments are never overwritten; public prompt pulls require explicit trust because the SDK deserializes them.
- **Bugs found and fixed with a failing test first:** evaluators that read dataset keys that did not exist, an approval gate that ignored three of the four required metrics, a failed pull that overwrote saved files. Each is its own commit.

## How it works

```mermaid
flowchart LR
    Hub[("LangSmith Prompt Hub<br/>v1 base prompt")] -->|pull| Local["prompts/*.yml<br/>(validated offline)"]
    Local -->|push v2| Hub
    Hub -->|pull v2| Run["Experiment runner<br/>langsmith.evaluate"]
    DS[("datasets/*.jsonl<br/>20 examples")] -->|hash-named sync| Run
    Run --> J["7 LLM-as-judge metrics<br/>(structured outputs)"]
    J --> Dash["LangSmith dashboard<br/>+ pass/fail on 4 criteria"]
```

```
src/prompt_evaluation/   package: gateway, dataset, prompt contracts, judges, runner, CLI
src/*.py                 thin entry points kept for the challenge (python src/evaluate.py)
prompts/                 v1 (original) and v2 (optimized) prompt YAML
datasets/                evaluation dataset (JSONL, not modified)
tests/                   offline unit and contract tests
```

## Quick start (no API keys needed)

```bash
git clone https://github.com/wduqu001/bugToUserStory-PromptOtimization.git
cd bugToUserStory-PromptOtimization
uv sync --all-groups
uv run prompt-eval validate   # prompts, dataset and template rendering, offline
uv run pytest                 # unit tests, offline
```

Live commands (pull, push, evaluate) use your `.env` credentials and paid models; see *Execução com uv* below.

---

## Técnicas Aplicadas (Fase 2)

### 1. Role Prompting

**Justificativa:** Definir uma persona especialista força o modelo a adotar vocabulário, tom e profundidade adequados ao domínio de Product Management.

**Aplicação:**
```
Você é uma Product Manager Sênior especializada em transformar bug reports em user stories acionáveis.
```
Isso garante respostas com tom profissional, centradas no usuário e com foco em valor de negócio — ao invés de respostas genéricas de assistente.

---

### 2. Chain of Thought (CoT)

**Justificativa:** Bugs complexos exigem análise em etapas (identificar problema → persona → fatos → critérios → revisão). O CoT força o modelo a seguir esse roteiro antes de responder, reduzindo omissões e inconsistências.

**Aplicação:**
```
Aplique Chain of Thought (CoT) internamente antes de responder.
Roteiro interno obrigatório:
1) Identifique o problema principal e o impacto no usuário/negócio.
2) Identifique a persona correta.
3) Liste TODOS os fatos explícitos relevantes.
4) Defina critérios de aceitação observáveis e testáveis.
5) Para bugs médios/complexos, inclua soluções técnicas padrão.
6) Revise: não há conteúdo duplicado?

Regra crítica: nunca exponha seu raciocínio interno.
```
O passo 6 (revisão anti-duplicação) foi adicionado após feedbacks de avaliação que detectaram seções e critérios repetidos.

---

### 3. Few-shot Learning

**Justificativa:** Exemplos concretos de entrada/saída calibram o modelo melhor do que instruções abstratas. Incluímos 5 exemplos cobrindo as 3 faixas de complexidade.

**Aplicação:** 5 pares bug_report → user_story no campo `examples`:

| # | Bug | Complexidade | Formato demonstrado |
|---|-----|-------------|---------------------|
| 1 | Botão de carrinho não funciona | Simples | User story + 5 critérios Dado/Quando/Então |
| 2 | Webhook de pagamento com HTTP 500 | Média | + Contexto Técnico |
| 3 | Relatório lento (>120s) | Média | + Contexto Técnico com metas |
| 4 | Cálculo de desconto errado | Média | + Exemplo de Cálculo |
| 5 | App Android trava com 50+ itens | Média | + Critérios Técnicos + Contexto do Bug |

---

### 4. Skeleton of Thought

**Justificativa:** Definir a estrutura exata da resposta (seções, ordem, formato) evita respostas desestruturadas e facilita avaliação automática.

**Aplicação:** Três templates de formato conforme complexidade:

- **Simples:** User story + Critérios de Aceitação (5 bullets)
- **Média:** User story + Critérios + Seções extras nomeadas (Contexto Técnico, Acessibilidade, etc.)
- **Complexa:** `=== USER STORY PRINCIPAL ===` → `=== CRITÉRIOS DE ACEITAÇÃO ===` (A/B/C/D) → `=== CRITÉRIOS TÉCNICOS ===` → `=== CONTEXTO DO BUG ===` → `=== TASKS TÉCNICAS SUGERIDAS ===` → `=== MÉTRICAS DE SUCESSO ===`

---

### 5. Constraint Prompting

**Justificativa:** Restrições explícitas eliminam os erros mais frequentes detectados durante as iterações de avaliação.

**Aplicação — Restrições-chave:**

| Restrição | Problema que resolve |
|-----------|---------------------|
| "PROIBIDO DUPLICAR: nunca criar duas seções com o mesmo nome" | Seções "Contexto Técnico" duplicadas (clarity 0.63) |
| "Preservar valores EXATAMENTE como escritos no bug" | "1000" virando ">1000" (precision 0.75) |
| "Consistência interna: mesmo valor em toda a resposta" | "1 segundo" vs "2 segundos" contraditório (clarity 0.82) |
| "Escopo restrito ao bug: cada critério endereça o problema reportado" | Log de auditoria adicionado em bug de UI (precision 0.89) |
| "Critérios específicos: endpoint, HTTP, status DEVEM aparecer" | Webhook genérico sem HTTP 200/status (completeness 0.65) |
| "Bugs de integração: cobrir fluxo completo" | Critérios vagos em bugs de webhook/API |

---

## Resultados Finais

### Links Públicos

- **Prompt otimizado (v2) no LangSmith Hub:** https://smith.langchain.com/hub/wduqu001/bug_to_user_story_v2
- **Dataset de avaliação no LangSmith:** https://smith.langchain.com/public/b49bebf7-0a17-472b-aa7f-9df5c0ffac8b/d
- **Repositório GitHub:** https://github.com/wduqu001/bugToUserStory-PromptOtimization

### Comparativo v1 vs v2

| Métrica                   | v1 (prompt original) | v2 (prompt otimizado) | Delta  |
|---------------------------|---------------------|-----------------------|--------|
| Acceptance Criteria Score | 0.59                | 0.95                  | +0.36  |
| Clarity                   | 1.00                | 0.99                  | -0.01  |
| Completeness Score        | 0.79                | 0.96                  | +0.17  |
| F1 Score                  | 0.60                | 0.84                  | +0.24  |
| Precision                 | 0.93                | 0.99                  | +0.06  |
| Tone Score                | 0.91                | 0.98                  | +0.07  |
| User Story Format Score   | 0.94                | 0.97                  | +0.03  |
| **Média Geral**           | **0.82**            | **0.96**              | **+0.14** |

* Modelo utilizado foi o gemini-2.5-flash

![Dashboard de avaliação no LangSmith](results/dashboard.png)

> Os resultados completos com scores detalhados por exemplo estão disponíveis no [dashboard do LangSmith](https://smith.langchain.com/public/b49bebf7-0a17-472b-aa7f-9df5c0ffac8b/d).

### Iterações de Otimização

| Iteração | Problema identificado | Ação tomada | Impacto |
|----------|----------------------|-------------|---------|
| 1 | F1:0.00 no exemplo 1 — `extract_json_from_response` falhava quando LLM envolvia JSON em code fences (`` ```json `` ) | Adicionado strip de markdown code fences antes do parse em `metrics.py` | F1 do exemplo 1 corrigido (0.00→1.00) |
| 2 | Clarity 0.72 — avaliador detectou: termos em inglês ("succeed", "timeout"), prolixidade/redundância entre seções, valores numéricos inventados (z-index 1100 vs >1050), falta de critérios de acessibilidade (ESC, backdrop) e reserva de estoque com tempo limite | Adicionados princípios: responder inteiramente em português; concisão (não repetir conceito entre seções); não inventar valores numéricos; regras para UI/UX (fechar com ESC, clicar fora, foco automático); regras para concorrência/estoque (reserva temporária com tempo limite) | Clarity subiu, Precision subiu |
| 3 | CoT step 5 mandava inferir funcionalidades não solicitadas (email, log) | Removido; escopo restrito ao bug | Precision subiu |
| 4 | Bugs complexos tinham user story duplicada (texto + seção `=== USER STORY PRINCIPAL ===`) | Formato complexo começa direto na seção, sem texto antes | Clarity subiu |
| 5 | Valores do bug alterados (1000→>1000), seções duplicadas, tempos contraditórios | Regras de fidelidade exata, anti-duplicação de nomes, consistência interna | Precision e Clarity subiram |
| 6 | Webhook genérico sem detalhes técnicos (HTTP 200, status, endpoint) | Regra de especificidade + regra de integração (fluxo completo) | Completeness subiu |
---

## Como Executar

### Pré-requisitos

- Python 3.11+ (3.12 pinned for uv)
- Conta no LangSmith com API Key
- API Key da OpenAI ou Google Gemini

### Setup

```bash
# Clonar o repositório
git clone https://github.com/wduqu001/bugToUserStory-PromptOtimization.git
cd bugToUserStory-PromptOtimization

# Criar e ativar ambiente virtual
python3 -m venv venv
source venv/bin/activate

# Instalar dependências
pip install -r requirements.txt

# Configurar variáveis de ambiente
cp .env.example .env
# Editar .env com suas API keys
```

### Execução

```bash
# 1. Pull do prompt original (v1)
python src/pull_prompts.py

# 2. Push do prompt otimizado (v2)
python src/push_prompts.py

# 3. Avaliação
python src/evaluate.py

# 4. Testes de validação
pytest tests/test_prompts.py
```

### Execução com uv (LangChain 1.x)

```bash
uv sync --all-groups          # Python 3.12 pinned in .python-version, lockfile in uv.lock
uv run prompt-eval validate   # offline: prompts, dataset, template rendering (no API keys)
uv run pytest                 # offline unit tests

# Opt-in commands (use your .env credentials; evaluation calls paid models)
uv run prompt-eval dataset sync            # dataset named <project>-eval-<content hash>; existing datasets are never modified
uv run prompt-eval prompt push bug_to_user_story_v2 --public
uv run prompt-eval evaluate bug_to_user_story_v2          # your own prompt, small sample (3)
uv run prompt-eval evaluate bug_to_user_story_v2 --full   # all 20 examples
# owner/name identifiers need --trust-public (the SDK deserializes the prompt)
```

### Providers and models

Set `LLM_PROVIDER` in `.env` to `openai`, `google` or `anthropic` (plus that provider's API key). `LLM_MODEL` writes the user stories and `EVAL_MODEL` judges them; leave them empty to use the provider's defaults:

| Provider | `LLM_MODEL` (target) | `EVAL_MODEL` (judge) |
|---|---|---|
| `openai` | `gpt-6-luna` | `gpt-6.2-sol` |
| `google` | `gemini-3.5-flash-lite` | `gemini-3.8-flash` |
| `anthropic` | `claude-haiku-5-5` | `claude-sonnet-5-5` |

Temperature is no longer sent to any provider, so judging and generation use each provider's default instead of the earlier fixed 0. Reasons: Claude 5.x models accept only default sampling, OpenAI's GPT-6 migration guide says to omit `temperature` (stated for Sol and Astra; not stated for Luna), and Google's Gemini 4 Hydrogen page removes it (not stated for `gemini-3.8-flash` or `gemini-3.5-flash-lite`). Model IDs and prices come from the OpenAI and Google model pages as read on 2026-11-30 and from the Claude API model table; none was checked against a provider's model-list endpoint, so confirm an ID before relying on a default. The scores in *Resultados Finais* were produced with `gemini-2.5-flash`; re-run `prompt-eval evaluate ... --full` to measure any of the models above.

`requirements.txt` is generated from the lock (`uv export --no-dev --no-hashes --no-emit-project`) so the `pip install -r requirements.txt` flow keeps working. `python src/*.py` entry points are kept and call the same package.

---

## Evidências no LangSmith

- **Dataset de avaliação (20 exemplos):** [Acessar dataset](https://smith.langchain.com/public/b49bebf7-0a17-472b-aa7f-9df5c0ffac8b/d)
- **Prompt público v2:** [Acessar prompt](https://smith.langchain.com/hub/wduqu001/bug_to_user_story_v2)
- Execuções dos prompts v1 (ruins) com notas baixas e v2 (otimizados) com notas ≥ 0.9 estão visíveis no dashboard
- Tracing detalhado disponível para todos os exemplos avaliados

---

## Alterações sobre o código inicial fornecido

1. **Bug técnico (`metrics.py`, substituído pela saída estruturada; ver Modernização):** `extract_json_from_response` agora remove markdown code fences (`` ```json...``` ``) antes de parsear. Isso resolve o F1:0.00 no exemplo 1 onde precision=1.0 e recall=1.0 estavam sendo descartados.
2. **Novo método de avaliação:** Criado `run_official_evaluation()` para registrar avaliadores e experimentos no dashboard do LangSmith.

---

## Modernização (LangChain 1.x / LangSmith)

- `langchain.hub` não existe no LangChain 1.x: pull/push passam por `Client.pull_prompt` / `Client.push_prompt` (`src/prompt_evaluation/langsmith_gateway.py`). O push do `prompt-eval` é privado, a menos que `--public`; `python src/push_prompts.py` continua público, como exige o desafio.
- Os avaliadores liam as chaves `Inputs` / `Reference Outputs`, que o dataset não tem (`inputs.bug_report` / `outputs.reference`); agora leem as chaves reais.
- Os juízes usam saída estruturada (`JudgeResult`, `F1Result`) em vez de extrair JSON do texto, o que substitui o conserto de `extract_json_from_response` descrito acima.
- O dataset remoto recebe o nome `<projeto>-eval-<hash do conteúdo>`: conteúdo novo gera um dataset novo e o existente (com seus experimentos) não é tocado. Com `--name` explícito, `dataset sync` recusa sobrescrever conteúdo diferente; `--replace` apaga esse dataset **e seus experimentos**.
- **Os resultados da tabela "Resultados Finais" foram gerados antes destas mudanças** (pipeline anterior). Reexecute `evaluate --full` antes de citar notas ≥ 0.9 como produzidas por esta versão.
