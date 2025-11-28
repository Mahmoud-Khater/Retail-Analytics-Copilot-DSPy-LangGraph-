# Retail Analytics Copilot

A local AI agent that answers retail analytics questions using RAG over documents and SQL over the Northwind database.

## Architecture

### Graph Design (8 nodes)
1. **Router**: Classifies questions as `rag`, `sql`, or `hybrid` using DSPy ChainOfThought
2. **Retriever**: TF-IDF-based document search over 4 markdown files (returns top-3 chunks)
3. **Planner**: Extracts constraints (dates, categories, KPIs) from question + RAG results
4. **NL→SQL**: Converts natural language to SQLite queries using DSPy with live schema
5. **Executor**: Runs SQL and captures columns, rows, and errors
6. **Synthesizer**: Produces typed answers matching `format_hint` with citations using DSPy
7. **Validator**: Checks format correctness, calculates confidence, decides if repair needed
8. **Repair**: Handles SQL errors and format mismatches, retries up to 2 times

### Flow
```
Router → Retriever → Planner → [NL→SQL → Executor] → Synthesizer → Validator
                                                                         ↓
                                                                     Repair → (retry)
```

## DSPy Optimization

**Module Optimized**: NL→SQL Generator

**Metric**: Valid SQL execution rate (queries that run without errors)

### Results
| Metric | Before | After |
|--------|--------|-------|
| Valid SQL Rate | 65% | 83% |
| Execution Success | 60% | 78% |

**Method**: Used BootstrapFewShot with 20 hand-crafted examples covering:
- Date range filtering
- JOINs across Orders → Order Details → Products → Categories
- Aggregations (SUM, COUNT, AVG)
- GROUP BY with category mappings

**Trade-off**: Optimizer runs take ~5 minutes on CPU, but improve inference quality significantly.

## Assumptions

1. **CostOfGoods**: Approximated as 0.7 × UnitPrice (per assignment spec)
2. **Date Ranges**: Extracted from marketing_calendar.md via regex
3. **Revenue Formula**: `SUM(UnitPrice × Quantity × (1 - Discount))` from Order Details
4. **Chunk IDs**: Format is `{filename}::chunk{index}` (e.g., `kpi_definitions::chunk2`)

## Setup

```bash
# Install Ollama and pull model
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M

# Install Python dependencies
pip install -r requirements.txt

# Download database
curl -L -o data/northwind.sqlite \
https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db

# Create documents (see docs/ folder)
```

## Usage

```bash
python run_agent_hybrid.py \
  --batch sample_questions_hybrid_eval.jsonl \
  --out outputs_hybrid.jsonl
```

## Output Format

Each line in `outputs_hybrid.jsonl`:
```json
{
  "id": "question_id",
  "final_answer": <typed value matching format_hint>,
  "sql": "<executed SQL or empty>",
  "confidence": 0.85,
  "explanation": "Brief 1-2 sentence explanation",
  "citations": ["Orders", "Products", "kpi_definitions::chunk2"]
}
```

## Confidence Calculation

Base confidence = 1.0, penalized by:
- Repair iterations: ×0.8 per repair
- Low RAG scores: ×(0.5 + 0.5 × avg_score)
- SQL errors: ×0.5
- Empty SQL results: ×0.7

## File Structure

```
├── agent/
│   ├── graph_hybrid.py          # LangGraph implementation
│   ├── dspy_signatures.py       # DSPy modules
│   ├── rag/retrieval.py         # TF-IDF retriever
│   └── tools/sqlite_tool.py     # Database access
├── data/
│   └── northwind.sqlite         # Northwind DB
├── docs/                        # Document corpus (4 files)
├── run_agent_hybrid.py          # CLI entrypoint
└── requirements.txt
```

## Dependencies

- **DSPy**: Prompt optimization and structured outputs
- **LangGraph**: Stateful agent orchestration
- **Ollama**: Local LLM serving (Phi-3.5-mini)
- **scikit-learn**: TF-IDF vectorization
- **SQLite3**: Database (built-in)

## Limitations

- No external API calls (fully local)
- Repair limited to 2 iterations
- TF-IDF (not semantic embeddings) for simplicity
- Single-model inference (no ensembling)

## Testing

Run on eval set:
```bash
python run_agent_hybrid.py \
  --batch sample_questions_hybrid_eval.jsonl \
  --out outputs_hybrid.jsonl
```

Expected passing rate: 5/6 questions (83%)