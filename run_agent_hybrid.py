"""Main CLI entrypoint for the hybrid agent."""
import json
import click
from rich.console import Console
from rich.progress import track
import dspy

from agent.graph_hybrid import HybridAgent


console = Console()


def setup_llm():
    """Setup local LLM via Ollama."""
    lm = dspy.LM(
        model="ollama/phi3.5:3.8b-mini-instruct-q4_K_M",
        api_base="http://localhost:11434",
        temperature=0.1,
        max_tokens=500
    )
    return lm


@click.command()
@click.option('--batch', required=True, help='Input JSONL file with questions')
@click.option('--out', required=True, help='Output JSONL file for results')
def main(batch: str, out: str):
    """Run the Retail Analytics Copilot on a batch of questions."""
    console.print("[bold green]Starting Retail Analytics Copilot...[/bold green]")
    
    # Setup LLM
    console.print("Loading local LLM (Phi-3.5-mini)...")
    lm = setup_llm()
    
    # Initialize agent
    console.print("Initializing agent with RAG + SQL capabilities...")
    agent = HybridAgent(lm)
    
    # Load questions
    with open(batch, 'r') as f:
        questions = [json.loads(line) for line in f]
    
    console.print(f"Loaded {len(questions)} questions from {batch}")
    
    # Process questions
    results = []
    for q in track(questions, description="Processing questions..."):
        console.print(f"\n[cyan]Q: {q['id']}[/cyan]")
        console.print(f"   {q['question'][:100]}...")
        
        try:
            result = agent.run(q['question'], q['format_hint'])
            
            output = {
                "id": q['id'],
                "final_answer": result['final_answer'],
                "sql": result['sql'],
                "confidence": result['confidence'],
                "explanation": result['explanation'],
                "citations": result['citations']
            }
            
            console.print(f"[green]✓[/green] Answer: {result['final_answer']}")
            console.print(f"   Confidence: {result['confidence']:.2f}")
            console.print(f"   Trace: {' → '.join(result['trace'])}")
            
        except Exception as e:
            console.print(f"[red]✗ Error: {str(e)}[/red]")
            output = {
                "id": q['id'],
                "final_answer": None,
                "sql": "",
                "confidence": 0.0,
                "explanation": f"Error: {str(e)}",
                "citations": []
            }
        
        results.append(output)
    
    # Save results
    with open(out, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    console.print(f"\n[bold green]✓ Results saved to {out}[/bold green]")
    
    # Summary
    successful = sum(1 for r in results if r['confidence'] > 0.5)
    console.print(f"\nSummary: {successful}/{len(results)} questions answered with confidence > 0.5")


if __name__ == '__main__':
    main()