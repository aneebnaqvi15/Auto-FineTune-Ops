"""
TheJudge - LLM-as-a-Judge Evaluation Agent
=============================================
Runs a 'Model Arena' comparing base vs fine-tuned models using
a Judge LLM (GPT-4o or Claude 3.5) to score responses.
"""

import os
import json
import random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime
from enum import Enum

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown

console = Console()


class JudgeModel(Enum):
    """Supported Judge LLM models."""
    GPT4O = "gpt-4o"
    CLAUDE_35_SONNET = "claude-3-5-sonnet-20241022"


@dataclass
class Verdict:
    """Verdict from a single comparison."""
    prompt: str
    response_a: str  # Base model
    response_b: str  # Fine-tuned model
    winner: str  # 'A', 'B', or 'TIE'
    score_a: int  # 1-10
    score_b: int  # 1-10
    reasoning: str
    criteria_scores: Dict[str, Dict[str, int]] = field(default_factory=dict)


@dataclass
class ArenaResult:
    """Complete arena evaluation results."""
    verdicts: List[Verdict]
    base_model_wins: int
    finetuned_wins: int
    ties: int
    base_model_avg_score: float
    finetuned_avg_score: float
    win_rate: float
    total_comparisons: int
    evaluation_time: float
    judge_model: str


class TheJudge:
    """
    Model Arena evaluation agent using LLM-as-a-Judge.
    
    Compares base model vs fine-tuned model responses and
    provides detailed scoring based on multiple criteria.
    """
    
    EVALUATION_CRITERIA = [
        ("helpfulness", "How helpful and useful is the response?"),
        ("accuracy", "How accurate and factually correct is the response?"),
        ("relevance", "How relevant is the response to the user's query?"),
        ("clarity", "How clear and well-structured is the response?"),
        ("completeness", "How complete and thorough is the response?")
    ]
    
    JUDGE_PROMPT = """You are an expert evaluator comparing two AI assistant responses. Your task is to evaluate which response is better based on multiple criteria.

## User Query
{prompt}

## Response A
{response_a}

## Response B
{response_b}

## Evaluation Criteria
For each criterion, rate both responses on a scale of 1-10:
1. Helpfulness: How helpful and useful is the response?
2. Accuracy: How accurate and factually correct is the response?
3. Relevance: How relevant is the response to the user's query?
4. Clarity: How clear and well-structured is the response?
5. Completeness: How complete and thorough is the response?

## Instructions
1. Evaluate both responses fairly and objectively
2. Consider the strengths and weaknesses of each response
3. Provide specific reasoning for your evaluation
4. Determine the overall winner (A, B, or TIE)

## Output Format (JSON)
{{
    "helpfulness": {{"A": <1-10>, "B": <1-10>}},
    "accuracy": {{"A": <1-10>, "B": <1-10>}},
    "relevance": {{"A": <1-10>, "B": <1-10>}},
    "clarity": {{"A": <1-10>, "B": <1-10>}},
    "completeness": {{"A": <1-10>, "B": <1-10>}},
    "overall_score_a": <1-10>,
    "overall_score_b": <1-10>,
    "winner": "<A|B|TIE>",
    "reasoning": "<detailed explanation of your evaluation>"
}}

Respond with ONLY the JSON object, no additional text."""

    def __init__(
        self,
        judge_model: JudgeModel = JudgeModel.GPT4O,
        temperature: float = 0.2,
        max_tokens: int = 1024
    ):
        """
        Initialize TheJudge.
        
        Args:
            judge_model: Which LLM to use as judge
            temperature: Sampling temperature for judge
            max_tokens: Max tokens for judge response
        """
        self.judge_model = judge_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None
        
    def _get_client(self):
        """Get or create the API client."""
        if self._client is not None:
            return self._client
        
        if self.judge_model == JudgeModel.GPT4O:
            try:
                from openai import OpenAI
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY environment variable not set")
                self._client = OpenAI(api_key=api_key)
            except ImportError:
                raise ImportError("OpenAI package required. Install with: pip install openai")
        else:
            try:
                from anthropic import Anthropic
                api_key = os.getenv("ANTHROPIC_API_KEY")
                if not api_key:
                    raise ValueError("ANTHROPIC_API_KEY environment variable not set")
                self._client = Anthropic(api_key=api_key)
            except ImportError:
                raise ImportError("Anthropic package required. Install with: pip install anthropic")
        
        return self._client
    
    def _call_judge(self, prompt: str) -> str:
        """Call the judge LLM."""
        client = self._get_client()
        
        if self.judge_model == JudgeModel.GPT4O:
            response = client.chat.completions.create(
                model=self.judge_model.value,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            return response.choices[0].message.content
        else:
            response = client.messages.create(
                model=self.judge_model.value,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
    
    def _parse_verdict(self, response: str, prompt: str, resp_a: str, resp_b: str) -> Verdict:
        """Parse the judge's response into a Verdict."""
        try:
            # Clean response (remove markdown code blocks if present)
            clean_response = response.strip()
            if clean_response.startswith("```"):
                clean_response = clean_response.split("```")[1]
                if clean_response.startswith("json"):
                    clean_response = clean_response[4:]
            
            data = json.loads(clean_response)
            
            criteria_scores = {}
            for criterion, _ in self.EVALUATION_CRITERIA:
                if criterion in data:
                    criteria_scores[criterion] = data[criterion]
            
            return Verdict(
                prompt=prompt,
                response_a=resp_a,
                response_b=resp_b,
                winner=data.get("winner", "TIE"),
                score_a=data.get("overall_score_a", 5),
                score_b=data.get("overall_score_b", 5),
                reasoning=data.get("reasoning", "No reasoning provided"),
                criteria_scores=criteria_scores
            )
        except (json.JSONDecodeError, KeyError) as e:
            console.print(f"[yellow]⚠️ Warning: Failed to parse judge response: {e}[/]")
            return Verdict(
                prompt=prompt,
                response_a=resp_a,
                response_b=resp_b,
                winner="TIE",
                score_a=5,
                score_b=5,
                reasoning=f"Parse error: {response[:200]}...",
                criteria_scores={}
            )
    
    def generate_response(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        max_new_tokens: int = 512
    ) -> str:
        """
        Generate a response from a model.
        
        Args:
            model: The language model
            tokenizer: The tokenizer
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            
        Returns:
            Generated response string
        """
        try:
            from unsloth import FastLanguageModel
            FastLanguageModel.for_inference(model)
        except ImportError:
            pass
        
        # Format with Alpaca template
        alpaca_prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{prompt}

### Response:
"""
        
        inputs = tokenizer(alpaca_prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the response part
        if "### Response:" in response:
            response = response.split("### Response:")[-1].strip()
        
        return response
    
    def get_judge_verdict(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
        randomize: bool = True
    ) -> Verdict:
        """
        Get judge verdict for a single comparison.
        
        Args:
            prompt: Original user prompt
            response_a: Response from model A (base)
            response_b: Response from model B (fine-tuned)
            randomize: Randomize A/B order to reduce position bias
            
        Returns:
            Verdict with scores and reasoning
        """
        # Randomize order to reduce position bias
        if randomize and random.random() > 0.5:
            judge_prompt = self.JUDGE_PROMPT.format(
                prompt=prompt,
                response_a=response_b,
                response_b=response_a
            )
            swapped = True
        else:
            judge_prompt = self.JUDGE_PROMPT.format(
                prompt=prompt,
                response_a=response_a,
                response_b=response_b
            )
            swapped = False
        
        # Get judge response
        judge_response = self._call_judge(judge_prompt)
        
        # Parse verdict
        verdict = self._parse_verdict(
            judge_response,
            prompt,
            response_a if not swapped else response_b,
            response_b if not swapped else response_a
        )
        
        # Swap back if needed
        if swapped:
            verdict.response_a = response_a
            verdict.response_b = response_b
            verdict.score_a, verdict.score_b = verdict.score_b, verdict.score_a
            if verdict.winner == "A":
                verdict.winner = "B"
            elif verdict.winner == "B":
                verdict.winner = "A"
        
        return verdict
    
    def run_arena(
        self,
        base_model: Any,
        finetuned_model: Any,
        tokenizer: Any,
        test_prompts: List[str],
        finetuned_tokenizer: Optional[Any] = None
    ) -> ArenaResult:
        """
        Run the complete Model Arena evaluation.
        
        Args:
            base_model: Base model for comparison
            finetuned_model: Fine-tuned model
            tokenizer: Tokenizer for base model
            test_prompts: List of evaluation prompts
            finetuned_tokenizer: Optional separate tokenizer for fine-tuned model
            
        Returns:
            ArenaResult with all verdicts and statistics
        """
        console.print("\n" + "="*60)
        console.print("[bold magenta]⚖️  THE JUDGE - MODEL ARENA[/]")
        console.print("="*60)
        
        console.print(f"\n[bold]Judge Model:[/] {self.judge_model.value}")
        console.print(f"[bold]Test Samples:[/] {len(test_prompts)}")
        
        ft_tokenizer = finetuned_tokenizer or tokenizer
        verdicts = []
        start_time = datetime.now()
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console
        ) as progress:
            task = progress.add_task("Running arena battles...", total=len(test_prompts))
            
            for i, prompt in enumerate(test_prompts):
                progress.update(task, description=f"Battle {i+1}/{len(test_prompts)}...")
                
                # Generate responses
                response_a = self.generate_response(base_model, tokenizer, prompt)
                response_b = self.generate_response(finetuned_model, ft_tokenizer, prompt)
                
                # Get verdict
                verdict = self.get_judge_verdict(prompt, response_a, response_b)
                verdicts.append(verdict)
                
                progress.advance(task)
        
        evaluation_time = (datetime.now() - start_time).total_seconds()
        
        # Calculate statistics
        base_wins = sum(1 for v in verdicts if v.winner == "A")
        ft_wins = sum(1 for v in verdicts if v.winner == "B")
        ties = sum(1 for v in verdicts if v.winner == "TIE")
        
        base_avg = sum(v.score_a for v in verdicts) / len(verdicts) if verdicts else 0
        ft_avg = sum(v.score_b for v in verdicts) / len(verdicts) if verdicts else 0
        
        win_rate = ft_wins / len(verdicts) if verdicts else 0
        
        result = ArenaResult(
            verdicts=verdicts,
            base_model_wins=base_wins,
            finetuned_wins=ft_wins,
            ties=ties,
            base_model_avg_score=base_avg,
            finetuned_avg_score=ft_avg,
            win_rate=win_rate,
            total_comparisons=len(verdicts),
            evaluation_time=evaluation_time,
            judge_model=self.judge_model.value
        )
        
        # Display results
        self._display_results(result)
        
        return result
    
    def _display_results(self, result: ArenaResult):
        """Display arena results."""
        console.print("\n" + "-"*40)
        console.print("[bold]📊 ARENA RESULTS[/]")
        console.print("-"*40)
        
        # Win statistics
        table = Table(title="Battle Statistics", show_header=True)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Base Model Wins", str(result.base_model_wins))
        table.add_row("Fine-tuned Wins", f"[bold green]{result.finetuned_wins}[/]")
        table.add_row("Ties", str(result.ties))
        table.add_row("Total Comparisons", str(result.total_comparisons))
        table.add_row("Fine-tuned Win Rate", f"[bold]{result.win_rate:.1%}[/]")
        
        console.print(table)
        
        # Score comparison
        table2 = Table(title="Average Scores (1-10)", show_header=True)
        table2.add_column("Model", style="cyan")
        table2.add_column("Score", style="green")
        
        table2.add_row("Base Model", f"{result.base_model_avg_score:.2f}")
        table2.add_row("Fine-tuned Model", f"[bold]{result.finetuned_avg_score:.2f}[/]")
        table2.add_row("Improvement", f"+{result.finetuned_avg_score - result.base_model_avg_score:.2f}")
        
        console.print(table2)
        
        # Verdict
        improvement_pct = ((result.finetuned_avg_score / result.base_model_avg_score) - 1) * 100 if result.base_model_avg_score > 0 else 0
        
        if result.win_rate > 0.6:
            verdict_text = f"[bold green]✅ SIGNIFICANT IMPROVEMENT[/]\nFine-tuned model wins {result.win_rate:.0%} of battles with {improvement_pct:.1f}% score improvement!"
        elif result.win_rate > 0.4:
            verdict_text = f"[bold yellow]⚖️ MARGINAL IMPROVEMENT[/]\nFine-tuned model shows moderate improvement ({result.win_rate:.0%} win rate)"
        else:
            verdict_text = f"[bold red]⚠️ NO IMPROVEMENT[/]\nFine-tuning did not improve model performance. Consider adjusting training data or hyperparameters."
        
        console.print(Panel(verdict_text, title="Final Verdict", border_style="blue"))
    
    def generate_report(
        self,
        result: ArenaResult,
        output_path: str,
        include_examples: int = 5
    ) -> str:
        """
        Generate a detailed evaluation report.
        
        Args:
            result: ArenaResult from run_arena
            output_path: Path to save the report
            include_examples: Number of example comparisons to include
            
        Returns:
            Path to the generated report
        """
        report_path = Path(output_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "judge_model": result.judge_model,
            "summary": {
                "total_comparisons": result.total_comparisons,
                "base_model_wins": result.base_model_wins,
                "finetuned_wins": result.finetuned_wins,
                "ties": result.ties,
                "finetuned_win_rate": result.win_rate,
                "base_model_avg_score": result.base_model_avg_score,
                "finetuned_avg_score": result.finetuned_avg_score,
                "score_improvement": result.finetuned_avg_score - result.base_model_avg_score,
                "evaluation_time_seconds": result.evaluation_time
            },
            "example_verdicts": [
                {
                    "prompt": v.prompt,
                    "response_base": v.response_a[:500] + "..." if len(v.response_a) > 500 else v.response_a,
                    "response_finetuned": v.response_b[:500] + "..." if len(v.response_b) > 500 else v.response_b,
                    "winner": v.winner,
                    "score_base": v.score_a,
                    "score_finetuned": v.score_b,
                    "reasoning": v.reasoning
                }
                for v in result.verdicts[:include_examples]
            ]
        }
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        console.print(f"\n[green]✓ Report saved to: {report_path}[/]")
        
        return str(report_path)
    
    def run_with_test_data(
        self,
        base_model: Any,
        finetuned_model: Any,
        tokenizer: Any,
        test_data_path: str,
        num_samples: int = 50,
        finetuned_tokenizer: Optional[Any] = None
    ) -> ArenaResult:
        """
        Run arena with test data from a JSONL file.
        
        Args:
            base_model: Base model
            finetuned_model: Fine-tuned model
            tokenizer: Tokenizer
            test_data_path: Path to test JSONL file
            num_samples: Number of samples to evaluate
            finetuned_tokenizer: Optional separate tokenizer
            
        Returns:
            ArenaResult
        """
        console.print(f"\n[blue]Loading test data from: {test_data_path}[/]")
        
        prompts = []
        with open(test_data_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                prompts.append(data.get('instruction', data.get('prompt', '')))
        
        # Sample if needed
        if len(prompts) > num_samples:
            prompts = random.sample(prompts, num_samples)
        
        console.print(f"[green]✓ Loaded {len(prompts)} test prompts[/]")
        
        return self.run_arena(
            base_model,
            finetuned_model,
            tokenizer,
            prompts,
            finetuned_tokenizer
        )


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 4:
        print("Usage: python the_judge.py <base_model_path> <finetuned_model_path> <test_data.jsonl>")
        sys.exit(1)
    
    print("TheJudge requires models to be loaded. See main.py for integrated usage.")
