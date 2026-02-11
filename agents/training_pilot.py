"""
TrainingPilot - Automated Fine-Tuning Agent
=============================================
Uses Unsloth for ultra-fast LoRA fine-tuning with auto-configured
hyperparameters based on dataset size.
"""

import os
import yaml
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple
from datetime import datetime

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from rich.table import Table
from rich.panel import Panel

console = Console()


@dataclass
class HyperParams:
    """Training hyperparameters configuration."""
    lora_rank: int = 16
    lora_alpha: int = 32
    learning_rate: float = 1e-4
    num_epochs: int = 3
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    optimizer: str = "adamw_8bit"
    lr_scheduler: str = "cosine"
    gradient_checkpointing: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'lora_rank': self.lora_rank,
            'lora_alpha': self.lora_alpha,
            'learning_rate': self.learning_rate,
            'num_epochs': self.num_epochs,
            'batch_size': self.batch_size,
            'gradient_accumulation_steps': self.gradient_accumulation_steps,
            'warmup_ratio': self.warmup_ratio,
            'weight_decay': self.weight_decay,
            'max_grad_norm': self.max_grad_norm,
            'optimizer': self.optimizer,
            'lr_scheduler': self.lr_scheduler,
            'gradient_checkpointing': self.gradient_checkpointing
        }


@dataclass
class TrainingResult:
    """Results from a training run."""
    model_path: str
    training_time: float
    final_loss: float
    num_steps: int
    hyperparams: HyperParams
    dataset_size: int
    metrics: Dict[str, Any]


class TrainingPilot:
    """
    Automated fine-tuning agent using Unsloth for ultra-fast LoRA training.
    
    Features:
    - Auto-configures hyperparameters based on dataset size
    - Uses 4-bit quantization for memory efficiency
    - Supports gradient checkpointing
    - Automatic checkpoint saving
    """
    
    # Dataset size thresholds
    SMALL_THRESHOLD = 1000
    MEDIUM_THRESHOLD = 10000
    
    # Default target modules for LoRA
    DEFAULT_TARGET_MODULES = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ]
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        base_model: str = "unsloth/llama-3-8b-bnb-4bit",
        max_seq_length: int = 2048,
        output_dir: str = "./output/models"
    ):
        """
        Initialize the TrainingPilot.
        
        Args:
            config_path: Path to config YAML file
            base_model: HuggingFace model identifier
            max_seq_length: Maximum sequence length
            output_dir: Directory for saving models
        """
        self.config = self._load_config(config_path)
        self.base_model = base_model
        self.max_seq_length = max_seq_length
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.tokenizer = None
        self.trainer = None
        
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        return {}
    
    def auto_configure(self, dataset_size: int) -> HyperParams:
        """
        Auto-configure hyperparameters based on dataset size.
        
        Args:
            dataset_size: Number of training samples
            
        Returns:
            Optimized HyperParams configuration
        """
        console.print(f"\n[bold blue]⚙️  Auto-configuring for {dataset_size:,} samples...[/]")
        
        if dataset_size < self.SMALL_THRESHOLD:
            # Small dataset: Higher learning rate, more epochs, smaller batch
            params = HyperParams(
                lora_rank=8,
                lora_alpha=16,
                learning_rate=2e-4,
                num_epochs=5,
                batch_size=4,
                gradient_accumulation_steps=4
            )
            tier = "SMALL"
        elif dataset_size < self.MEDIUM_THRESHOLD:
            # Medium dataset: Balanced parameters
            params = HyperParams(
                lora_rank=16,
                lora_alpha=32,
                learning_rate=1e-4,
                num_epochs=3,
                batch_size=8,
                gradient_accumulation_steps=2
            )
            tier = "MEDIUM"
        else:
            # Large dataset: Lower learning rate, fewer epochs, larger batch
            params = HyperParams(
                lora_rank=32,
                lora_alpha=64,
                learning_rate=5e-5,
                num_epochs=2,
                batch_size=16,
                gradient_accumulation_steps=1
            )
            tier = "LARGE"
        
        # Display configuration
        table = Table(title=f"Auto-Configured Parameters [{tier}]", show_header=True)
        table.add_column("Parameter", style="cyan")
        table.add_column("Value", style="green")
        
        for key, value in params.to_dict().items():
            table.add_row(key, str(value))
        
        console.print(table)
        
        return params
    
    def setup_model(
        self,
        hyperparams: HyperParams,
        model_name: Optional[str] = None
    ) -> Tuple[Any, Any]:
        """
        Setup the model with LoRA configuration using Unsloth.
        
        Args:
            hyperparams: Training hyperparameters
            model_name: Override model name
            
        Returns:
            Tuple of (model, tokenizer)
        """
        console.print("\n[bold blue]🚀 Setting up model with Unsloth...[/]")
        
        try:
            from unsloth import FastLanguageModel
        except ImportError:
            console.print("[red]❌ Unsloth not installed. Please install with: pip install unsloth[/]")
            raise ImportError("Unsloth is required for training. Install with: pip install unsloth")
        
        model_name = model_name or self.base_model
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Loading model...", total=None)
            
            # Load model with Unsloth
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=self.max_seq_length,
                dtype=None,  # Auto-detect
                load_in_4bit=True,
            )
            
            progress.update(task, description="Applying LoRA...")
            
            # Apply LoRA with PEFT
            model = FastLanguageModel.get_peft_model(
                model,
                r=hyperparams.lora_rank,
                lora_alpha=hyperparams.lora_alpha,
                lora_dropout=0,
                target_modules=self.DEFAULT_TARGET_MODULES,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=42,
                use_rslora=True,
            )
            
            progress.update(task, completed=True)
        
        self.model = model
        self.tokenizer = tokenizer
        
        console.print("[green]✓ Model setup complete[/]")
        self._print_model_info()
        
        return model, tokenizer
    
    def _print_model_info(self):
        """Print model information."""
        if self.model is None:
            return
        
        # Calculate trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        
        console.print(Panel(
            f"[bold]Model:[/] {self.base_model}\n"
            f"[bold]Trainable Parameters:[/] {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)\n"
            f"[bold]Total Parameters:[/] {total_params:,}",
            title="Model Information",
            border_style="blue"
        ))
    
    def load_dataset(self, data_path: str) -> Any:
        """
        Load and prepare the training dataset.
        
        Args:
            data_path: Path to JSONL training file
            
        Returns:
            HuggingFace Dataset object
        """
        from datasets import load_dataset
        
        console.print(f"\n[bold blue]📂 Loading training data:[/] {data_path}")
        
        dataset = load_dataset('json', data_files=data_path, split='train')
        console.print(f"[green]✓ Loaded {len(dataset):,} training samples[/]")
        
        return dataset
    
    def _format_prompts(self, dataset: Any) -> Any:
        """
        Format dataset into training prompts.
        
        Args:
            dataset: HuggingFace Dataset
            
        Returns:
            Formatted dataset
        """
        # Alpaca-style prompt template
        alpaca_template = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

        alpaca_template_no_input = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{output}"""

        def format_prompt(example):
            if example.get('input') and len(str(example['input']).strip()) > 0:
                text = alpaca_template.format(
                    instruction=example['instruction'],
                    input=example['input'],
                    output=example['output']
                )
            else:
                text = alpaca_template_no_input.format(
                    instruction=example['instruction'],
                    output=example['output']
                )
            return {"text": text}
        
        return dataset.map(format_prompt)
    
    def train(
        self,
        dataset: Any,
        hyperparams: HyperParams,
        output_name: Optional[str] = None
    ) -> TrainingResult:
        """
        Run the fine-tuning training loop.
        
        Args:
            dataset: Training dataset
            hyperparams: Training hyperparameters
            output_name: Custom name for output model
            
        Returns:
            TrainingResult with metrics and model path
        """
        from trl import SFTTrainer
        from transformers import TrainingArguments
        
        console.print("\n" + "="*60)
        console.print("[bold magenta]🎯 TRAINING PILOT - STARTING TRAINING[/]")
        console.print("="*60)
        
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not setup. Call setup_model() first.")
        
        # Format dataset
        console.print("\n[blue]Formatting training prompts...[/]")
        formatted_dataset = self._format_prompts(dataset)
        
        # Generate output name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = output_name or f"finetuned_model_{timestamp}"
        model_output_path = self.output_dir / output_name
        
        # Setup training arguments
        training_args = TrainingArguments(
            output_dir=str(model_output_path),
            num_train_epochs=hyperparams.num_epochs,
            per_device_train_batch_size=hyperparams.batch_size,
            gradient_accumulation_steps=hyperparams.gradient_accumulation_steps,
            learning_rate=hyperparams.learning_rate,
            warmup_ratio=hyperparams.warmup_ratio,
            weight_decay=hyperparams.weight_decay,
            max_grad_norm=hyperparams.max_grad_norm,
            lr_scheduler_type=hyperparams.lr_scheduler,
            optim=hyperparams.optimizer,
            fp16=True,
            logging_steps=10,
            save_strategy="epoch",
            save_total_limit=2,
            report_to="none",
            seed=42,
        )
        
        # Initialize trainer
        trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=formatted_dataset,
            dataset_text_field="text",
            max_seq_length=self.max_seq_length,
            args=training_args,
        )
        
        self.trainer = trainer
        
        # Train
        console.print("\n[bold green]🏋️ Training in progress...[/]")
        start_time = datetime.now()
        
        train_result = trainer.train()
        
        training_time = (datetime.now() - start_time).total_seconds()
        
        # Save model
        console.print("\n[blue]Saving model...[/]")
        trainer.save_model(str(model_output_path))
        self.tokenizer.save_pretrained(str(model_output_path))
        
        # Get final metrics
        final_loss = train_result.training_loss
        num_steps = train_result.global_step
        
        result = TrainingResult(
            model_path=str(model_output_path),
            training_time=training_time,
            final_loss=final_loss,
            num_steps=num_steps,
            hyperparams=hyperparams,
            dataset_size=len(dataset),
            metrics=train_result.metrics
        )
        
        # Display results
        self._display_results(result)
        
        return result
    
    def _display_results(self, result: TrainingResult):
        """Display training results."""
        hours, remainder = divmod(result.training_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        time_str = f"{int(hours)}h {int(minutes)}m {int(seconds)}s"
        
        table = Table(title="Training Complete", show_header=True)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Model Path", result.model_path)
        table.add_row("Training Time", time_str)
        table.add_row("Final Loss", f"{result.final_loss:.4f}")
        table.add_row("Total Steps", str(result.num_steps))
        table.add_row("Dataset Size", f"{result.dataset_size:,}")
        
        console.print(table)
        console.print("\n[bold green]✅ Training complete![/]")
    
    def export_for_deployment(self, model_path: str, export_path: Optional[str] = None) -> str:
        """
        Export the fine-tuned model for deployment.
        
        Args:
            model_path: Path to the trained model
            export_path: Custom export path
            
        Returns:
            Path to exported model
        """
        try:
            from unsloth import FastLanguageModel
        except ImportError:
            raise ImportError("Unsloth is required for export")
        
        console.print(f"\n[bold blue]📦 Exporting model for deployment...[/]")
        
        export_path = export_path or str(Path(model_path) / "deployment")
        
        # Load and merge LoRA weights
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=self.max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        
        # Save merged model
        model.save_pretrained_merged(export_path, tokenizer, save_method="merged_16bit")
        
        console.print(f"[green]✓ Exported to: {export_path}[/]")
        
        return export_path
    
    def run(
        self,
        data_path: str,
        model_name: Optional[str] = None,
        output_name: Optional[str] = None
    ) -> TrainingResult:
        """
        Complete training pipeline.
        
        Args:
            data_path: Path to JSONL training data
            model_name: Override base model
            output_name: Custom name for output model
            
        Returns:
            TrainingResult
        """
        console.print("\n" + "="*60)
        console.print("[bold magenta]🧑‍✈️ TRAINING PILOT AGENT[/]")
        console.print("="*60)
        
        # Load dataset
        dataset = self.load_dataset(data_path)
        
        # Auto-configure hyperparameters
        hyperparams = self.auto_configure(len(dataset))
        
        # Setup model
        self.setup_model(hyperparams, model_name)
        
        # Train
        result = self.train(dataset, hyperparams, output_name)
        
        return result


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python training_pilot.py <training_data.jsonl> [output_name]")
        sys.exit(1)
    
    data_path = sys.argv[1]
    output_name = sys.argv[2] if len(sys.argv) > 2 else None
    
    pilot = TrainingPilot()
    result = pilot.run(data_path, output_name=output_name)
